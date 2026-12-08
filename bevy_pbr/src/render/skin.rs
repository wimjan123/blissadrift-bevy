use core::mem::{self, size_of};
use core::ops::Range;

use bevy_asset::{prelude::AssetChanged, Assets};
use bevy_camera::visibility::ViewVisibility;
use bevy_ecs::prelude::*;
use bevy_math::Mat4;
use bevy_mesh::skinning::{SkinnedMesh, SkinnedMeshInverseBindposes};
use bevy_render::render_resource::{Buffer, BufferDescriptor};
use bevy_render::settings::WgpuLimits;
use bevy_render::sync_world::{MainEntity, MainEntityHashMap, MainEntityHashSet};
use bevy_render::{
    batching::NoAutomaticBatching,
    render_resource::BufferUsages,
    renderer::{RenderDevice, RenderQueue},
    Extract,
};
use bevy_transform::prelude::GlobalTransform;
use offset_allocator::{Allocation, Allocator};
use tracing::error;

/// Maximum number of joints supported for skinned meshes.
///
/// It is used to allocate buffers.
/// The correctness of the value depends on the GPU/platform.
/// The current value is chosen because it is guaranteed to work everywhere.
/// To allow for bigger values, a check must be made for the limits
/// of the GPU at runtime, which would mean not using consts anymore.
pub const MAX_JOINTS: usize = 256;

/// The total number of joints we support.
///
/// This is 256 GiB worth of joint matrices, which we will never hit under any
/// reasonable circumstances.
const MAX_TOTAL_JOINTS: u32 = 1024 * 1024 * 1024;

/// The number of joints that we allocate at a time.
///
/// Some hardware requires that uniforms be allocated on 256-byte boundaries, so
/// we need to allocate 4 64-byte matrices at a time to satisfy alignment
/// requirements.
const JOINTS_PER_ALLOCATION_UNIT: u32 = (256 / size_of::<Mat4>()) as u32;

/// The location of the first joint matrix in the skin uniform buffer.
#[derive(Clone, Copy)]
pub struct SkinByteOffset {
    /// The byte offset of the first joint matrix.
    pub byte_offset: u32,
}

impl SkinByteOffset {
    /// Index to be in address space based on the size of a skin uniform.
    const fn from_index(index: usize) -> Self {
        SkinByteOffset {
            byte_offset: (index * size_of::<Mat4>()) as u32,
        }
    }

    /// Returns this skin index in elements (not bytes).
    ///
    /// Each element is a 4x4 matrix.
    pub fn index(&self) -> u32 {
        self.byte_offset / size_of::<Mat4>() as u32
    }
}

/// The GPU buffers containing joint matrices for all skinned meshes.
///
/// This is double-buffered: we store the joint matrices of each mesh for the
/// previous frame in addition to those of each mesh for the current frame. This
/// is for motion vector calculation. Every frame, we swap buffers and overwrite
/// the joint matrix buffer from two frames ago with the data for the current
/// frame.
///
/// Notes on implementation: see comment on top of the `extract_skins` system.
#[derive(Resource)]
pub struct SkinUniforms {
    /// The CPU-side buffer that stores the joint matrices for skinned meshes in
    /// the current frame.
    pub current_staging_buffer: Vec<Mat4>,
    /// The GPU-side buffer that stores the joint matrices for skinned meshes in
    /// the current frame.
    pub current_buffer: Buffer,
    /// The GPU-side buffer that stores the joint matrices for skinned meshes in
    /// the previous frame.
    pub prev_buffer: Buffer,
    // BlissaDrift: Allocation table and pending `prev_buffer` seeds.
    allocations: SkinAllocations,
}

// BlissaDrift: Skin allocation table and pending `prev_buffer` seeds, kept separate
// from GPU `Buffer` handles so allocation and `prev_buffer` seeding can be unit-tested
// without a GPU device.
struct SkinAllocations {
    /// The offset allocator that manages the placement of the joints within the
    /// [`SkinUniforms::current_buffer`].
    allocator: Allocator,
    /// Allocation information that we keep about each skin.
    skin_uniform_info: MainEntityHashMap<SkinUniformInfo>,
    /// The total number of joints in the scene.
    ///
    /// We use this as part of our heuristic to decide whether to use
    /// fine-grained change detection.
    total_joints: usize,
    // BlissaDrift: Skins added or reallocated since the last `prepare_skins` upload;
    // their slots in `prev_buffer` still hold zeros or stale data from a freed slot.
    added_skins: MainEntityHashSet,
}

impl SkinAllocations {
    fn new() -> Self {
        Self {
            allocator: Allocator::new(MAX_TOTAL_JOINTS),
            skin_uniform_info: MainEntityHashMap::default(),
            total_joints: 0,
            added_skins: MainEntityHashSet::default(),
        }
    }

    // BlissaDrift: Return `(byte_offset, joint_range)` slices in `current_staging_buffer`
    // that must be seeded into `prev_buffer` for skins added or reallocated this frame.
    fn take_prev_seed_ranges(&mut self, staging_len: usize) -> Vec<(u64, Range<usize>)> {
        let mut ranges = Vec::with_capacity(self.added_skins.len());
        for entity in self.added_skins.drain() {
            let Some(info) = self.skin_uniform_info.get(&entity) else {
                continue;
            };
            let start = info.offset() as usize;
            let end = start + info.joints.len();
            if start < end && end <= staging_len {
                ranges.push(((start * size_of::<Mat4>()) as u64, start..end));
            }
        }
        ranges
    }
}

pub fn skin_uniforms_from_world(device: Res<RenderDevice>, mut commands: Commands) {
    let buffer_usages = (if skins_use_uniform_buffers(&device.limits()) {
        BufferUsages::UNIFORM
    } else {
        BufferUsages::STORAGE
    }) | BufferUsages::COPY_DST;

    // Create the current and previous buffer with the minimum sizes.
    //
    // These will be swapped every frame.
    let current_buffer = device.create_buffer(&BufferDescriptor {
        label: Some("skin uniform buffer"),
        size: MAX_JOINTS as u64 * size_of::<Mat4>() as u64,
        usage: buffer_usages,
        mapped_at_creation: false,
    });
    let prev_buffer = device.create_buffer(&BufferDescriptor {
        label: Some("skin uniform buffer"),
        size: MAX_JOINTS as u64 * size_of::<Mat4>() as u64,
        usage: buffer_usages,
        mapped_at_creation: false,
    });

    let res = SkinUniforms {
        current_staging_buffer: vec![],
        current_buffer,
        prev_buffer,
        allocations: SkinAllocations::new(),
    };

    commands.insert_resource(res);
}

impl SkinUniforms {
    /// Returns the current offset in joints of the skin in the buffer.
    pub fn skin_index(&self, skin: MainEntity) -> Option<u32> {
        self.allocations
            .skin_uniform_info
            .get(&skin)
            .map(SkinUniformInfo::offset)
    }

    /// Returns the current offset in bytes of the skin in the buffer.
    pub fn skin_byte_offset(&self, skin: MainEntity) -> Option<SkinByteOffset> {
        self.allocations
            .skin_uniform_info
            .get(&skin)
            .map(|skin_uniform_info| {
                SkinByteOffset::from_index(skin_uniform_info.offset() as usize)
            })
    }

    /// Returns an iterator over all skins in the scene.
    pub fn all_skins(&self) -> impl Iterator<Item = &MainEntity> {
        self.allocations.skin_uniform_info.keys()
    }
}

/// Allocation information about each skin.
struct SkinUniformInfo {
    /// The allocation of the joints within the [`SkinUniforms::current_buffer`].
    allocation: Allocation,
    /// The entities that comprise the joints.
    joints: Vec<MainEntity>,
}

impl SkinUniformInfo {
    /// The offset in joints within the [`SkinUniforms::current_staging_buffer`].
    fn offset(&self) -> u32 {
        self.allocation.offset * JOINTS_PER_ALLOCATION_UNIT
    }
}

/// Returns true if skinning must use uniforms (and dynamic offsets) because
/// storage buffers aren't supported on the current platform.
pub fn skins_use_uniform_buffers(limits: &WgpuLimits) -> bool {
    bevy_render::storage_buffers_are_unsupported(limits)
}

/// Uploads the buffers containing the joints to the GPU.
pub fn prepare_skins(
    render_device: Res<RenderDevice>,
    render_queue: Res<RenderQueue>,
    uniform: ResMut<SkinUniforms>,
) {
    let uniform = uniform.into_inner();

    if uniform.current_staging_buffer.is_empty() {
        // BlissaDrift: Clear any pending seed markers when nothing is staged.
        uniform.allocations.added_skins.clear();
        return;
    }

    // Swap current and previous buffers.
    mem::swap(&mut uniform.current_buffer, &mut uniform.prev_buffer);

    // Resize the buffers if necessary. Include extra space equal to `MAX_JOINTS`
    // because we need to be able to bind a full uniform buffer's worth of data
    // if skins use uniform buffers on this platform.
    let needed_size = (uniform.current_staging_buffer.len() as u64 + MAX_JOINTS as u64)
        * size_of::<Mat4>() as u64;
    let mut prev_buffer_seeded_all = false;
    if uniform.current_buffer.size() < needed_size {
        let mut new_size = uniform.current_buffer.size();
        while new_size < needed_size {
            // 1.5× growth factor.
            new_size = (new_size + new_size / 2).next_multiple_of(4);
        }

        // Create the new buffers.
        let buffer_usages = if skins_use_uniform_buffers(&render_device.limits()) {
            BufferUsages::UNIFORM
        } else {
            BufferUsages::STORAGE
        } | BufferUsages::COPY_DST;
        uniform.current_buffer = render_device.create_buffer(&BufferDescriptor {
            label: Some("skin uniform buffer"),
            usage: buffer_usages,
            size: new_size,
            mapped_at_creation: false,
        });
        uniform.prev_buffer = render_device.create_buffer(&BufferDescriptor {
            label: Some("skin uniform buffer"),
            usage: buffer_usages,
            size: new_size,
            mapped_at_creation: false,
        });

        // We've created a new `prev_buffer` but we don't have the previous joint
        // data needed to fill it out correctly. Use the current joint data
        // instead.
        //
        // TODO: This is a bug - will cause motion blur to ignore joint movement
        // for one frame.
        render_queue.write_buffer(
            &uniform.prev_buffer,
            0,
            bytemuck::must_cast_slice(&uniform.current_staging_buffer[..]),
        );
        prev_buffer_seeded_all = true;
    }

    // Write the data from `uniform.current_staging_buffer` into
    // `uniform.current_buffer`.
    render_queue.write_buffer(
        &uniform.current_buffer,
        0,
        bytemuck::must_cast_slice(&uniform.current_staging_buffer[..]),
    );

    // BlissaDrift: Existing skins already have last frame's joint matrices in
    // `prev_buffer` after the swap, but newly added or reallocated skins would
    // otherwise read zeros or stale data from a freed slot on their first visible
    // frame and produce invalid motion vectors for motion blur and TAA.
    if prev_buffer_seeded_all {
        uniform.allocations.added_skins.clear();
    } else {
        for (byte_offset, range) in uniform
            .allocations
            .take_prev_seed_ranges(uniform.current_staging_buffer.len())
        {
            render_queue.write_buffer(
                &uniform.prev_buffer,
                byte_offset,
                bytemuck::must_cast_slice(&uniform.current_staging_buffer[range]),
            );
        }
    }
}

// Notes on implementation:
// We define the uniform binding as an array<mat4x4<f32>, N> in the shader,
// where N is the maximum number of Mat4s we can fit in the uniform binding,
// which may be as little as 16kB or 64kB. But, we may not need all N.
// We may only need, for example, 10.
//
// If we used uniform buffers ‘normally’ then we would have to write a full
// binding of data for each dynamic offset binding, which is wasteful, makes
// the buffer much larger than it needs to be, and uses more memory bandwidth
// to transfer the data, which then costs frame time So @superdump came up
// with this design: just bind data at the specified offset and interpret
// the data at that offset as an array<T, N> regardless of what is there.
//
// So instead of writing N Mat4s when you only need 10, you write 10, and
// then pad up to the next dynamic offset alignment. Then write the next.
// And for the last dynamic offset binding, make sure there is a full binding
// of data after it so that the buffer is of size
// `last dynamic offset` + `array<mat4x4<f32>>`.
//
// Then when binding the first dynamic offset, the first 10 entries in the array
// are what you expect, but if you read the 11th you’re reading ‘invalid’ data
// which could be padding or could be from the next binding.
//
// In this way, we can pack ‘variable sized arrays’ into uniform buffer bindings
// which normally only support fixed size arrays. You just have to make sure
// in the shader that you only read the values that are valid for that binding.
pub fn extract_skins(
    skin_uniforms: ResMut<SkinUniforms>,
    skinned_meshes: Extract<Query<(Entity, &SkinnedMesh)>>,
    changed_skinned_meshes: Extract<
        Query<
            (Entity, &ViewVisibility, &SkinnedMesh),
            Or<(
                Changed<ViewVisibility>,
                Changed<SkinnedMesh>,
                AssetChanged<SkinnedMesh>,
            )>,
        >,
    >,
    skinned_mesh_inverse_bindposes: Extract<Res<Assets<SkinnedMeshInverseBindposes>>>,
    changed_transforms: Extract<Query<(Entity, &GlobalTransform), Changed<GlobalTransform>>>,
    joints: Extract<Query<&GlobalTransform>>,
    mut removed_skinned_meshes_query: Extract<RemovedComponents<SkinnedMesh>>,
) {
    let skin_uniforms = skin_uniforms.into_inner();

    // Find skins that have become visible or invisible on this frame. Allocate,
    // reallocate, or free space for them as necessary.
    add_or_delete_skins(
        skin_uniforms,
        &changed_skinned_meshes,
        &skinned_mesh_inverse_bindposes,
        &joints,
    );

    // Extract the transforms for all joints from the scene, and write them into
    // the staging buffer at the appropriate spot.
    for (skin_entity, skin) in &skinned_meshes {
        extract_joints_for_skin(
            skin_entity.into(),
            skin,
            skin_uniforms,
            &changed_skinned_meshes,
            &skinned_mesh_inverse_bindposes,
            &changed_transforms,
        );
    }

    // Delete skins that became invisible.
    for skinned_mesh_entity in removed_skinned_meshes_query.read() {
        // Only remove a skin if we didn't pick it up in `add_or_delete_skins`.
        // It's possible that a necessary component was removed and re-added in
        // the same frame.
        if !changed_skinned_meshes.contains(skinned_mesh_entity) {
            remove_skin(skin_uniforms, skinned_mesh_entity.into());
        }
    }
}

/// Searches for all skins that have become visible or invisible this frame and
/// allocations for them as necessary.
fn add_or_delete_skins(
    skin_uniforms: &mut SkinUniforms,
    changed_skinned_meshes: &Query<
        (Entity, &ViewVisibility, &SkinnedMesh),
        Or<(
            Changed<ViewVisibility>,
            Changed<SkinnedMesh>,
            AssetChanged<SkinnedMesh>,
        )>,
    >,
    skinned_mesh_inverse_bindposes: &Assets<SkinnedMeshInverseBindposes>,
    joints: &Query<&GlobalTransform>,
) {
    // Find every skinned mesh that changed one of (1) visibility; (2) joint
    // entities (part of `SkinnedMesh`); (3) the associated
    // `SkinnedMeshInverseBindposes` asset.
    for (skinned_mesh_entity, skinned_mesh_view_visibility, skinned_mesh) in changed_skinned_meshes
    {
        // Remove the skin if it existed last frame.
        let skinned_mesh_entity = MainEntity::from(skinned_mesh_entity);
        remove_skin(skin_uniforms, skinned_mesh_entity);

        // If the skin is invisible, we're done.
        if !(*skinned_mesh_view_visibility).get() {
            continue;
        }

        // Initialize the skin.
        add_skin(
            skinned_mesh_entity,
            skinned_mesh,
            skin_uniforms,
            skinned_mesh_inverse_bindposes,
            joints,
        );
    }
}

/// Extracts all joints for a single skin and writes their transforms into the
/// CPU staging buffer.
fn extract_joints_for_skin(
    skin_entity: MainEntity,
    skin: &SkinnedMesh,
    skin_uniforms: &mut SkinUniforms,
    changed_skinned_meshes: &Query<
        (Entity, &ViewVisibility, &SkinnedMesh),
        Or<(
            Changed<ViewVisibility>,
            Changed<SkinnedMesh>,
            AssetChanged<SkinnedMesh>,
        )>,
    >,
    skinned_mesh_inverse_bindposes: &Assets<SkinnedMeshInverseBindposes>,
    changed_transforms: &Query<(Entity, &GlobalTransform), Changed<GlobalTransform>>,
) {
    // If we initialized the skin this frame, we already populated all
    // the joints, so there's no need to populate them again.
    if changed_skinned_meshes.contains(*skin_entity) {
        return;
    }

    // Fetch information about the skin.
    let Some(skin_uniform_info) = skin_uniforms
        .allocations
        .skin_uniform_info
        .get(&skin_entity)
    else {
        return;
    };
    let Some(skinned_mesh_inverse_bindposes) =
        skinned_mesh_inverse_bindposes.get(&skin.inverse_bindposes)
    else {
        return;
    };

    // Calculate and write in the new joint matrices, if they changed this frame.
    for (joint_index, (&joint, skinned_mesh_inverse_bindpose)) in skin
        .joints
        .iter()
        .zip(skinned_mesh_inverse_bindposes.iter())
        .enumerate()
    {
        // Skip if the global transform for this joint didn't change.
        let Ok((_, joint_transform)) = changed_transforms.get(joint) else {
            continue;
        };

        let joint_matrix = joint_transform.affine() * *skinned_mesh_inverse_bindpose;
        skin_uniforms.current_staging_buffer[skin_uniform_info.offset() as usize + joint_index] =
            joint_matrix;
    }
}

/// Allocates space for a new skin in the buffers, and populates its joints.
fn add_skin(
    skinned_mesh_entity: MainEntity,
    skinned_mesh: &SkinnedMesh,
    skin_uniforms: &mut SkinUniforms,
    skinned_mesh_inverse_bindposes: &Assets<SkinnedMeshInverseBindposes>,
    joints: &Query<&GlobalTransform>,
) {
    add_skin_to(
        skinned_mesh_entity,
        skinned_mesh,
        &mut skin_uniforms.current_staging_buffer,
        &mut skin_uniforms.allocations,
        skinned_mesh_inverse_bindposes,
        joints,
    );
}

// BlissaDrift: Core skin allocation logic separated from GPU `Buffer` handles for testing.
fn add_skin_to(
    skinned_mesh_entity: MainEntity,
    skinned_mesh: &SkinnedMesh,
    current_staging_buffer: &mut Vec<Mat4>,
    allocations: &mut SkinAllocations,
    skinned_mesh_inverse_bindposes: &Assets<SkinnedMeshInverseBindposes>,
    joints: &Query<&GlobalTransform>,
) {
    // Allocate space for the joints.
    let Some(allocation) = allocations.allocator.allocate(
        skinned_mesh
            .joints
            .len()
            .div_ceil(JOINTS_PER_ALLOCATION_UNIT as usize) as u32,
    ) else {
        error!(
            "Out of space for skin: {:?}. Tried to allocate space for {:?} joints.",
            skinned_mesh_entity,
            skinned_mesh.joints.len()
        );
        return;
    };

    // Store that allocation.
    let skin_uniform_info = SkinUniformInfo {
        allocation,
        joints: skinned_mesh
            .joints
            .iter()
            .map(|entity| MainEntity::from(*entity))
            .collect(),
    };

    let skinned_mesh_inverse_bindposes =
        skinned_mesh_inverse_bindposes.get(&skinned_mesh.inverse_bindposes);

    for (joint_index, &joint) in skinned_mesh.joints.iter().enumerate() {
        // Calculate the initial joint matrix.
        let skinned_mesh_inverse_bindpose =
            skinned_mesh_inverse_bindposes.and_then(|skinned_mesh_inverse_bindposes| {
                skinned_mesh_inverse_bindposes.get(joint_index)
            });
        let joint_matrix = match (skinned_mesh_inverse_bindpose, joints.get(joint)) {
            (Some(skinned_mesh_inverse_bindpose), Ok(transform)) => {
                transform.affine() * *skinned_mesh_inverse_bindpose
            }
            _ => Mat4::IDENTITY,
        };

        // Write in the new joint matrix, growing the staging buffer if
        // necessary.
        let buffer_index = skin_uniform_info.offset() as usize + joint_index;
        if current_staging_buffer.len() < buffer_index + 1 {
            current_staging_buffer.resize(buffer_index + 1, Mat4::IDENTITY);
        }
        current_staging_buffer[buffer_index] = joint_matrix;
    }

    // Record the number of joints.
    allocations.total_joints += skinned_mesh.joints.len();

    allocations
        .skin_uniform_info
        .insert(skinned_mesh_entity, skin_uniform_info);

    // BlissaDrift: Mark this skin so `prepare_skins` initializes its slot in
    // `prev_buffer` on its first visible frame.
    if !skinned_mesh.joints.is_empty() {
        allocations.added_skins.insert(skinned_mesh_entity);
    }
}

/// Deallocates a skin and removes it from the [`SkinUniforms`].
fn remove_skin(skin_uniforms: &mut SkinUniforms, skinned_mesh_entity: MainEntity) {
    remove_skin_from(&mut skin_uniforms.allocations, skinned_mesh_entity);
}

fn remove_skin_from(allocations: &mut SkinAllocations, skinned_mesh_entity: MainEntity) {
    // BlissaDrift: Drop any pending `prev_buffer` seed for a removed skin.
    allocations.added_skins.remove(&skinned_mesh_entity);

    let Some(old_skin_uniform_info) = allocations.skin_uniform_info.remove(&skinned_mesh_entity)
    else {
        return;
    };

    // Free the allocation.
    allocations.allocator.free(old_skin_uniform_info.allocation);

    // Update the total number of joints.
    allocations.total_joints -= old_skin_uniform_info.joints.len();
}

// NOTE: The skinned joints uniform buffer has to be bound at a dynamic offset per
// entity and so cannot currently be batched on WebGL 2.
pub fn no_automatic_skin_batching(
    mut commands: Commands,
    query: Query<Entity, (With<SkinnedMesh>, Without<NoAutomaticBatching>)>,
    render_device: Res<RenderDevice>,
) {
    if !skins_use_uniform_buffers(&render_device.limits()) {
        return;
    }

    for entity in &query {
        commands.entity(entity).try_insert(NoAutomaticBatching);
    }
}

// BlissaDrift: Regression tests for seeding `prev_buffer` on newly visible and reallocated skins.
#[cfg(test)]
mod tests {
    use super::*;
    use bevy_math::Vec3;

    /// Simulates the GPU double-buffer swap, full `current_buffer` upload, and targeted
    /// `prev_buffer` seeding performed by `prepare_skins` when buffers do not resize.
    fn upload_frame(
        staging: &[Mat4],
        allocations: &mut SkinAllocations,
        current_gpu: &mut Vec<Mat4>,
        prev_gpu: &mut Vec<Mat4>,
    ) {
        mem::swap(current_gpu, prev_gpu);
        current_gpu[..staging.len()].copy_from_slice(staging);
        for (byte_offset, range) in allocations.take_prev_seed_ranges(staging.len()) {
            let start = byte_offset as usize / size_of::<Mat4>();
            assert_eq!(start, range.start);
            prev_gpu[range.clone()].copy_from_slice(&staging[range]);
        }
    }

    fn make_skin(
        world: &mut World,
        bindposes: &mut Assets<SkinnedMeshInverseBindposes>,
        positions: &[Vec3],
    ) -> (MainEntity, SkinnedMesh) {
        let joints: Vec<Entity> = positions
            .iter()
            .map(|&p| world.spawn(GlobalTransform::from_translation(p)).id())
            .collect();
        let inv = bindposes.add(SkinnedMeshInverseBindposes::from(vec![
            Mat4::IDENTITY;
            positions.len()
        ]));
        let mesh_entity = MainEntity::from(world.spawn_empty().id());
        (
            mesh_entity,
            SkinnedMesh {
                inverse_bindposes: inv,
                joints,
            },
        )
    }

    #[test]
    fn newly_visible_skin_seeds_prev_buffer_without_overwriting_existing_skins() {
        let mut world = World::new();
        let mut bindposes = Assets::<SkinnedMeshInverseBindposes>::default();
        let mut staging = Vec::new();
        let mut allocations = SkinAllocations::new();
        let mut current_gpu = vec![Mat4::ZERO; 16];
        let mut prev_gpu = vec![Mat4::ZERO; 16];

        // Frame 1: street stand skin is visible.
        let (street_entity, street_skin) = make_skin(
            &mut world,
            &mut bindposes,
            &[Vec3::new(1.0, 2.0, 3.0), Vec3::new(4.0, 5.0, 6.0)],
        );
        {
            let mut joints_query = world.query::<&GlobalTransform>();
            let joints = joints_query.query(&world);
            add_skin_to(
                street_entity,
                &street_skin,
                &mut staging,
                &mut allocations,
                &bindposes,
                &joints,
            );
        }
        upload_frame(&staging, &mut allocations, &mut current_gpu, &mut prev_gpu);

        let street_offset = allocations.skin_uniform_info[&street_entity].offset() as usize;
        let street_frame1 = [
            Mat4::from_translation(Vec3::new(1.0, 2.0, 3.0)),
            Mat4::from_translation(Vec3::new(4.0, 5.0, 6.0)),
        ];
        assert_eq!(&current_gpu[street_offset..street_offset + 2], &street_frame1);
        assert_eq!(&prev_gpu[street_offset..street_offset + 2], &street_frame1);

        // Frame 2: street skin moves, and close stand skin becomes visible for the first time.
        let street_frame2 = [
            Mat4::from_translation(Vec3::new(1.5, 2.0, 3.0)),
            Mat4::from_translation(Vec3::new(4.5, 5.0, 6.0)),
        ];
        staging[street_offset..street_offset + 2].copy_from_slice(&street_frame2);

        let (close_entity, close_skin) = make_skin(
            &mut world,
            &mut bindposes,
            &[
                Vec3::new(10.0, 0.0, 0.0),
                Vec3::new(11.0, 0.0, 0.0),
                Vec3::new(12.0, 0.0, 0.0),
            ],
        );
        {
            let mut joints_query = world.query::<&GlobalTransform>();
            let joints = joints_query.query(&world);
            add_skin_to(
                close_entity,
                &close_skin,
                &mut staging,
                &mut allocations,
                &bindposes,
                &joints,
            );
        }
        upload_frame(&staging, &mut allocations, &mut current_gpu, &mut prev_gpu);

        let close_offset = allocations.skin_uniform_info[&close_entity].offset() as usize;
        let close_frame2 = [
            Mat4::from_translation(Vec3::new(10.0, 0.0, 0.0)),
            Mat4::from_translation(Vec3::new(11.0, 0.0, 0.0)),
            Mat4::from_translation(Vec3::new(12.0, 0.0, 0.0)),
        ];
        // Newly visible close skin has valid current joints in `prev_gpu` (not zeros).
        assert_eq!(&current_gpu[close_offset..close_offset + 3], &close_frame2);
        assert_eq!(&prev_gpu[close_offset..close_offset + 3], &close_frame2);
        // Existing street skin keeps its true frame 1 joints in `prev_gpu`.
        assert_eq!(&current_gpu[street_offset..street_offset + 2], &street_frame2);
        assert_eq!(&prev_gpu[street_offset..street_offset + 2], &street_frame1);

        // Frame 3: no newly added skins, so no `prev_buffer` seed ranges are emitted.
        assert!(allocations.take_prev_seed_ranges(staging.len()).is_empty());
    }

    #[test]
    fn reused_allocation_overwrites_stale_matrices_in_prev_buffer() {
        let mut world = World::new();
        let mut bindposes = Assets::<SkinnedMeshInverseBindposes>::default();
        let mut staging = Vec::new();
        let mut allocations = SkinAllocations::new();
        let mut current_gpu = vec![Mat4::ZERO; 16];
        let mut prev_gpu = vec![Mat4::ZERO; 16];

        let (old_entity, old_skin) = make_skin(
            &mut world,
            &mut bindposes,
            &[Vec3::new(99.0, 0.0, 0.0), Vec3::new(98.0, 0.0, 0.0)],
        );
        {
            let mut joints_query = world.query::<&GlobalTransform>();
            let joints = joints_query.query(&world);
            add_skin_to(
                old_entity,
                &old_skin,
                &mut staging,
                &mut allocations,
                &bindposes,
                &joints,
            );
        }
        let old_offset = allocations.skin_uniform_info[&old_entity].offset() as usize;
        upload_frame(&staging, &mut allocations, &mut current_gpu, &mut prev_gpu);

        // Remove old skin and add a new skin that reuses its freed allocation.
        remove_skin_from(&mut allocations, old_entity);
        let (new_entity, new_skin) = make_skin(
            &mut world,
            &mut bindposes,
            &[Vec3::new(2.0, 3.0, 4.0), Vec3::new(5.0, 6.0, 7.0)],
        );
        {
            let mut joints_query = world.query::<&GlobalTransform>();
            let joints = joints_query.query(&world);
            add_skin_to(
                new_entity,
                &new_skin,
                &mut staging,
                &mut allocations,
                &bindposes,
                &joints,
            );
        }
        let new_offset = allocations.skin_uniform_info[&new_entity].offset() as usize;
        assert_eq!(new_offset, old_offset, "allocator reuses freed slot");

        upload_frame(&staging, &mut allocations, &mut current_gpu, &mut prev_gpu);

        let expected = [
            Mat4::from_translation(Vec3::new(2.0, 3.0, 4.0)),
            Mat4::from_translation(Vec3::new(5.0, 6.0, 7.0)),
        ];
        assert_eq!(&prev_gpu[new_offset..new_offset + 2], &expected);
        assert_eq!(&current_gpu[new_offset..new_offset + 2], &expected);
    }

    #[test]
    fn removed_skin_before_upload_is_not_seeded() {
        let mut world = World::new();
        let mut bindposes = Assets::<SkinnedMeshInverseBindposes>::default();
        let mut staging = Vec::new();
        let mut allocations = SkinAllocations::new();

        let (entity, skin) = make_skin(&mut world, &mut bindposes, &[Vec3::ONE]);
        {
            let mut joints_query = world.query::<&GlobalTransform>();
            let joints = joints_query.query(&world);
            add_skin_to(
                entity,
                &skin,
                &mut staging,
                &mut allocations,
                &bindposes,
                &joints,
            );
        }
        remove_skin_from(&mut allocations, entity);
        assert!(allocations.take_prev_seed_ranges(staging.len()).is_empty());
    }
}
