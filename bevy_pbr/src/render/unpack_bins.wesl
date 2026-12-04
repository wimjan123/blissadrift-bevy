//! A compute shader that unpacks bins.
//!
//! This shader runs before mesh preprocessing in order to generate
//! `PreprocessWorkItem`s from cached bins. One invocation of this shader
//! corresponds to one binned entity. Each shader invocation builds the work item
//! for its entity by copying over the mesh input uniform index and calculating
//! the position of the command in the indirect parameters buffer that will draw
//! that entity.
//!
//! BlissaDrift: a single dispatch covers every batch set of one (view, phase,
//! mesh indexed-ness) combination. The bins of all those batch sets are
//! concatenated, and each invocation looks up its batch set in the `jobs`
//! table. Upstream dispatched once per batch set, and wgpu puts a barrier
//! between dispatches that write the same buffer, so hundreds of tiny
//! dispatches cost more than the work itself (#504, voorstel 48).

import bevy_render::occlusion_culling::mesh_preprocess_types::{
    BinMetadata, PreprocessWorkItem, SceneUnpackingJob, SceneUnpackingMetadata
};

/// One mesh instance in a bin.
///
/// This corresponds to the CPU-side `GpuRenderBinnedMeshInstance` structure.
///
/// Note that this structure isn't sorted within the
/// `binned_mesh_instances` buffer. Instances from the same bin aren't
/// guaranteed to be adjacent to one another.
struct BinnedMeshInstance {
    /// The index of the `MeshInputUniform` corresponding to this mesh instance
    /// in the `MeshInputUniform` buffer.
    input_uniform_index: u32,
    /// The index of the bin that this mesh instance belongs to, within its
    /// batch set.
    bin_index: u32,
};

/// The number of threads in a workgroup.
const WORKGROUP_SIZE: u32 = 64u;

/// The totals for this (view, phase, mesh indexed-ness) combination.
@group(0) @binding(0) var<uniform> scene_unpacking_metadata: SceneUnpackingMetadata;

/// The input array of `BinnedMeshInstance`s of all batch sets, one batch set
/// after the other.
///
/// Note that this array isn't sorted within a batch set.
@group(0) @binding(1) var<storage> binned_mesh_instances: array<BinnedMeshInstance>;

/// The output list of `PreprocessWorkItem`s.
@group(0) @binding(2) var<storage, read_write> preprocess_work_items: array<PreprocessWorkItem>;

/// The bin metadata of all batch sets, one batch set after the other. It
/// contains the index of the GPU indirect parameters for each bin, relative to
/// the start of the indirect parameters for its batch set.
@group(0) @binding(3) var<storage> bin_metadata: array<BinMetadata>;

/// A mapping from the bin index to the metadata index within its batch set,
/// for all batch sets, one batch set after the other.
@group(0) @binding(4) var<storage> bin_index_to_bin_metadata_index: array<u32>;

/// One entry per batch set: where its data starts in the arrays above and
/// where its output goes.
@group(0) @binding(5) var<storage> jobs: array<SceneUnpackingJob>;

/// Returns the index of the batch set that owns the given binned mesh
/// instance: the last job whose `instance_start` is at most `instance`.
fn find_job(instance: u32) -> u32 {
    var lo = 0u;
    var hi = scene_unpacking_metadata.job_count;
    while (hi - lo > 1u) {
        let mid = (lo + hi) / 2u;
        if (jobs[mid].instance_start <= instance) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return lo;
}

@compute
@workgroup_size(64)
fn main(
    @builtin(global_invocation_id) global_invocation_id: vec3<u32>,
    @builtin(num_workgroups) num_workgroups: vec3<u32>
) {
    // Figure out which instance we're looking at. Large scenes spread the
    // workgroups over two dimensions.
    let global_id = global_invocation_id.x +
        global_invocation_id.y * num_workgroups.x * WORKGROUP_SIZE;
    if (global_id >= scene_unpacking_metadata.instance_count) {
        return;
    }

    let job = jobs[find_job(global_id)];

    // Unpack the `BinnedMeshInstance`.
    let input_uniform_index = binned_mesh_instances[global_id].input_uniform_index;
    let bin_index = binned_mesh_instances[global_id].bin_index;

    // Look up the indirect parameters index for this bin, relative to the first
    // indirect parameters offset for this batch set.
    let bin_metadata_index =
        job.bin_metadata_start + bin_index_to_bin_metadata_index[job.bin_index_start + bin_index];
    let indirect_parameters_offset = bin_metadata[bin_metadata_index].indirect_parameters_offset;

    // Determine the location we should write the work item to.
    let output_index = job.base_output_work_item_index + (global_id - job.instance_start);

    // Write out the resulting work item.
    preprocess_work_items[output_index].input_index = input_uniform_index;
    preprocess_work_items[output_index].output_or_indirect_parameters_index =
        job.base_indirect_parameters_index + indirect_parameters_offset;
}
