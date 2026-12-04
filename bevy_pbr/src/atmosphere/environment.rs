use crate::{
    resources::{
        AtmosphereSampler, AtmosphereTextures, AtmosphereTransform,
        AtmosphereTransforms, AtmosphereTransformsOffset, GpuAtmosphere,
    },
    ExtractedAtmosphere, GpuAtmosphereSettings, GpuLights, LightMeta, ViewLightsUniformOffset,
};
use bevy_asset::{load_embedded_asset, AssetServer, Assets, Handle, RenderAssetUsages};
use bevy_ecs::{
    component::Component,
    entity::Entity,
    lifecycle::{Insert, Remove},
    observer::On,
    query::{Has, With, Without},
    resource::Resource,
    system::{Commands, Query, Res, ResMut},
    template::FromTemplate,
};
use bevy_image::Image;
use bevy_light::{
    AtmosphereEnvironmentMapLight, EnvironmentMapLight, GeneratedEnvironmentMapLight,
};
use bevy_math::{Quat, UVec2};
use bevy_render::{
    diagnostic::RecordDiagnostics,
    extract_component::{ComponentUniforms, DynamicUniformIndex, ExtractComponent},
    render_asset::RenderAssets,
    render_resource::{binding_types::*, *},
    renderer::{RenderContext, RenderDevice, ViewQuery},
    texture::{CachedTexture, GpuImage},
    view::{ViewUniform, ViewUniformOffset, ViewUniforms},
    RenderApp,
};
use bevy_utils::default;
use crate::light_probe::generate::EnvironmentMapFilter;
use core::sync::atomic::{AtomicBool, Ordering};
use tracing::warn;

// Render world representation of an environment map light for the atmosphere
#[derive(Component, ExtractComponent, Clone, FromTemplate)]
#[extract_app(RenderApp)]
// BlissaDrift: `AtmosphereProbeRefresh` goes with it, so a new environment map light draws at once (#504).
#[extract_component_sync_target((
    Self,
    AtmosphereProbeTextures,
    AtmosphereProbeBindGroups,
    AtmosphereProbeRefresh
))]
pub struct AtmosphereEnvironmentMap {
    pub environment_map: Handle<Image>,
    pub size: UVec2,
    // BlissaDrift: the game says when the sky changed, so the sky's light is not drawn and filtered anew every frame
    // (#504).
    /// Whether the sky changed since the environment map was last drawn: then this frame draws the sky view LUT, the
    /// cubemap and its filtered maps again. Without it they keep what they last drew; the transmittance and
    /// multiscattering LUTs and the aerial view LUT stay as they are. Starts as `true`; the
    /// first draw also waits for the pipelines.
    pub refresh: bool,
}

// BlissaDrift: which parts of the sky's light still have to be drawn (#504). Atomics, so the view systems that only
// read their view can mark what they drew.
/// Render-world state of a camera's [`AtmosphereEnvironmentMap`]: what still has to be drawn and what was drawn this
/// frame.
#[derive(Component, Default)]
pub struct AtmosphereProbeRefresh {
    /// The sky view LUT and the cubemap must be drawn again.
    pub(crate) draw: AtomicBool,
    /// The sky view LUT was drawn this frame, so the cubemap can be drawn from it.
    pub(crate) sky_drawn: AtomicBool,
    /// The cubemap was drawn this frame. The filters run before the views, so they take it up next frame.
    pub(crate) cubemap_drawn: AtomicBool,
    /// The LUT textures of the last frame: a different texture from the cache holds nothing yet.
    luts: Option<[TextureId; 3]>,
}

impl AtmosphereProbeRefresh {
    /// Whether this frame draws the sky view LUT and the cubemap.
    pub(crate) fn draws(&self) -> bool {
        self.draw.load(Ordering::Relaxed)
    }
}

// BlissaDrift: what the sky's light has to draw this frame (#504).
/// Takes up what the game asked and what was drawn last frame, before the textures and bind groups are prepared.
pub(super) fn schedule_atmosphere_probes(
    probes: Query<(
        Entity,
        &AtmosphereEnvironmentMap,
        Option<&AtmosphereTextures>,
        Option<&mut AtmosphereProbeRefresh>,
        Option<&EnvironmentMapFilter>,
    )>,
    mut commands: Commands,
) {
    for (entity, map, textures, refresh, filter) in probes {
        let Some(mut refresh) = refresh else {
            let first = AtmosphereProbeRefresh::default();
            first.draw.store(true, Ordering::Relaxed);
            commands.entity(entity).insert(first);
            continue;
        };
        let luts = textures.map(|textures| {
            [
                textures.transmittance_lut.texture.id(),
                textures.multiscattering_lut.texture.id(),
                textures.sky_view_lut.texture.id(),
            ]
        });
        let new_textures = luts != refresh.luts;
        refresh.luts = luts;
        let refresh = refresh.into_inner();
        if map.refresh || new_textures {
            *refresh.draw.get_mut() = true;
        }
        if core::mem::take(refresh.cubemap_drawn.get_mut())
            && let Some(filter) = filter
        {
            filter.request();
        }
        *refresh.sky_drawn.get_mut() = false;
    }
}

#[derive(Component)]
pub struct AtmosphereProbeTextures {
    pub environment: TextureView,
    pub transmittance_lut: CachedTexture,
    pub multiscattering_lut: CachedTexture,
    pub sky_view_lut: CachedTexture,
    pub aerial_view_lut: CachedTexture,
}

#[derive(Component)]
pub struct AtmosphereProbeBindGroups {
    pub environment: BindGroup,
}

#[derive(Resource)]
pub struct AtmosphereProbeLayouts {
    pub environment: BindGroupLayoutDescriptor,
}

#[derive(Resource)]
pub struct AtmosphereProbePipeline {
    pub environment: CachedComputePipelineId,
}

pub fn init_atmosphere_probe_layout(mut commands: Commands) {
    let environment = BindGroupLayoutDescriptor::new(
        "environment_bind_group_layout",
        &BindGroupLayoutEntries::with_indices(
            ShaderStages::COMPUTE,
            (
                // uniforms
                (0, uniform_buffer::<GpuAtmosphere>(true)),
                (1, uniform_buffer::<GpuAtmosphereSettings>(true)),
                (2, uniform_buffer::<AtmosphereTransform>(true)),
                (3, uniform_buffer::<ViewUniform>(true)),
                (4, uniform_buffer::<GpuLights>(true)),
                // atmosphere luts and sampler
                (8, texture_2d(TextureSampleType::default())), // transmittance
                (9, texture_2d(TextureSampleType::default())), // multiscattering
                (10, texture_2d(TextureSampleType::default())), // sky view
                (11, texture_3d(TextureSampleType::default())), // aerial view
                (12, sampler(SamplerBindingType::Filtering)),
                // output 2D array texture
                (
                    13,
                    texture_storage_2d_array(
                        TextureFormat::Rgba16Float,
                        StorageTextureAccess::WriteOnly,
                    ),
                ),
            ),
        ),
    );

    commands.insert_resource(AtmosphereProbeLayouts { environment });
}

pub(super) fn prepare_atmosphere_probe_bind_groups(
    probes: Query<(Entity, &AtmosphereProbeTextures), With<AtmosphereEnvironmentMap>>,
    render_device: Res<RenderDevice>,
    layouts: Res<AtmosphereProbeLayouts>,
    atmosphere_sampler: Res<AtmosphereSampler>,
    view_uniforms: Res<ViewUniforms>,
    lights_uniforms: Res<LightMeta>,
    atmosphere_transforms: Res<AtmosphereTransforms>,
    atmosphere_uniforms: Res<ComponentUniforms<GpuAtmosphere>>,
    settings_uniforms: Res<ComponentUniforms<GpuAtmosphereSettings>>,
    pipeline_cache: Res<PipelineCache>,
    mut commands: Commands,
) {
    for (entity, textures) in &probes {
        let environment = render_device.create_bind_group(
            "environment_bind_group",
            &pipeline_cache.get_bind_group_layout(&layouts.environment),
            &BindGroupEntries::with_indices((
                // uniforms
                (0, atmosphere_uniforms.binding().unwrap()),
                (1, settings_uniforms.binding().unwrap()),
                (2, atmosphere_transforms.uniforms().binding().unwrap()),
                (3, view_uniforms.uniforms.binding().unwrap()),
                (4, lights_uniforms.view_gpu_lights.binding().unwrap()),
                // atmosphere luts and sampler
                (8, &textures.transmittance_lut.default_view),
                (9, &textures.multiscattering_lut.default_view),
                (10, &textures.sky_view_lut.default_view),
                (11, &textures.aerial_view_lut.default_view),
                (12, &**atmosphere_sampler),
                // output 2D array texture
                (13, &textures.environment),
            )),
        );

        commands
            .entity(entity)
            .insert(AtmosphereProbeBindGroups { environment });
    }
}

pub(super) fn prepare_probe_textures(
    view_textures: Query<&AtmosphereTextures, With<ExtractedAtmosphere>>,
    probes: Query<(Entity, &AtmosphereEnvironmentMap), Without<AtmosphereProbeTextures>>,
    gpu_images: Res<RenderAssets<GpuImage>>,
    mut commands: Commands,
) {
    // Get the first view entity's textures to borrow
    let Some(view_textures) = view_textures.iter().next() else {
        return;
    };

    for (probe, render_env_map) in &probes {
        let Some(environment) = gpu_images.get(&render_env_map.environment_map) else {
            continue;
        };

        let environment_view = environment.texture.create_view(&TextureViewDescriptor {
            dimension: Some(TextureViewDimension::D2Array),
            ..Default::default()
        });

        commands.entity(probe).insert(AtmosphereProbeTextures {
            environment: environment_view,
            transmittance_lut: view_textures.transmittance_lut.clone(),
            multiscattering_lut: view_textures.multiscattering_lut.clone(),
            sky_view_lut: view_textures.sky_view_lut.clone(),
            aerial_view_lut: view_textures.aerial_view_lut.clone(),
        });
    }
}

pub fn init_atmosphere_probe_pipeline(
    pipeline_cache: Res<PipelineCache>,
    layouts: Res<AtmosphereProbeLayouts>,
    asset_server: Res<AssetServer>,
    mut commands: Commands,
) {
    let environment = pipeline_cache.queue_compute_pipeline(ComputePipelineDescriptor {
        label: Some("environment_pipeline".into()),
        layout: vec![layouts.environment.clone()],
        shader: load_embedded_asset!(asset_server.as_ref(), "environment.wesl"),
        ..default()
    });
    commands.insert_resource(AtmosphereProbePipeline { environment });
}

// Ensure power-of-two dimensions to avoid edge update issues on cubemap faces
pub fn validate_environment_map_size(size: UVec2) -> UVec2 {
    let new_size = UVec2::new(
        size.x.max(1).next_power_of_two(),
        size.y.max(1).next_power_of_two(),
    );
    if new_size != size {
        warn!(
            "Non-power-of-two AtmosphereEnvironmentMapLight size {}, correcting to {new_size}",
            size
        );
    }
    new_size
}

/// When [`AtmosphereEnvironmentMapLight`] is added to an entity, setup
/// [`AtmosphereEnvironmentMap`] and [`GeneratedEnvironmentMapLight`].
pub fn on_insert_atmosphere_environment_map_light(
    insert: On<Insert<AtmosphereEnvironmentMapLight>>,
    lights: Query<(
        &AtmosphereEnvironmentMapLight,
        Has<AtmosphereEnvironmentMap>,
    )>,
    mut commands: Commands,
    mut images: ResMut<Assets<Image>>,
) {
    let Ok((env_map_light, already_added_env_map)) = lights.get(insert.entity) else {
        return;
    };
    let Ok(mut entity) = commands.get_entity(insert.entity) else {
        return;
    };

    // Handle case where someone inserts a new AtmosphereEnvironmentMapLight component
    // on an entity that already has a AtmosphereEnvironmentMapLight component
    if already_added_env_map {
        entity.try_remove::<(
            AtmosphereEnvironmentMap,
            GeneratedEnvironmentMapLight,
            EnvironmentMapLight,
        )>();
    }

    let new_size = validate_environment_map_size(env_map_light.size);
    let mut environment_image = Image::new_fill(
        Extent3d {
            width: new_size.x,
            height: new_size.y,
            depth_or_array_layers: 6,
        },
        TextureDimension::D2,
        &[0; 8],
        TextureFormat::Rgba16Float,
        RenderAssetUsages::all(),
    );
    environment_image.texture_view_descriptor = Some(TextureViewDescriptor {
        dimension: Some(TextureViewDimension::Cube),
        ..Default::default()
    });
    environment_image.texture_descriptor.usage =
        TextureUsages::TEXTURE_BINDING | TextureUsages::STORAGE_BINDING | TextureUsages::COPY_SRC;

    let environment_handle = images.add(environment_image);

    entity.insert((
        AtmosphereEnvironmentMap {
            environment_map: environment_handle.clone(),
            size: new_size,
            refresh: true,
        },
        GeneratedEnvironmentMapLight {
            environment_map: environment_handle,
            intensity: env_map_light.intensity,
            rotation: Quat::IDENTITY,
            affects_lightmapped_mesh_diffuse: env_map_light.affects_lightmapped_mesh_diffuse,
        },
    ));
}

/// When [`AtmosphereEnvironmentMapLight`] is removed from an entity,
/// remove the related components.
pub fn on_remove_atmosphere_environment_map_light(
    remove: On<Remove<AtmosphereEnvironmentMapLight>>,
    mut commands: Commands,
) {
    if let Ok(mut entity) = commands.get_entity(remove.entity) {
        entity.try_remove::<(
            AtmosphereEnvironmentMap,
            GeneratedEnvironmentMapLight,
            EnvironmentMapLight,
        )>();
    }
}

pub fn atmosphere_environment(
    view: ViewQuery<(
        &DynamicUniformIndex<GpuAtmosphere>,
        &DynamicUniformIndex<GpuAtmosphereSettings>,
        &AtmosphereTransformsOffset,
        &ViewUniformOffset,
        &ViewLightsUniformOffset,
    )>,
    probe_query: Query<(
        &AtmosphereProbeBindGroups,
        &AtmosphereEnvironmentMap,
        Option<&AtmosphereProbeRefresh>,
    )>,
    pipeline_cache: Res<PipelineCache>,
    pipelines: Res<AtmosphereProbePipeline>,
    mut ctx: RenderContext,
) {
    let Some(environment_pipeline) = pipeline_cache.get_compute_pipeline(pipelines.environment)
    else {
        return;
    };

    let (
        atmosphere_uniforms_offset,
        settings_uniforms_offset,
        atmosphere_transforms_offset,
        view_uniforms_offset,
        lights_uniforms_offset,
    ) = view.into_inner();

    let diagnostics = ctx.diagnostic_recorder();
    let diagnostics = diagnostics.as_deref();
    let time_span = diagnostics.time_span(ctx.command_encoder(), "atmosphere_environment");

    for (bind_groups, env_map_light, refresh) in probe_query.iter() {
        // BlissaDrift: draw the cubemap only when the sky changed, and only from a sky view LUT drawn this frame
        // (#504).
        if let Some(refresh) = refresh {
            if !refresh.draws() || !refresh.sky_drawn.load(Ordering::Relaxed) {
                continue;
            }
            refresh.draw.store(false, Ordering::Relaxed);
            refresh.cubemap_drawn.store(true, Ordering::Relaxed);
        }
        let command_encoder = ctx.command_encoder();
        let mut pass = command_encoder.begin_compute_pass(&ComputePassDescriptor {
            label: Some("environment_pass"),
            timestamp_writes: None,
        });

        pass.set_pipeline(environment_pipeline);
        pass.set_bind_group(
            0,
            &bind_groups.environment,
            &[
                atmosphere_uniforms_offset.index(),
                settings_uniforms_offset.index(),
                atmosphere_transforms_offset.index(),
                view_uniforms_offset.offset,
                lights_uniforms_offset.offset,
            ],
        );

        pass.dispatch_workgroups(
            env_map_light.size.x / 8,
            env_map_light.size.y / 8,
            6, // 6 cubemap faces
        );
    }

    time_span.end(ctx.command_encoder());
}
