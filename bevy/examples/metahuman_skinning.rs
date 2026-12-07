//! BlissaDrift: Render the same MetaHuman pose through both Bevy skinning variants.
//!
//! From the fork root, point Cargo at the fork's crates, then run with
//! `<ProefMan_Body.glb> <output.png> [--four]`. Omit `--four` for all eight influences.
//!
//! ```sh
//! config=$(mktemp --suffix=.toml)
//! {
//!     echo '[patch.crates-io]'
//!     for manifest in bevy*/Cargo.toml; do
//!         crate=${manifest%/Cargo.toml}
//!         printf '%s = { path = "%s/%s" }\n' "$crate" "$PWD" "$crate"
//!     done
//! } > "$config"
//! cargo --config "$config" run --manifest-path bevy/Cargo.toml --example metahuman_skinning \
//!     --no-default-features --features default_app,3d_bevy_render,scene,png,multi_threaded -- \
//!     ~/.cache/blissadrift/unreal/metahuman-proef/export/mesh/ProefMan_Body.glb eight.png
//! ```

use std::{path::PathBuf, time::Duration};

use bevy::{
    app::ScheduleRunnerPlugin,
    asset::{AssetMetaCheck, LoadState, RecursiveDependencyLoadState},
    camera::{RenderTarget, ScalingMode},
    core_pipeline::prepass::{DepthPrepass, MotionVectorPrepass, NormalPrepass},
    ecs as bevy_ecs,
    gltf::GltfAssetLabel,
    mesh::skinning::SkinnedMesh,
    prelude::*,
    render::{
        render_resource::TextureFormat,
        view::screenshot::{Screenshot, ScreenshotCaptured},
        RenderPlugin,
    },
    transform::helper::TransformHelper,
    window::{ExitCondition, WindowPlugin},
    world_serialization::WorldInstanceReady,
};

#[derive(Resource)]
struct Probe {
    asset: String,
    output: PathBuf,
    four_influences: bool,
    scene: Handle<WorldAsset>,
    target: Handle<Image>,
    posed_frame: Option<u32>,
}

fn main() -> AppExit {
    let mut args = std::env::args_os().skip(1);
    let input = PathBuf::from(args.next().expect("expected the path to ProefMan_Body.glb"))
        .canonicalize()
        .expect("cannot open the GLB path");
    let output = PathBuf::from(args.next().expect("expected an output PNG path"));
    let four_influences = match args.next() {
        None => false,
        Some(arg) if arg == "--four" => true,
        Some(arg) => panic!("unknown option: {arg:?}"),
    };
    assert!(args.next().is_none(), "too many arguments");

    let plugins = DefaultPlugins
        .set(AssetPlugin {
            file_path: input.parent().unwrap().to_string_lossy().into_owned(),
            meta_check: AssetMetaCheck::Never,
            ..default()
        })
        .set(WindowPlugin {
            primary_window: None,
            exit_condition: ExitCondition::DontExit,
            ..default()
        })
        .set(RenderPlugin {
            synchronous_pipeline_compilation: true,
            ..default()
        });
    #[cfg(feature = "bevy_winit")]
    let plugins = plugins.disable::<bevy::winit::WinitPlugin>();

    App::new()
        .add_plugins((
            plugins,
            ScheduleRunnerPlugin::run_loop(Duration::from_millis(16)),
        ))
        .insert_resource(Probe {
            asset: input.file_name().unwrap().to_string_lossy().into_owned(),
            output,
            four_influences,
            scene: Handle::default(),
            target: Handle::default(),
            posed_frame: None,
        })
        .insert_resource(ClearColor(Color::srgb(0.10, 0.13, 0.17)))
        .add_systems(Startup, setup)
        .add_systems(Update, capture)
        .run()
}

fn setup(
    mut commands: Commands,
    assets: Res<AssetServer>,
    mut probe: ResMut<Probe>,
    mut images: ResMut<Assets<Image>>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    probe.scene = assets.load(GltfAssetLabel::Scene(0).from_asset(probe.asset.clone()));
    commands
        .spawn(WorldAssetRoot(probe.scene.clone()))
        .observe(pose);

    probe.target = images.add(Image::new_target_texture(
        1280,
        1100,
        TextureFormat::Rgba8UnormSrgb,
        None,
    ));
    commands.spawn((
        Camera3d::default(),
        RenderTarget::Image(probe.target.clone().into()),
        Projection::Orthographic(OrthographicProjection {
            scaling_mode: ScalingMode::FixedVertical {
                viewport_height: 2.12,
            },
            ..OrthographicProjection::default_3d()
        }),
        Transform::from_xyz(2.2, 1.55, 3.8).looking_at(Vec3::new(0.14, 0.99, 0.16), Vec3::Y),
        DepthPrepass,
        NormalPrepass,
        MotionVectorPrepass,
    ));
    commands.spawn((
        DirectionalLight {
            illuminance: 12_000.0,
            shadow_maps_enabled: true,
            ..default()
        },
        Transform::from_xyz(2.0, 4.0, 3.0).looking_at(Vec3::ZERO, Vec3::Y),
    ));
    commands.spawn((
        Mesh3d(meshes.add(Plane3d::default().mesh().size(8.0, 8.0))),
        MeshMaterial3d(materials.add(Color::srgb(0.35, 0.40, 0.44))),
        Transform::from_xyz(0.0, -0.02, 0.0),
    ));
}

fn pose(
    _: On<WorldInstanceReady>,
    mut probe: ResMut<Probe>,
    frame: Res<bevy::diagnostic::FrameCount>,
    names: Query<(Entity, &Name, &ChildOf)>,
    bodies: Query<(&Mesh3d, &SkinnedMesh)>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut transforms: ParamSet<(TransformHelper, Query<&mut Transform>)>,
) {
    let (body, skin) = bodies.single().expect("expected one skinned body");
    let mut mesh = meshes.get_mut(&body.0).expect("body mesh was not loaded");
    assert!(mesh.contains_attribute(Mesh::ATTRIBUTE_JOINT_INDEX_1));
    assert!(mesh.contains_attribute(Mesh::ATTRIBUTE_JOINT_WEIGHT_1));

    if probe.four_influences {
        mesh.remove_attribute(Mesh::ATTRIBUTE_JOINT_INDEX_1);
        mesh.remove_attribute(Mesh::ATTRIBUTE_JOINT_WEIGHT_1);
        mesh.normalize_joint_weights();
        mesh.generate_skinned_mesh_bounds()
            .expect("four-influence bounds");
    }

    let bone = |bone_name: &str| {
        let (entity, _, parent) = names
            .iter()
            .find(|(_, name, _)| name.as_str() == bone_name)
            .unwrap_or_else(|| panic!("missing bone {bone_name}"));
        (entity, parent.parent())
    };
    let arm = bone("upperarm_l");
    let thigh = bone("thigh_l");
    let calf = bone("calf_l");
    let (arm_axis, leg_axis) = {
        let helper = transforms.p0();
        let position = |entity| {
            helper
                .compute_global_transform(entity)
                .unwrap()
                .translation()
        };
        (
            (position(bone("lowerarm_l").0) - position(arm.0))
                .cross(Vec3::Y)
                .normalize(),
            (position(calf.0) - position(thigh.0))
                .cross(Vec3::Z)
                .normalize(),
        )
    };
    for ((joint, parent), axis, degrees) in [
        (arm, arm_axis, 90.0_f32),
        (thigh, leg_axis, 90.0),
        (calf, -leg_axis, 110.0),
    ] {
        let parent_rotation = transforms
            .p0()
            .compute_global_transform(parent)
            .unwrap()
            .rotation();
        let local_axis = parent_rotation.inverse() * axis;
        let mut local_transforms = transforms.p1();
        let mut local = local_transforms.get_mut(joint).unwrap();
        local.rotation = Quat::from_axis_angle(local_axis, degrees.to_radians()) * local.rotation;
    }
    info!("Posed {} joints worth of skin data", skin.joints.len());
    probe.posed_frame = Some(frame.0);
}

fn capture(
    mut commands: Commands,
    probe: Res<Probe>,
    assets: Res<AssetServer>,
    frame: Res<bevy::diagnostic::FrameCount>,
    time: Res<Time<Real>>,
) {
    if let Some((load, _, dependencies)) = assets.get_load_states(probe.scene.id()) {
        if let LoadState::Failed(err) = load {
            panic!("GLB load failed: {err}");
        }
        if let RecursiveDependencyLoadState::Failed(err) = dependencies {
            panic!("GLB dependency load failed: {err}");
        }
    }
    assert!(
        time.elapsed_secs() < 60.0,
        "timed out waiting for the render"
    );

    // Give the prepass and shadows time to render, including a previous skin for motion vectors.
    if probe.posed_frame.is_some_and(|posed| frame.0 == posed + 8) {
        let output = probe.output.clone();
        commands
            .spawn(Screenshot::image(probe.target.clone()))
            .observe(
                move |capture: On<ScreenshotCaptured>, mut exit: MessageWriter<AppExit>| {
                    capture
                        .image
                        .clone()
                        .try_into_dynamic()
                        .expect("read render target")
                        .into_rgb8()
                        .save(&output)
                        .expect("write screenshot PNG");
                    info!("Saved {}", output.display());
                    exit.write(AppExit::Success);
                },
            );
    }
}
