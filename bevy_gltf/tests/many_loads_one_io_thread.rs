//! Queued glTF loads with textures do not run inside each other on one IO thread.

// BlissaDrift: a glTF load must not run the next glTF load on its own stack while it waits for its
// textures (found in #603).
//
// The loader used to wait for its textures in a blocking `IoTaskPool::scope`, and a waiting scope
// runs other queued tasks of the pool on the same thread: the next glTF load, which blocked in its
// own scope and ran the next one. The stack grew with the number of queued loads, so a world with
// many models overflowed the default thread stack.
//
// This is its own test binary so that it alone builds the `IoTaskPool`: one thread with the
// default stack, with a queue of glTF loads with two textures each.

use std::{path::Path, sync::mpsc};

use bevy_app::{App, TaskPoolPlugin};
use bevy_asset::{
    io::{
        memory::{Dir, MemoryAssetReader},
        AssetSourceBuilder, AssetSourceId,
    },
    AssetApp, AssetPlugin, AssetServer, Handle, LoadState,
};
use bevy_gltf::{Gltf, GltfPlugin};
use bevy_image::Image;
use bevy_mesh::MeshPlugin;
use bevy_tasks::{IoTaskPool, TaskPoolBuilder};
use bevy_world_serialization::WorldSerializationPlugin;

/// Rust's default stack for a spawned thread.
const STACK: usize = 2 * 1024 * 1024;

/// Far more loads than fit nested in `STACK`, also in an optimized build.
const LOADS: usize = 256;

/// Two textures, so the loader takes the path that spawns a task per texture.
const TWO_TEXTURES: &str = r#"
{
    "asset": { "version": "2.0" },
    "images": [{ "uri": "a.png" }, { "uri": "b.png" }],
    "textures": [{ "source": 0 }, { "source": 1 }]
}
"#;

#[test]
fn queued_gltf_loads_do_not_nest_on_one_io_thread() {
    IoTaskPool::get_or_init(|| {
        TaskPoolBuilder::new()
            .num_threads(1)
            .stack_size(STACK)
            .thread_name("IO Task Pool".to_string())
            .build()
    });

    let dir = Dir::default();
    for i in 0..LOADS {
        dir.insert_asset_text(Path::new(&format!("model_{i}.gltf")), TWO_TEXTURES);
    }
    let reader = MemoryAssetReader { root: dir };
    let mut app = App::new();
    app.register_asset_source(
        AssetSourceId::Default,
        AssetSourceBuilder::new(move || Box::new(reader.clone())),
    )
    .add_plugins((
        TaskPoolPlugin::default(),
        AssetPlugin::default(),
        WorldSerializationPlugin,
        MeshPlugin,
        GltfPlugin::default(),
    ))
    .init_asset::<Image>();
    app.finish();
    app.cleanup();
    app.update();

    // Hold the only IO thread until every load is queued, so each load finds the rest waiting.
    let (running, is_running) = mpsc::channel();
    let (release, released) = mpsc::channel::<()>();
    IoTaskPool::get()
        .spawn(async move {
            running.send(()).unwrap();
            released.recv().unwrap();
        })
        .detach();
    is_running.recv().unwrap();

    let asset_server = app.world().resource::<AssetServer>().clone();
    let handles: Vec<Handle<Gltf>> = (0..LOADS)
        .map(|i| asset_server.load(format!("model_{i}.gltf")))
        .collect();
    release.send(()).unwrap();

    for _ in 0..10_000 {
        app.update();
        let mut loaded = 0;
        for handle in &handles {
            match asset_server.get_load_state(handle.id()).unwrap() {
                LoadState::Loaded => loaded += 1,
                LoadState::Failed(err) => panic!("{err}"),
                _ => {}
            }
        }
        if loaded == LOADS {
            return;
        }
    }
    panic!("the glTF loads did not finish");
}
