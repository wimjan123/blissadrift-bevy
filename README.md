# blissadrift-bevy

A patched fork of [Bevy](https://bevyengine.org/) `0.20.1` (upstream commit `a0577b5c6a7b208719dd761c5c6a7a539e472a97`) with targeted performance, rendering, audio, and bugfix patches.

Each crate directory holds the crates.io package layout with `bevy_dev_tools`, `bevy_feathers`, examples, and integration tests pruned to keep checkout size small.

## Usage

Patch `crates-io` in your workspace `Cargo.toml`, pinning a specific commit `rev`:

```toml
[patch.crates-io]
bevy = { git = "https://github.com/wimjan123/blissadrift-bevy.git", rev = "<commit-sha>" }
bevy_ecs = { git = "https://github.com/wimjan123/blissadrift-bevy.git", rev = "<commit-sha>" }
# ...all 67 crates in this repository
```

## Summary of patches over Bevy 0.20.1

All patches are marked with `// BlissaDrift:` in the source.

- **Rendering & lighting (`bevy_pbr`, `bevy_core_pipeline`, `bevy_render`, `bevy_post_process`, `bevy_camera`, `bevy_mesh`):**
  - Skip SSR BRDF sampling and raymarching when `fade == 0`.
  - Refresh atmosphere LUTs/cubemap (`AtmosphereEnvironmentMap::refresh`, `AtmosphereProbeRefresh`) and filter generated environment maps (`EnvironmentMapFilter`) only when changed; keep bind groups for unfiltered maps.
  - Merge bin unpacking and uniform allocation into a single compute dispatch per view, phase, and mesh class (`SceneUnpackingBatch`, `GpuSceneUnpackingJob`).
  - Batch adjacent mesh slab allocations into shared staging buffers (up to 8 MB) and fill them in parallel across compute threads; interleave vertex attributes in 64 KB CPU scratch chunks.
  - Allow replacing lightmap textures on already-drawn meshes (`LightmapSlab::replace`).
  - Support nested `IrradianceVolume` priority (>2x smaller volume blends smoothly over enclosing volume).
  - Support sky hemisphere ambient fill when ambient color alpha < 1 (`pbr_ambient.wesl`).
  - Blend up to 3 color grading LUTs in PBR Neutral tonemapping (`ColorGradingGlobal`).
  - Add `PipelineWarmupView` and reuse stable pipeline selections across views.
  - Add `EarlyCommandEncoding` to overlap command encoding with pass recording on high-core-count machines.
  - Add per-cascade shadow map GPU diagnostic spans and fix `close_span` ordering (`remove` instead of `swap_remove`).
  - Re-export `wgpu` timestamp query types (`QuerySet`, `QuerySetDescriptor`, `QueryType`, `ComputePassTimestampWrites`).
  - Single-thread `check_entities_needing_specialization` and `calculate_bounds` to avoid task-pool contention when few entities change.
  - Clean up `AutoExposure` buffers using render-world camera IDs.
  - Seed `SkinUniforms::prev_buffer` in `prepare_skins` for newly visible or reallocated skins so first-frame motion vectors do not sample zeros or stale joint matrices.
- **Audio (`bevy_audio`):**
  - Feedback delay network room reverb bus (`RoomAcoustics`, `Reverb`) on the mixer.
  - Deterministic per-frame audio mixing (`frame_audio.rs`) for synchronized video capture.
  - Fix inverted stereo ear order in `EarPositions::for_rodio`.
- **Assets, glTF & animation (`bevy_gltf`, `bevy_asset`, `bevy_world_serialization`, `bevy_animation`):**
  - Load glTF textures as awaited IO tasks instead of nested `IoTaskPool::scope` calls to prevent 2 MB stack overflows under concurrent loads.
  - Add `AssetServer::is_path_in_use` for live asset reload diagnostics.
  - Fix `WorldInstanceSpawner` crash when reloading nested `WorldAssetRoot` children whose parent was already despawned (`forget_instances_without_parent`).
  - Add `AnimationPlayer::hold_targets` to hold the last target pose while animation clocks continue.
  - Skin with up to 8 joint influences per vertex: load glTF `JOINTS_1`/`WEIGHTS_1` into `Mesh::ATTRIBUTE_JOINT_INDEX_1`/`ATTRIBUTE_JOINT_WEIGHT_1`, normalize the weights of both sets together to sum 1, include the second set in dynamic skinned bounds, and blend it in a `SKINNED_8` variant of the forward, prepass, shadow and motion-vector shaders.

## License

Dual-licensed under either of:

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- MIT License ([LICENSE-MIT](LICENSE-MIT))

at your option, matching upstream [Bevy](https://github.com/bevyengine/bevy).
