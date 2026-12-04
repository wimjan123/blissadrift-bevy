use crate::{MeshPipelineKey, is_skinned};
use bevy_ecs::prelude::*;
use bevy_mesh::MeshVertexBufferLayoutRef;
use bevy_render::{extract_component::ExtractComponent, view::RetainedViewEntity, RenderApp};

/// BlissaDrift (#1067): specialize visible meshes using another camera's view keys and phases.
/// Attach to a [`bevy_camera::Camera`] without `Camera3d` so this view culls meshes but does not queue draws.
#[derive(Component, Clone, Copy, ExtractComponent)]
#[extract_app(RenderApp)]
pub struct PipelineWarmupView(pub Entity);

impl PipelineWarmupView {
    pub(crate) fn source(&self) -> RetainedViewEntity {
        RetainedViewEntity::new(self.0.into(), None, 0)
    }

    /// Keep a mesh's pipeline ID on the source view when its selection survives going out of sight.
    pub(crate) fn cache_view(
        view: RetainedViewEntity,
        source: RetainedViewEntity,
        layout: &MeshVertexBufferLayoutRef,
        key: MeshPipelineKey,
    ) -> RetainedViewEntity {
        // BlissaDrift (#1067): the global pipeline cache still warms for animated meshes. The selected ID may
        // change when the mesh comes back into view without its previous skin or morph data.
        if view != source
            && key.contains(MeshPipelineKey::MOTION_VECTOR_PREPASS)
            && (is_skinned(layout) || key.contains(MeshPipelineKey::MORPH_TARGETS))
        {
            return view;
        }
        source
    }
}
