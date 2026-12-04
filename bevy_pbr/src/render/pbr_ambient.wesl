import package::render::{
    pbr_lighting::{EnvBRDFApprox, F_AB},
    mesh_view_bindings::lights,
};

/// A precomputed `NdotV` is provided because it is computed regardless,
/// but `world_normal` and the view vector `V` are provided separately for more advanced uses.
fn ambient_light(
    world_position: vec4<f32>,
    world_normal: vec3<f32>,
    V: vec3<f32>,
    NdotV: f32,
    diffuse_color: vec3<f32>,
    specular_color: vec3<f32>,
    perceptual_roughness: f32,
    occlusion: vec3<f32>,
) -> vec3<f32> {
    let diffuse_ambient = EnvBRDFApprox(diffuse_color, F_AB(1.0, NdotV));
    let specular_ambient = EnvBRDFApprox(specular_color, F_AB(perceptual_roughness, NdotV));

    // No real world material has specular values under 0.02, so we use this range as a
    // "pre-baked specular occlusion" that extinguishes the fresnel term, for artistic control.
    // See: https://google.github.io/filament/Filament.md.html#specularocclusion
    let specular_occlusion = saturate(dot(specular_color, vec3(50.0 * 0.33)));

    // BlissaDrift: an ambient colour with an alpha below 1 is the fill light of a sky (#904). It comes from above:
    // the alpha is the share that reaches a surface facing straight down, half way between that and all of it a wall.
    // It lights a matte surface as a lamp would, albedo times brightness, and does not shine on a glossy one, so a wet
    // road does not mirror it (#316).
    let ground_share = lights.ambient_color.a;
    if (ground_share < 1.0) {
        let from_above = mix(ground_share, 1.0, 0.5 + 0.5 * world_normal.y);
        return diffuse_color * from_above * lights.ambient_color.rgb * occlusion;
    }
    return (diffuse_ambient + specular_ambient * specular_occlusion) * lights.ambient_color.rgb * occlusion;
}
