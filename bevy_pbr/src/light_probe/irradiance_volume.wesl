import package::light_probe::{light_probe_iterator_new, light_probe_iterator_next};
import package::render::mesh_view_bindings::{
    irradiance_volumes,
    irradiance_volume,
    irradiance_volume_sampler,
    light_probes,
};
import package::render::clustered_forward::ClusterableObjectIndexRanges;

@if(LIGHTMAP) import package::render::mesh_view_types::LIGHT_PROBE_FLAG_AFFECTS_LIGHTMAPPED_MESH_DIFFUSE;

@if(IRRADIANCE_VOLUMES_ARE_USABLE)

/// See:
/// https://advances.realtimerendering.com/s2006/Mitchell-ShadingInValvesSourceEngine.pdf
/// Slide 28, "Ambient Cube Basis"
fn irradiance_volume_light(
    world_position: vec3<f32>,
    N: vec3<f32>,
    clusterable_object_index_ranges: ptr<function, ClusterableObjectIndexRanges>,
) -> vec3<f32> {
    // Find all irradiance volumes that contain the fragment. We're going to
    // accumulate all the irradiance from them in a weighted sum.
    var iterator = light_probe_iterator_new(
        world_position,
        /*is_irradiance_volume=*/ true,
        clusterable_object_index_ranges,
    );

    // BlissaDrift: nested finer irradiance volumes (e.g. a 1.5 m dressed street inside the 4 m Hart hall, #746/#749)
    // smoothly override coarser enclosing volumes via their falloff weight instead of being diluted 50/50.
    // Adjacent volumes of comparable size (within 2x box volume) still blend by weight as upstream Bevy does.
    var fine_weight = 0.0;
    var fine_irradiance = vec3(0.0);
    var best_inv_volume = 0.0;
    var rest_weight = 0.0;
    var rest_irradiance = vec3(0.0);

    while (true) {
        var query_result = light_probe_iterator_next(&iterator);

        // If there was no irradiance volume found, we're done.
        if (query_result.texture_index < 0) {
            break;
        }

        // If we're lightmapped, and the irradiance volume contributes no diffuse
        // light, then bail out.
        @if(LIGHTMAP)
        if ((query_result.flags & LIGHT_PROBE_FLAG_AFFECTS_LIGHTMAPPED_MESH_DIFFUSE) == 0u) {
            continue;
        }

        @if(MULTIPLE_LIGHT_PROBES_IN_ARRAY)
        let irradiance_volume_texture = irradiance_volumes[query_result.texture_index];
        @else
        let irradiance_volume_texture = irradiance_volume;

        let atlas_resolution = vec3<f32>(textureDimensions(irradiance_volume_texture));
        let resolution = vec3<f32>(textureDimensions(irradiance_volume_texture) / vec3(1u, 2u, 3u));

        // Make sure to clamp to the edges to avoid texture bleed.
        var unit_pos = (query_result.light_from_world * vec4(world_position, 1.0f)).xyz;
        let stp = clamp((unit_pos + 0.5) * resolution, vec3(0.5f), resolution - vec3(0.5f));
        let uvw = stp / atlas_resolution;

        // The bottom half of each cube slice is the negative part, so choose it if applicable on each
        // slice.
        let neg_offset = select(vec3(0.0f), vec3(0.5f), N < vec3(0.0f));

        let uvw_x = uvw + vec3(0.0f, neg_offset.x, 0.0f);
        let uvw_y = uvw + vec3(0.0f, neg_offset.y, 1.0f / 3.0f);
        let uvw_z = uvw + vec3(0.0f, neg_offset.z, 2.0f / 3.0f);

        let rgb_x = textureSampleLevel(irradiance_volume_texture, irradiance_volume_sampler, uvw_x, 0.0).rgb;
        let rgb_y = textureSampleLevel(irradiance_volume_texture, irradiance_volume_sampler, uvw_y, 0.0).rgb;
        let rgb_z = textureSampleLevel(irradiance_volume_texture, irradiance_volume_sampler, uvw_z, 0.0).rgb;

        // Use Valve's formula to sample.
        let NN = N * N;
        let contrib = (rgb_x * NN.x + rgb_y * NN.y + rgb_z * NN.z) * query_result.intensity *
            query_result.weight;

        let inv_volume =
            length(query_result.light_from_world[0].xyz) *
            length(query_result.light_from_world[1].xyz) *
            length(query_result.light_from_world[2].xyz);

        if (fine_weight == 0.0) {
            fine_irradiance = contrib;
            fine_weight = query_result.weight;
            best_inv_volume = inv_volume;
        } else if (inv_volume > best_inv_volume * 2.0) {
            rest_irradiance += fine_irradiance;
            rest_weight += fine_weight;
            fine_irradiance = contrib;
            fine_weight = query_result.weight;
            best_inv_volume = inv_volume;
        } else if (inv_volume * 2.0 < best_inv_volume) {
            rest_irradiance += contrib;
            rest_weight += query_result.weight;
        } else {
            fine_irradiance += contrib;
            fine_weight += query_result.weight;
            best_inv_volume = max(best_inv_volume, inv_volume);
        }
    }

    if (fine_weight > 0.0) {
        let fine_avg = fine_irradiance / fine_weight;
        if (rest_weight > 0.0 && fine_weight < 1.0) {
            let rest_avg = rest_irradiance / rest_weight;
            return mix(rest_avg, fine_avg, saturate(fine_weight));
        }
        return fine_avg;
    }
    if (rest_weight > 0.0) {
        return rest_irradiance / rest_weight;
    }
    return vec3(0.0);
}
