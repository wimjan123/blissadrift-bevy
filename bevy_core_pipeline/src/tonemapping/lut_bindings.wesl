@group(0) @binding(constants::TONEMAPPING_LUT_TEXTURE_BINDING_INDEX) var dt_lut_texture: texture_3d<f32>;
@group(0) @binding(constants::TONEMAPPING_LUT_SAMPLER_BINDING_INDEX) var dt_lut_sampler: sampler;

@if(CREATIVE_LUT_ATLAS) @group(0) @binding(5) var agx_lut_texture: texture_3d<f32>;
@if(CREATIVE_LUT_ATLAS) @group(0) @binding(6) var agx_lut_sampler: sampler;

