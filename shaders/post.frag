#version 450

layout(set = 0, binding = 0) uniform sampler2D scene_image;
layout(set = 0, binding = 1) uniform PostProcessData {
	vec4 params;
	uvec4 flags;
} post;

layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 out_color;

vec3 bright_sample(vec2 sample_uv, float threshold) {
	vec3 c = texture(scene_image, sample_uv).rgb;
	float brightness = max(c.r, max(c.g, c.b));
	return c * max(brightness - threshold, 0.0) / max(brightness, 0.001);
}

void main() {
	vec2 resolution = vec2(textureSize(scene_image, 0));
	vec2 texel = 1.0 / resolution;
	vec3 color = texture(scene_image, uv).rgb;

	if ((post.flags.x & 1u) != 0u) {
		vec3 bloom = vec3(0.0);
		vec2 offsets[12] = vec2[](
			vec2(1.0, 0.0), vec2(-1.0, 0.0), vec2(0.0, 1.0), vec2(0.0, -1.0),
			vec2(0.7, 0.7), vec2(-0.7, 0.7), vec2(0.7, -0.7), vec2(-0.7, -0.7),
			vec2(2.0, 0.0), vec2(-2.0, 0.0), vec2(0.0, 2.0), vec2(0.0, -2.0));
		for (int i = 0; i < 12; ++i)
			bloom += bright_sample(uv + offsets[i] * texel * post.params.z, post.params.x);
		color += bloom * (post.params.y / 12.0);
	}

	color = color / (color + vec3(1.0));
	if ((post.flags.x & 2u) != 0u)
		color = pow(max(color, 0.0), vec3(1.0 / 2.2));
	out_color = vec4(color, 1.0);
}
