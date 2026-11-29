#version 450

layout(location = 0) in vec3 in_position;
layout(location = 1) in vec3 in_normal;
layout(location = 2) in vec2 in_uv;

layout(set = 0, binding = 0) uniform SceneData {
	mat4 view;
	mat4 proj;
	mat4 sun_view_proj;
	mat4 spot_view_proj;
	vec4 camera_pos;
	vec4 ambient;
	vec4 sun_dir;
	vec4 sun_color;
	ivec4 counts;
	ivec4 shadow_options;
} scene;

layout(set = 1, binding = 0) uniform ObjectData {
	mat4 model;
	mat4 normal_matrix;
	vec4 albedo;
	vec4 specular;
} object;

layout(location = 0) out vec3 world_pos;
layout(location = 1) out vec3 world_normal;
layout(location = 2) out vec2 uv;

void main() {
	uv = in_uv;
	vec4 wp = object.model * vec4(in_position, 1.0);
	world_pos = wp.xyz;
	world_normal = mat3(object.normal_matrix) * in_normal;
	gl_Position = scene.proj * scene.view * wp;
}
