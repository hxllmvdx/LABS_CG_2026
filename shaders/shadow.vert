#version 450

layout(location = 0) in vec3 in_position;

layout(set = 1, binding = 0) uniform ObjectData {
	mat4 model;
	mat4 normal_matrix;
	vec4 albedo;
	vec4 specular;
} object;

layout(push_constant) uniform ShadowPushConstant {
	mat4 view_proj;
} shadow;

void main() {
	gl_Position = shadow.view_proj * object.model * vec4(in_position, 1.0);
}
