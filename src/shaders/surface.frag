#version 450
layout(push_constant) uniform Push { mat4 mvp; uvec4 dims_mode; vec4 params; } pc;
layout(location = 0) in vec3 surface_normal;
layout(location = 1) in float surface_value;
layout(location = 2) flat in uint surface_bad;
layout(location = 0) out vec4 output_color;
vec3 diverging(float t) {
	return t < 0.0 ? mix(vec3(0.12,0.28,0.78), vec3(0.96,0.97,0.94), t + 1.0)
				   : mix(vec3(0.96,0.97,0.94), vec3(0.72,0.12,0.16), t);
}
vec3 viridis(float t) {
	const vec3 stops[5] = vec3[5](vec3(0.267,0.005,0.329), vec3(0.230,0.322,0.546),
		vec3(0.128,0.567,0.551), vec3(0.369,0.789,0.383), vec3(0.993,0.906,0.144));
	float x = clamp(t, 0.0, 1.0) * 4.0;
	int i = min(int(x), 3);
	return mix(stops[i], stops[i + 1], fract(x));
}
void main() {
	if (surface_bad != 0u) {
		output_color = vec4(1.0, 0.0, 0.86, 1.0);
		return;
	}
	vec3 normal = normalize(surface_normal);
	vec3 light = normalize(vec3(-0.45, 0.75, 0.85));
	float diffuse = max(dot(normal, light), 0.0);
	float lighting = 0.38 + 0.62 * diffuse;
	vec3 base = vec3(0.57, 0.61, 0.65);
	if (pc.dims_mode.w == 2u) {
		base = viridis(surface_value / max(pc.params.z, 1.0e-8));
	} else if (pc.dims_mode.w == 1u) {
		float midpoint = 0.5 * (pc.params.y + pc.params.z);
		float half_range = max(0.5 * abs(pc.params.z - pc.params.y), 1.0e-8);
		base = diverging(clamp((surface_value - midpoint) / half_range, -1.0, 1.0));
	}
	output_color = vec4(base * lighting, pc.params.w == 1.0 ? 0.30 : 1.0);
}
