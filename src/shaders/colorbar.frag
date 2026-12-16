#version 450
layout(location = 0) in float value;
layout(push_constant) uniform Push { mat4 mvp; uvec4 dims_mode; vec4 params; vec4 physical; } pc;
layout(location = 0) out vec4 output_color;
vec3 viridis(float t) {
    const vec3 stops[5] = vec3[5](vec3(0.267,0.005,0.329), vec3(0.230,0.322,0.546),
        vec3(0.128,0.567,0.551), vec3(0.369,0.789,0.383), vec3(0.993,0.906,0.144));
    float x = clamp(t, 0.0, 1.0) * 4.0;
    int i = min(int(x), 3);
    return mix(stops[i], stops[i + 1], fract(x));
}
vec3 diverging(float t) {
    return t < 0.0 ? mix(vec3(0.12,0.28,0.78), vec3(0.96,0.97,0.94), t + 1.0)
                   : mix(vec3(0.96,0.97,0.94), vec3(0.72,0.12,0.16), t);
}
void main() {
    float t = clamp(value, 0.0, 1.0);
    vec3 c = (pc.dims_mode.w == 0u || pc.dims_mode.w == 6u) ? viridis(t) : diverging(t * 2.0 - 1.0);
    float tick = min(min(abs(t), abs(t - 1.0)), min(abs(t - 0.5), min(abs(t - 0.25), abs(t - 0.75))));
    if (tick < fwidth(t) * 1.2) c *= 0.28;
    output_color = vec4(c, 1.0);
}
