#version 450
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 output_color;
void main() {
    float t = clamp(0.18 + 0.64 * uv.y + 0.12 * uv.x, 0.0, 1.0);
    vec3 bottom = vec3(0.018, 0.027, 0.035);
    vec3 top = vec3(0.075, 0.105, 0.12);
    output_color = vec4(mix(bottom, top, t), 1.0);
}