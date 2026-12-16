#version 450
layout(set = 0, binding = 0) readonly buffer LinePoints { float data[]; };
layout(push_constant) uniform Push { mat4 mvp; uvec4 dims_mode; vec4 params; } pc;
layout(location = 0) out vec3 color;
void main() {
    uint segment = uint(gl_VertexIndex) / 6u;
    uint corner = uint(gl_VertexIndex) % 6u;
    uint step_count = uint(pc.params.y);
    uint first = (uint(gl_InstanceIndex) * step_count + segment) * 4u;
    uint second = first + 4u;
    vec4 clip_a = pc.mvp * vec4(data[first], data[first + 1u], data[first + 2u], 1.0);
    vec4 clip_b = pc.mvp * vec4(data[second], data[second + 1u], data[second + 2u], 1.0);
    vec2 a = clip_a.xy / clip_a.w;
    vec2 b = clip_b.xy / clip_b.w;
    vec2 direction = b - a;
    float direction_length = length(direction);
    vec2 normal = direction_length > 1.0e-8 ? vec2(-direction.y, direction.x) / direction_length : vec2(0.0, 1.0);
    vec2 offset = normal * 0.0028;
    vec2 position = corner == 0u || corner == 2u || corner == 3u ? a + offset : a - offset;
    if (corner == 2u || corner == 3u || corner == 5u) position = b + ((corner == 5u) ? -offset : offset);
    float z = corner == 0u || corner == 1u || corner == 4u ? clip_a.z / clip_a.w : clip_b.z / clip_b.w;
    gl_Position = vec4(position, z, 1.0);
    float value = 0.5 * (data[first + 3u] + data[second + 3u]);
    uint bits = floatBitsToUint(value);
    if ((bits & 0x7f800000u) == 0x7f800000u) color = vec3(1.0, 0.0, 0.86);
    else {
        float t = clamp(value / max(pc.params.x, 1.0e-8), 0.0, 1.0);
        color = t < 0.5 ? mix(vec3(0.267,0.005,0.329), vec3(0.128,0.567,0.551), t*2.0)
                        : mix(vec3(0.128,0.567,0.551), vec3(0.993,0.906,0.144), (t-0.5)*2.0);
    }
}
