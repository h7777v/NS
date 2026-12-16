#version 450
layout(set = 0, binding = 0) readonly buffer LinePoints { float data[]; };
layout(push_constant) uniform Push { mat4 mvp; uvec4 dims_mode; vec4 params; } pc;
layout(location = 0) out vec3 color;
layout(location = 1) out float alpha;

bool valid_speed(float value) {
    uint bits = floatBitsToUint(value);
    return (bits & 0x7f800000u) != 0x7f800000u && value > 1.0e-8;
}

vec4 point_at(uint seed, uint steps, float index) {
    uint lo = uint(floor(index));
    uint hi = min(lo + 1u, steps - 1u);
    float blend = fract(index);
    uint first = (seed * steps + lo) * 4u;
    uint second = (seed * steps + hi) * 4u;
    return vec4(mix(vec3(data[first], data[first + 1u], data[first + 2u]),
                    vec3(data[second], data[second + 1u], data[second + 2u]), blend),
                mix(data[first + 3u], data[second + 3u], blend));
}

vec3 viridis(float t) {
    const vec3 stops[5] = vec3[5](vec3(0.267,0.005,0.329), vec3(0.230,0.322,0.546),
        vec3(0.128,0.567,0.551), vec3(0.369,0.789,0.383), vec3(0.993,0.906,0.144));
    float x = clamp(t, 0.0, 1.0) * 4.0;
    int i = min(int(x), 3);
    return mix(stops[i], stops[i + 1], fract(x));
}

void main() {
    uint steps = uint(pc.params.y);
    uint segment = uint(gl_VertexIndex) / 6u;
    uint corner = uint(gl_VertexIndex) % 6u;
    float span = max(float(steps) - 8.0, 1.0);
    uint seed_base = uint(gl_InstanceIndex) * steps * 4u;
    float seed_speed = data[seed_base + 3u];
    if (!valid_speed(seed_speed)) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        color = vec3(0.0);
        alpha = 0.0;
        return;
    }
    float head_index = 4.0 + mod(pc.params.z * seed_speed + float(gl_InstanceIndex) * 13.0, span) - float(segment);
    if (steps < 8u || head_index < 1.0 || head_index + 1.0 >= float(steps)) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        color = vec3(0.0);
        alpha = 0.0;
        return;
    }
    vec4 head = point_at(uint(gl_InstanceIndex), steps, head_index);
    vec4 tail = point_at(uint(gl_InstanceIndex), steps, head_index - 1.0);
    if (!valid_speed(head.w) || !valid_speed(tail.w)) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        color = vec3(0.0);
        alpha = 0.0;
        return;
    }
    vec4 clip_a = pc.mvp * vec4(head.xyz, 1.0);
    vec4 clip_b = pc.mvp * vec4(tail.xyz, 1.0);
    vec2 a = clip_a.xy / clip_a.w;
    vec2 b = clip_b.xy / clip_b.w;
    vec2 delta = b - a;
    vec2 normal = length(delta) > 1.0e-8 ? normalize(vec2(-delta.y, delta.x)) : vec2(0.0, 1.0);
    vec2 offset = normal * 0.0042;
    bool at_a = corner == 0u || corner == 1u || corner == 3u;
    bool positive = corner == 0u || corner == 2u || corner == 3u || corner == 4u;
    vec2 position = (at_a ? a : b) + (positive ? offset : -offset);
    float depth = at_a ? clip_a.z / clip_a.w : clip_b.z / clip_b.w;
    gl_Position = vec4(position, depth, 1.0);
    color = viridis(0.5 * (head.w + tail.w) / max(pc.params.x, 1.0e-8));
    alpha = 0.84 * (1.0 - float(segment) / 5.0);
}