#version 450
layout(set = 0, binding = 0) readonly buffer Packed { float data[]; };
layout(push_constant) uniform Push { mat4 mvp; uvec4 dims_mode; vec4 params; } pc;
layout(location = 0) out vec3 color;

bool bad_value(float value) {
    return (floatBitsToUint(value) & 0x7f800000u) == 0x7f800000u;
}

void main() {
    uint id = uint(gl_InstanceIndex);
    uint base = id * 5u;
    bool bad = bad_value(data[base]) || bad_value(data[base + 1u]) ||
               bad_value(data[base + 2u]) || bad_value(data[base + 3u]);
    if (!bad) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        color = vec3(1.0, 0.0, 0.86);
        return;
    }

    bool nan_value = ((floatBitsToUint(data[base]) & 0x7f800000u) == 0x7f800000u &&
                      (floatBitsToUint(data[base]) & 0x007fffffu) != 0u) ||
                     ((floatBitsToUint(data[base + 1u]) & 0x7f800000u) == 0x7f800000u &&
                      (floatBitsToUint(data[base + 1u]) & 0x007fffffu) != 0u) ||
                     ((floatBitsToUint(data[base + 2u]) & 0x7f800000u) == 0x7f800000u &&
                      (floatBitsToUint(data[base + 2u]) & 0x007fffffu) != 0u) ||
                     ((floatBitsToUint(data[base + 3u]) & 0x7f800000u) == 0x7f800000u &&
                      (floatBitsToUint(data[base + 3u]) & 0x007fffffu) != 0u);
    uvec3 coord = uvec3(id % pc.dims_mode.x,
                        (id / pc.dims_mode.x) % pc.dims_mode.y,
                        id / (pc.dims_mode.x * pc.dims_mode.y));
    vec3 position = (vec3(coord) + 0.5) / vec3(pc.dims_mode.xyz) - 0.5;
    uint axis = uint(gl_VertexIndex) / 2u;
    float direction = (uint(gl_VertexIndex) & 1u) == 0u ? -1.0 : 1.0;
    position[axis] += direction * 0.012;
    gl_Position = pc.mvp * vec4(position, 1.0);
    color = nan_value ? vec3(1.0, 0.0, 0.86) : vec3(1.0, 0.9, 0.05);
}