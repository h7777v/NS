#version 450
layout(set = 0, binding = 0) readonly buffer Packed { float data[]; };
layout(push_constant) uniform Push { mat4 mvp; uvec4 dims_mode; vec4 params; } pc;
layout(location = 0) out vec3 surface_normal;
layout(location = 1) out float surface_value;
layout(location = 2) flat out uint surface_bad;

bool bad_float(float value, out bool is_nan) {
    uint bits = floatBitsToUint(value);
    uint exponent = bits & 0x7f800000u;
    uint mantissa = bits & 0x007fffffu;
    is_nan = exponent == 0x7f800000u && mantissa != 0u;
    return exponent == 0x7f800000u;
}

bool q_value_at(ivec3 c, uvec3 dims, out float q) {
    c = clamp(c, ivec3(0), ivec3(dims) - 1);
    const ivec3 offsets[6] = ivec3[6](ivec3(-1,0,0), ivec3(1,0,0), ivec3(0,-1,0),
                                      ivec3(0,1,0), ivec3(0,0,-1), ivec3(0,0,1));
    vec3 samples[6];
    for (int i = 0; i < 6; ++i) {
        ivec3 p = clamp(c + offsets[i], ivec3(0), ivec3(dims) - 1);
        uint id = (uint(p.x) + uint(p.y) * dims.x + uint(p.z) * dims.x * dims.y) * 5u;
        samples[i] = vec3(data[id], data[id + 1u], data[id + 2u]);
        bool nx, ny, nz;
        if (bad_float(samples[i].x, nx) || bad_float(samples[i].y, ny) || bad_float(samples[i].z, nz)) return false;
    }
    mat3 gradient = mat3((samples[1] - samples[0]) * 0.5,
                         (samples[3] - samples[2]) * 0.5,
                         (samples[5] - samples[4]) * 0.5);
    mat3 squared = gradient * gradient;
    float divergence = gradient[0][0] + gradient[1][1] + gradient[2][2];
    q = 0.5 * (divergence * divergence - squared[0][0] - squared[1][1] - squared[2][2]);
    return true;
}

bool selected_cell(ivec3 c, uvec3 dims, bool q_mode) {
    if (any(lessThan(c, ivec3(0))) || any(greaterThanEqual(c, ivec3(dims)))) return false;
    uint id = uint(c.x) + uint(c.y) * dims.x + uint(c.z) * dims.x * dims.y;
    uint type = uint(round(data[id * 5u + 4u]));
    if (!q_mode) return type == 1u;
    float q;
    return type == 0u && q_value_at(c, dims, q) && q > pc.params.y;
}

void main() {
    uvec3 sd = pc.dims_mode.xyz;
    uint id = uint(gl_InstanceIndex);
    uvec3 sc = uvec3(id % sd.x, (id / sd.x) % sd.y, id / (sd.x * sd.y));
    uint cell = id * 5u;
    bool q_mode = pc.dims_mode.w == 2u;
    bool selected = q_mode ? selected_cell(ivec3(sc), sd, true) : uint(round(data[cell + 4u])) == 1u;
    if (!selected) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        surface_normal = vec3(0.0, 0.0, 1.0);
        surface_value = 0.0;
        surface_bad = 0u;
        return;
    }

    uint face = uint(gl_VertexIndex) / 6u;
    uint vertex = uint(gl_VertexIndex) % 6u;
    const ivec3 normals[6] = ivec3[6](ivec3(1,0,0), ivec3(-1,0,0), ivec3(0,1,0),
                                       ivec3(0,-1,0), ivec3(0,0,1), ivec3(0,0,-1));
    ivec3 neighbor = ivec3(sc) + normals[face];
    bool inside = all(greaterThanEqual(neighbor, ivec3(0))) && all(lessThan(neighbor, ivec3(sd)));
    if (inside) {
        if (selected_cell(neighbor, sd, q_mode)) {
            gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
            surface_normal = vec3(0.0, 0.0, 1.0);
            surface_value = 0.0;
            surface_bad = 0u;
            return;
        }
    }

    const int quad[6] = int[6](0, 1, 2, 0, 2, 3);
    const vec2 uv[4] = vec2[4](vec2(-1,-1), vec2(1,-1), vec2(1,1), vec2(-1,1));
    vec3 n = vec3(normals[face]);
    vec3 u = face < 2u ? vec3(0,1,0) : face < 4u ? vec3(1,0,0) : vec3(1,0,0);
    vec3 v = face < 2u ? vec3(0,0,1) : face < 4u ? vec3(0,0,1) : vec3(0,1,0);
    vec3 c = vec3(sc);
    vec3 center = (c + 0.5) / vec3(pc.dims_mode.xyz) - 0.5;
    vec3 half_cell = 0.5 / vec3(pc.dims_mode.xyz);
    vec3 position = center + n * half_cell + (u * uv[quad[vertex]].x + v * uv[quad[vertex]].y) * half_cell;
    gl_Position = pc.mvp * vec4(position, 1.0);
    vec3 smooth_normal = vec3(float(selected_cell(ivec3(sc) - ivec3(1,0,0), sd, q_mode)) - float(selected_cell(ivec3(sc) + ivec3(1,0,0), sd, q_mode)),
                              float(selected_cell(ivec3(sc) - ivec3(0,1,0), sd, q_mode)) - float(selected_cell(ivec3(sc) + ivec3(0,1,0), sd, q_mode)),
                              float(selected_cell(ivec3(sc) - ivec3(0,0,1), sd, q_mode)) - float(selected_cell(ivec3(sc) + ivec3(0,0,1), sd, q_mode)));
    surface_normal = length(smooth_normal) > 1.0e-5 ? normalize(smooth_normal) : n;
    surface_value = q_mode ? length(vec3(data[cell], data[cell + 1u], data[cell + 2u])) : data[cell + 3u];
    bool nan_x = false, nan_y = false, nan_z = false, nan_pressure = false;
    bool bad_x = bad_float(data[cell], nan_x);
    bool bad_y = bad_float(data[cell + 1u], nan_y);
    bool bad_z = bad_float(data[cell + 2u], nan_z);
    bool bad_p = !q_mode && bad_float(data[cell + 3u], nan_pressure);
    surface_bad = (bad_x || bad_y || bad_z || bad_p) ? (nan_x || nan_y || nan_z || nan_pressure ? 1u : 2u) : 0u;
}
