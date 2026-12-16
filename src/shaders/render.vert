#version 450
layout(set = 0, binding = 0) readonly buffer Packed { float data[]; };
layout(push_constant) uniform Push { mat4 mvp; uvec4 dims_mode; vec4 params; vec4 physical; } pc;
layout(location = 0) out vec3 color;
layout(location = 1) out vec3 sample_position;

vec2 plane_corner(uint i) {
    const vec2 corners[6] = vec2[6](vec2(-1,-1), vec2(1,-1), vec2(1,1),
                                     vec2(-1,-1), vec2(1,1), vec2(-1,1));
    return corners[i];
}

void main() {
    if (pc.params.w == 5.0) {
        const vec3 corners[8] = vec3[8](vec3(-0.5,-0.5,-0.5), vec3(0.5,-0.5,-0.5), vec3(0.5,0.5,-0.5), vec3(-0.5,0.5,-0.5),
                                         vec3(-0.5,-0.5,0.5), vec3(0.5,-0.5,0.5), vec3(0.5,0.5,0.5), vec3(-0.5,0.5,0.5));
        const int edge[24] = int[24](0,1,1,2,2,3,3,0,4,5,5,6,6,7,7,4,0,4,1,5,2,6,3,7);
        gl_Position = pc.mvp * vec4(corners[edge[gl_VertexIndex]], 1.0);
        color = vec3(0.78, 0.84, 0.91);
        sample_position = vec3(0.0);
        return;
    }
    uint axis = min(uint(round(pc.params.y)), 2u);
    uvec3 sample_dims = pc.dims_mode.xyz;
    uint slice_samples = sample_dims[axis];
    uint slice_sample = min(uint(round(pc.params.z)), slice_samples - 1u);
    uvec2 plane_dims = axis == 0u ? sample_dims.yz : axis == 1u ? sample_dims.xz : sample_dims.xy;
    uint id = uint(gl_InstanceIndex);
    uvec2 plane_coord = uvec2(id % plane_dims.x, id / plane_dims.x);
    uvec3 sample_coord;
    if (axis == 0u) sample_coord = uvec3(slice_sample, plane_coord);
    else if (axis == 1u) sample_coord = uvec3(plane_coord.x, slice_sample, plane_coord.y);
    else sample_coord = uvec3(plane_coord, slice_sample);
    uvec3 c = sample_coord;
    uint base = id * 5u;
    float vx = data[base], vy = data[base + 1u], vz = data[base + 2u], pressure = data[base + 3u];
    uint type = uint(round(data[base + 4u]));
    uint bx = floatBitsToUint(vx), by = floatBitsToUint(vy), bz = floatBitsToUint(vz), bp = floatBitsToUint(pressure);
    bool bad_nan = (((bx & 0x7f800000u) == 0x7f800000u) && ((bx & 0x007fffffu) != 0u)) ||
                   (((by & 0x7f800000u) == 0x7f800000u) && ((by & 0x007fffffu) != 0u)) ||
                   (((bz & 0x7f800000u) == 0x7f800000u) && ((bz & 0x007fffffu) != 0u)) ||
                   (((bp & 0x7f800000u) == 0x7f800000u) && ((bp & 0x007fffffu) != 0u));
    bool bad_inf = (bx & 0x7fffffffu) == 0x7f800000u || (by & 0x7fffffffu) == 0x7f800000u ||
                   (bz & 0x7fffffffu) == 0x7f800000u || (bp & 0x7fffffffu) == 0x7f800000u;
    float value = pc.dims_mode.w == 1u ? vx : pc.dims_mode.w == 2u ? vy : pc.dims_mode.w == 3u ? vz :
                  pc.dims_mode.w == 4u ? pressure : length(vec3(vx, vy, vz));
    if (bad_nan) color = vec3(1.0, 0.0, 0.9);
    else if (bad_inf) color = vec3(1.0, 0.9, 0.0);
    else if (type == 1u) color = vec3(0.58, 0.61, 0.65);
    else if (type == 2u || c.x == 0u) color = vec3(0.05, 0.95, 0.92);
    else if (type == 3u || c.x + 1u == pc.dims_mode.x) color = vec3(1.0, 0.34, 0.13);
    else if (pc.dims_mode.w == 1u || pc.dims_mode.w == 2u || pc.dims_mode.w == 3u || pc.dims_mode.w == 4u) {
        float t = clamp(value / max(pc.params.x, 1.0e-20), -1.0, 1.0);
        color = t < 0.0 ? mix(vec3(0.05, 0.2, 0.85), vec3(0.04, 0.78, 0.7), t + 1.0) : mix(vec3(0.04, 0.78, 0.7), vec3(1.0, 0.18, 0.03), t);
    } else {
        float t = clamp(value / max(pc.params.x, 1.0e-20), 0.0, 1.0);
        color = t < 0.5 ? mix(vec3(0.02,0.12,0.35), vec3(0.02,0.82,0.92), t*2.0) : mix(vec3(0.02,0.82,0.92), vec3(1.0,0.16,0.01), (t-0.5)*2.0);
    }
    vec3 center = (vec3(c) + 0.5) / vec3(pc.dims_mode.xyz) - 0.5;
    vec3 position = center;
    vec2 quad = plane_corner(uint(gl_VertexIndex));
    vec2 offset = quad * 0.5 / vec2(pc.dims_mode[(axis + 1u) % 3u], pc.dims_mode[(axis + 2u) % 3u]);
    if (axis == 0u) position.yz += offset;
    else if (axis == 1u) position.xz += offset;
    else position.xy += offset;
    sample_position = vec3(sample_coord);
    if (axis == 0u) sample_position.yz += quad * 0.5;
    else if (axis == 1u) sample_position.xz += quad * 0.5;
    else sample_position.xy += quad * 0.5;
    gl_Position = pc.mvp * vec4(position, 1.0);
}
