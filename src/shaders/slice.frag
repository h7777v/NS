#version 450
layout(set = 0, binding = 0) readonly buffer Packed { float data[]; };
layout(push_constant) uniform Push { mat4 mvp; uvec4 dims_mode; vec4 params; vec4 physical; } pc;
layout(location = 1) in vec3 sample_position;
layout(location = 0) out vec4 output_color;

uint sample_id(ivec3 c, uvec3 dims) {
    c = clamp(c, ivec3(0), ivec3(dims) - ivec3(1));
    return uint(c.x) + uint(c.y) * dims.x + uint(c.z) * dims.x * dims.y;
}

vec3 viridis(float t) {
    const vec3 stops[5] = vec3[5](vec3(0.267,0.005,0.329), vec3(0.230,0.322,0.546),
        vec3(0.128,0.567,0.551), vec3(0.369,0.789,0.383), vec3(0.993,0.906,0.144));
    t = clamp(t, 0.0, 1.0) * 4.0;
    int i = min(int(t), 3);
    return mix(stops[i], stops[i + 1], fract(t));
}

vec3 diverging(float t) {
    return t < 0.0 ? mix(vec3(0.12,0.28,0.78), vec3(0.94,0.95,0.90), t + 1.0)
                   : mix(vec3(0.94,0.95,0.90), vec3(0.72,0.12,0.16), t);
}

bool bad_float(float value) {
    return (floatBitsToUint(value) & 0x7f800000u) == 0x7f800000u;
}

uint cell_base(ivec3 c, uvec3 dims) {
    c = clamp(c, ivec3(0), ivec3(dims) - 1);
    return (uint(c.x) + uint(c.y) * dims.x + uint(c.z) * dims.x * dims.y) * 5u;
}

bool cell_velocity(ivec3 c, uvec3 dims, out vec3 velocity) {
    uint base = cell_base(c, dims);
    velocity = vec3(data[base], data[base + 1u], data[base + 2u]);
    return !bad_float(velocity.x) && !bad_float(velocity.y) && !bad_float(velocity.z);
}

bool derived_field(uint id, uint mode, uvec3 dims, out float value) {
    ivec3 c = ivec3(int(id % dims.x), int((id / dims.x) % dims.y), int(id / (dims.x * dims.y)));
    uint base = id * 5u;
    if (mode == 5u) {
        uint ref_base = cell_base(ivec3(0, c.y, c.z), dims);
        float u_ref = data[ref_base];
        float p_ref = data[ref_base + 3u];
        float pressure = data[base + 3u];
        float dynamic_pressure = 0.5 * pc.physical.x * u_ref * u_ref;
        if (bad_float(u_ref) || bad_float(p_ref) || bad_float(pressure) || !(dynamic_pressure > 1.0e-20)) return false;
        value = (pressure - p_ref) / dynamic_pressure;
        return !bad_float(value);
    }

    ivec3 lo_x = max(c - ivec3(1,0,0), ivec3(0));
    ivec3 hi_x = min(c + ivec3(1,0,0), ivec3(dims) - 1);
    ivec3 lo_y = max(c - ivec3(0,1,0), ivec3(0));
    ivec3 hi_y = min(c + ivec3(0,1,0), ivec3(dims) - 1);
    ivec3 lo_z = max(c - ivec3(0,0,1), ivec3(0));
    ivec3 hi_z = min(c + ivec3(0,0,1), ivec3(dims) - 1);
    vec3 vx0, vx1, vy0, vy1, vz0, vz1;
    if (!cell_velocity(lo_x,dims,vx0) || !cell_velocity(hi_x,dims,vx1) ||
        !cell_velocity(lo_y,dims,vy0) || !cell_velocity(hi_y,dims,vy1) ||
        !cell_velocity(lo_z,dims,vz0) || !cell_velocity(hi_z,dims,vz1)) return false;
    float dx = max(float(hi_x.x - lo_x.x) * pc.physical.y, pc.physical.y);
    float dy = max(float(hi_y.y - lo_y.y) * pc.physical.y, pc.physical.y);
    float dz = max(float(hi_z.z - lo_z.z) * pc.physical.y, pc.physical.y);
    float wx = (vz1.y - vz0.y) / dz - (vy1.z - vy0.z) / dy;
    float wy = (vx1.z - vx0.z) / dx - (vz1.x - vz0.x) / dz;
    float wz = (vy1.x - vy0.x) / dy - (vx1.y - vx0.y) / dx;
    value = length(vec3(wx, wy, wz));
    return !bad_float(value);
}

void main() {
    uvec3 dims = pc.dims_mode.xyz;
    uvec3 a = uvec3(floor(sample_position));
    uvec3 b = min(a + uvec3(1u), dims - uvec3(1u));
    vec3 f = clamp(fract(sample_position), 0.0, 1.0);
    uint axis = min(uint(round(pc.params.y)), 2u);
    uint coords[4];
    float weights[4];
    if (axis == 0u) {
        coords[0] = sample_id(ivec3(a.x,a.y,a.z),dims); coords[1] = sample_id(ivec3(a.x,b.y,a.z),dims);
        coords[2] = sample_id(ivec3(a.x,a.y,b.z),dims); coords[3] = sample_id(ivec3(a.x,b.y,b.z),dims);
        weights[0]=(1.0-f.y)*(1.0-f.z); weights[1]=f.y*(1.0-f.z); weights[2]=(1.0-f.y)*f.z; weights[3]=f.y*f.z;
    } else if (axis == 1u) {
        coords[0] = sample_id(ivec3(a.x,a.y,a.z),dims); coords[1] = sample_id(ivec3(b.x,a.y,a.z),dims);
        coords[2] = sample_id(ivec3(a.x,a.y,b.z),dims); coords[3] = sample_id(ivec3(b.x,a.y,b.z),dims);
        weights[0]=(1.0-f.x)*(1.0-f.z); weights[1]=f.x*(1.0-f.z); weights[2]=(1.0-f.x)*f.z; weights[3]=f.x*f.z;
    } else {
        coords[0] = sample_id(ivec3(a.x,a.y,a.z),dims); coords[1] = sample_id(ivec3(b.x,a.y,a.z),dims);
        coords[2] = sample_id(ivec3(a.x,b.y,a.z),dims); coords[3] = sample_id(ivec3(b.x,b.y,a.z),dims);
        weights[0]=(1.0-f.x)*(1.0-f.y); weights[1]=f.x*(1.0-f.y); weights[2]=(1.0-f.x)*f.y; weights[3]=f.x*f.y;
    }

    vec3 velocity = vec3(0.0);
    float pressure = 0.0;
    float derived = 0.0;
    float total_weight = 0.0;
    uint nearest_type = 0u;
    float nearest_weight = -1.0;
    bool invalid_nan = false;
    bool invalid_inf = false;
    for (int i = 0; i < 4; ++i) {
        uint base = coords[i] * 5u;
        uint type = uint(round(data[base + 4u]));
        if (weights[i] > nearest_weight) { nearest_weight = weights[i]; nearest_type = type; }
        if (type == 1u || weights[i] <= 0.0) continue;
        vec3 v = vec3(data[base], data[base + 1u], data[base + 2u]);
        float p = data[base + 3u];
        bool bad = bad_float(v.x) || bad_float(v.y) || bad_float(v.z) || bad_float(p);
        bool nan_value = (bad_float(v.x) && (floatBitsToUint(v.x) & 0x007fffffu) != 0u) ||
                 (bad_float(v.y) && (floatBitsToUint(v.y) & 0x007fffffu) != 0u) ||
                 (bad_float(v.z) && (floatBitsToUint(v.z) & 0x007fffffu) != 0u) ||
                 (bad_float(p) && (floatBitsToUint(p) & 0x007fffffu) != 0u);
        invalid_nan = invalid_nan || nan_value;
        invalid_inf = invalid_inf || bad;
        if (bad) continue;
        velocity += weights[i] * v;
        pressure += weights[i] * p;
        if (pc.dims_mode.w == 5u || pc.dims_mode.w == 6u) {
            float field_value;
            if (!derived_field(coords[i], pc.dims_mode.w, dims, field_value)) invalid_nan = true;
            else derived += weights[i] * field_value;
        }
        total_weight += weights[i];
    }
    if (invalid_nan) { output_color = vec4(1.0,0.0,0.86,1.0); return; }
    if (invalid_inf) { output_color = vec4(1.0,0.0,0.86,1.0); return; }
    if (nearest_type == 1u) discard;
    if (total_weight <= 1.0e-8) { output_color = vec4(1.0,0.0,0.86,1.0); return; }
    velocity /= total_weight;
    pressure /= total_weight;
    if (nearest_type == 2u) { output_color = vec4(0.05,0.95,0.92,1.0); return; }
    if (nearest_type == 3u) { output_color = vec4(1.0,0.34,0.13,1.0); return; }

    float value = pc.dims_mode.w == 1u ? velocity.x : pc.dims_mode.w == 2u ? velocity.y :
                  pc.dims_mode.w == 3u ? velocity.z : pc.dims_mode.w == 4u ? pressure :
                  pc.dims_mode.w == 5u || pc.dims_mode.w == 6u ? derived / total_weight : length(velocity);
    float range = max(pc.params.x, 1.0e-8);
    vec3 color = pc.dims_mode.w >= 1u && pc.dims_mode.w <= 5u
        ? diverging(clamp(value / range, -1.0, 1.0)) : viridis(clamp(value / range, 0.0, 1.0));
    if (abs(value) > range) color = mix(color, vec3(1.0,0.82,0.05), 0.35);
    if (pc.params.w > 0.5) {
        float normalized = pc.dims_mode.w >= 1u && pc.dims_mode.w <= 5u
            ? 0.5 * (value / range + 1.0) : value / range;
        float phase = normalized * 12.0;
        float fraction = fract(phase);
        float distance_to_line = min(fraction, 1.0 - fraction);
        if (distance_to_line < fwidth(phase) * 1.35) color = mix(color, vec3(0.02,0.025,0.03), 0.72);
    }
    output_color = vec4(color,1.0);
}
