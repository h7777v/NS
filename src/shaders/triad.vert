#version 450
layout(push_constant) uniform Push { mat4 mvp; uvec4 dims_mode; vec4 params; vec4 physical; } pc;
layout(location = 0) out vec3 color;
void main() {
    uint vertex = uint(gl_VertexIndex);
    uint axis = vertex < 6u ? vertex / 2u : vertex < 10u ? 0u : vertex < 16u ? 1u : 2u;
    vec3 direction = axis == 0u ? vec3(1,0,0) : axis == 1u ? vec3(0,1,0) : vec3(0,0,1);
    vec4 origin_clip = pc.mvp * vec4(0.0, 0.0, 0.0, 1.0);
    vec4 axis_clip = pc.mvp * vec4(direction * 0.24, 1.0);
    vec2 origin_projected = origin_clip.xy / origin_clip.w;
    vec2 axis_projected = axis_clip.xy / axis_clip.w;
    vec2 screen_direction = axis_projected - origin_projected;
    if (length(screen_direction) < 1.0e-5) screen_direction = direction.xy;
    screen_direction = normalize(screen_direction);
    vec2 anchor = vec2(0.84, -0.78);
    vec2 position;
    if (vertex < 6u) {
        bool endpoint = (vertex & 1u) != 0u;
        position = anchor + (endpoint ? screen_direction * 0.095 : vec2(0.0));
    } else {
        const vec2 label_points[16] = vec2[16](
            vec2(-0.006,-0.006),vec2(0.006,0.006), vec2(-0.006,0.006),vec2(0.006,-0.006),
            vec2(-0.006,0.006),vec2(0,0), vec2(0,0),vec2(0.006,0.006), vec2(0,0),vec2(0,-0.01),
            vec2(-0.006,0.006),vec2(0.006,0.006), vec2(0.006,0.006),vec2(-0.006,-0.006),
            vec2(-0.006,-0.006),vec2(0.006,-0.006));
        uint label_vertex = vertex - 6u;
        vec2 label_center = anchor + screen_direction * 0.115;
        position = label_center + label_points[label_vertex];
    }
    gl_Position = vec4(position, 0.0, 1.0);
    color = axis == 0u ? vec3(1.0,0.28,0.22) : axis == 1u ? vec3(0.30,1.0,0.35) : vec3(0.25,0.68,1.0);
}