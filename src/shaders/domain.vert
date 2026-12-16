#version 450
layout(push_constant) uniform Push { mat4 mvp; uvec4 dims_mode; vec4 params; } pc;
layout(location = 0) out vec3 color;
void main() {
    const ivec3 edges[24] = ivec3[24](
        ivec3(0,0,0),ivec3(1,0,0), ivec3(0,1,0),ivec3(1,1,0),
        ivec3(0,0,1),ivec3(1,0,1), ivec3(0,1,1),ivec3(1,1,1),
        ivec3(0,0,0),ivec3(0,1,0), ivec3(1,0,0),ivec3(1,1,0),
        ivec3(0,0,1),ivec3(0,1,1), ivec3(1,0,1),ivec3(1,1,1),
        ivec3(0,0,0),ivec3(0,0,1), ivec3(1,0,0),ivec3(1,0,1),
        ivec3(0,1,0),ivec3(0,1,1), ivec3(1,1,0),ivec3(1,1,1));
    vec3 position = vec3(edges[gl_VertexIndex]) - 0.5;
    gl_Position = pc.mvp * vec4(position, 1.0);
    color = vec3(0.42, 0.49, 0.57);
}
