#version 450
layout(location = 0) out float value;
void main() {
    const vec2 p[4] = vec2[4](vec2(-0.94,0.82), vec2(-0.46,0.82), vec2(-0.94,0.88), vec2(-0.46,0.88));
    gl_Position = vec4(p[gl_VertexIndex], 0.0, 1.0);
    value = p[gl_VertexIndex].x < -0.7 ? 0.0 : 1.0;
}
