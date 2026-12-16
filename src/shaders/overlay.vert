#version 450
void main() {
    const vec2 p[6] = vec2[6](vec2(-0.98,-0.92), vec2(0.40,-0.92), vec2(0.40,-0.48),
                               vec2(-0.98,-0.92), vec2(0.40,-0.48), vec2(-0.98,-0.48));
    gl_Position = vec4(p[gl_VertexIndex], 0.0, 1.0);
}
