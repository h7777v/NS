#version 450
layout(set = 0, binding = 0) readonly buffer Text { uint ch[]; };
layout(location = 0) out vec4 output_color;

uint glyph_row(uint c, int row) {
    if (c >= 97u && c <= 122u) c -= 32u;
    if (row < 0 || row > 6) return 0u;
    switch (c) {
    case 48: { const uint r[7]=uint[7](14,17,19,21,25,17,14); return r[row]; }
    case 49: { const uint r[7]=uint[7](4,12,4,4,4,4,14); return r[row]; }
    case 50: { const uint r[7]=uint[7](14,17,1,2,4,8,31); return r[row]; }
    case 51: { const uint r[7]=uint[7](30,1,1,14,1,1,30); return r[row]; }
    case 52: { const uint r[7]=uint[7](2,6,10,18,31,2,2); return r[row]; }
    case 53: { const uint r[7]=uint[7](31,16,16,30,1,1,30); return r[row]; }
    case 54: { const uint r[7]=uint[7](14,16,16,30,17,17,14); return r[row]; }
    case 55: { const uint r[7]=uint[7](31,1,2,4,8,8,8); return r[row]; }
    case 56: { const uint r[7]=uint[7](14,17,17,14,17,17,14); return r[row]; }
    case 57: { const uint r[7]=uint[7](14,17,17,15,1,1,14); return r[row]; }
    case 65: { const uint r[7]=uint[7](14,17,17,31,17,17,17); return r[row]; }
    case 66: { const uint r[7]=uint[7](30,17,17,30,17,17,30); return r[row]; }
    case 67: { const uint r[7]=uint[7](14,17,16,16,16,17,14); return r[row]; }
    case 68: { const uint r[7]=uint[7](30,17,17,17,17,17,30); return r[row]; }
    case 69: { const uint r[7]=uint[7](31,16,16,30,16,16,31); return r[row]; }
    case 70: { const uint r[7]=uint[7](31,16,16,30,16,16,16); return r[row]; }
    case 71: { const uint r[7]=uint[7](14,17,16,23,17,17,15); return r[row]; }
    case 72: { const uint r[7]=uint[7](17,17,17,31,17,17,17); return r[row]; }
    case 74: { const uint r[7]=uint[7](2,1,1,1,1,17,14); return r[row]; }
    case 73: { const uint r[7]=uint[7](14,4,4,4,4,4,14); return r[row]; }
    case 76: { const uint r[7]=uint[7](16,16,16,16,16,16,31); return r[row]; }
    case 75: { const uint r[7]=uint[7](17,18,20,24,20,18,17); return r[row]; }
    case 77: { const uint r[7]=uint[7](17,27,21,21,17,17,17); return r[row]; }
    case 78: { const uint r[7]=uint[7](17,25,25,21,19,19,17); return r[row]; }
    case 79: { const uint r[7]=uint[7](14,17,17,17,17,17,14); return r[row]; }
    case 80: { const uint r[7]=uint[7](30,17,17,30,16,16,16); return r[row]; }
    case 81: { const uint r[7]=uint[7](14,17,17,17,21,18,13); return r[row]; }
    case 82: { const uint r[7]=uint[7](30,17,17,30,20,18,17); return r[row]; }
    case 83: { const uint r[7]=uint[7](15,16,16,14,1,1,30); return r[row]; }
    case 84: { const uint r[7]=uint[7](31,4,4,4,4,4,4); return r[row]; }
    case 85: { const uint r[7]=uint[7](17,17,17,17,17,17,14); return r[row]; }
    case 86: { const uint r[7]=uint[7](17,17,17,17,17,10,4); return r[row]; }
    case 87: { const uint r[7]=uint[7](17,17,17,21,21,21,10); return r[row]; }
    case 88: { const uint r[7]=uint[7](17,17,10,4,10,17,17); return r[row]; }
    case 89: { const uint r[7]=uint[7](17,17,10,4,4,4,4); return r[row]; }
    case 90: { const uint r[7]=uint[7](31,1,2,4,8,16,31); return r[row]; }
    case 58: { const uint r[7]=uint[7](0,4,4,0,4,4,0); return r[row]; }
    case 45: { const uint r[7]=uint[7](0,0,0,31,0,0,0); return r[row]; }
    case 47: { const uint r[7]=uint[7](1,2,2,4,8,8,16); return r[row]; }
    case 46: { const uint r[7]=uint[7](0,0,0,0,0,12,12); return r[row]; }
    case 124: { const uint r[7]=uint[7](4,4,4,4,4,4,4); return r[row]; }
    default: return 0u;
    }
}

void main() {
    vec2 p = gl_FragCoord.xy;
    if (p.x < 10.0 || p.x > 760.0 || p.y < 35.0 || p.y > 155.0) discard;
    vec2 local = p - vec2(14.0, 40.0);
    uint column = uint(local.x / 12.0);
    uint line = uint(local.y / 28.0);
    int row = int(mod(local.y, 28.0) - 4.0) / 2;
    uint pixel_x = uint(local.x) % 12u / 2u;
    if (pixel_x >= 5u || row < 0 || row > 6 || line >= 4u) { output_color=vec4(0.025,0.035,0.05,0.88); return; }
    uint index = column + line * 64u;
    uint c = ch[index];
    bool set_pixel = (glyph_row(c,row) & (1u << (4u-pixel_x))) != 0u;
    float local_x = mod(local.x, 2.0);
    float local_y = mod(local.y, 28.0) - 4.0 - float(row * 2);
    float edge = min(min(local_x, 2.0 - local_x), min(local_y, 2.0 - local_y));
    float coverage = smoothstep(0.0, 0.75, edge);
    output_color = set_pixel ? vec4(0.92,0.95,0.98,coverage) : vec4(0.025,0.035,0.05,0.88);
}
