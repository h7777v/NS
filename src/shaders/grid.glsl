#extension GL_GOOGLE_include_directive : require

#include "types.glsl"

#define CELL_FLUID 0
#define CELL_SOLID 1
#define CELL_TAP 2
#define CELL_DRAIN 3

struct Grid {
    real dt;

    uint nx;
    uint ny;
    uint nz;

    real w;
    real d;
    real dv;

    uint time;
    uint itter;

    real tap_flow;
};