#include <stdint.h>

#include "gpu/gpu.h"

enum CellType : uint32_t{
    cell_fluid = 0,
    cell_solid = 1,
    cell_tap = 2, 
    cell_drain = 3, 
};

struct GridInfo {
    gpu::real dt;

    uint32_t nx;
    uint32_t ny;
    uint32_t nz;

    gpu::real w;
    gpu::real d;
    gpu::real dv;

    uint32_t time;
    uint32_t itter;

    gpu::real tap_flow;
};

struct AreaData {
    uint32_t nx;
    uint32_t ny;
    uint32_t nz;

    gpu::real w;

    uint32_t dir;
};