#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint8_t *voxels;
    size_t voxel_count;
    int watertight;
} NSVoxelResult;

int ns_python_init(void);
int ns_load_mesh(const char *module_name, const char *path, double actual_length, int nx, int ny, int nz, double res, const char *front, double x0, int ground, NSVoxelResult *result);
void ns_voxel_result_free(NSVoxelResult *result);
int ns_python_shutdown(void);

#ifdef __cplusplus
}
#endif