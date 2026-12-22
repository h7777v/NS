import ctypes

import numpy as np
import trimesh

FRONT_TO_MINUS_X = {"-x": 0.0, "+x": 180.0, "+y": 90.0, "-y": -90.0}

def load_mesh(path: str, actual_length: float, bin_path: str, nx: int, ny: int, nz: int, res: float, front: str = "-y", x0: float = -1.0, ground: bool = True, up: str = "y"):
    mesh = trimesh.load(path, force="mesh")

    if not isinstance(mesh, trimesh.Trimesh):
        raise TypeError("Expected a Trimesh object")

    watertight = bool(mesh.is_watertight)

    mesh.apply_transform(trimesh.transformations.rotation_matrix(np.radians(FRONT_TO_MINUS_X[front]), [0.0, 0.0, 1.0]))

    if up == "y":
        mesh.apply_transform(trimesh.transformations.rotation_matrix(np.radians(-90.0), [1.0, 0.0, 0.0]))

    mesh.apply_transform(trimesh.transformations.rotation_matrix(np.pi, [1.0, 0.0, 0.0]))

    if actual_length > 0.0:
        mesh.apply_scale(actual_length / mesh.extents[0])
    else:
        mesh.apply_scale(0.001)

    x0 = 0.25 * nx if x0 < 0 else x0
    if up == "y":
        corner = np.array(
            [
                x0 * res,
                ny * res - mesh.extents[1] if ground else (ny * res - mesh.extents[1]) / 2,
                (nz * res - mesh.extents[2]) / 2
            ]
        )
    else:
        corner = np.array(
            [
                x0 * res,
                (ny * res - mesh.extents[1]) / 2,
                0.0 if ground else (nz * res - mesh.extents[2]) / 2
            ]
        )
    mesh.apply_translation(corner - mesh.bounds[0] + [0.0, -1.3e-7 if ground and up == "y" else 1.3e-7, 2.1e-7])

    top = mesh.bounds[1] / res
    if top[0] > nx - 3 or top[1] > ny or top[2] > nz:
        raise ValueError(f"model needs {top[0]:.0f} x {top[1]:.0f} x {top[2]:.0f} cells but the box is {nx} x {ny} x {nz}")

    triangles = np.ascontiguousarray(mesh.triangles, dtype=np.float64)

    library = ctypes.CDLL(bin_path)
    plane = library.plane
    plane.argtypes = [ctypes.c_double] * 15
    plane.restype = ctypes.c_double

    j0 = np.maximum(np.ceil(triangles[:, :, 1].min(axis=1) / res - 0.5), 0).astype(int)
    j1 = np.minimum(np.floor(triangles[:, :, 1].max(axis=1) / res - 0.5), ny - 1).astype(int)
    k0 = np.maximum(np.ceil(triangles[:, :, 2].min(axis=1) / res - 0.5), 0).astype(int)
    k1 = np.minimum(np.floor(triangles[:, :, 2].max(axis=1) / res - 0.5), nz - 1).astype(int)
    coords = triangles.reshape(-1, 9).tolist()

    column, crossing = [], []
    for i, v in enumerate(coords):
        for k in range(k0[i], k1[i] + 1):
            z = (k + 0.5) * res
            for j in range(j0[i], j1[i] + 1):
                t = plane(-1.0, (j + 0.5) * res, z, 1.0, 0.0, 0.0, *v)
                if t >= 0.0:
                    column.append(k * ny + j)
                    crossing.append(-1.0 + t)

    first = np.clip(np.ceil(np.array(crossing) / res - 0.5).astype(np.int64), 0, nx)
    flips = np.zeros((nz * ny, nx + 1), dtype=np.int32)
    np.add.at(flips, (np.array(column, dtype=np.int64), first), 1)
    voxels = np.ascontiguousarray((np.cumsum(flips, axis=1)[:, :nx] % 2).reshape(nz, ny, nx), dtype=np.uint8)

    if voxels[:, :, :2].any() or voxels[:, :, -2:].any():
        raise ValueError("solid cells touch the inlet or outlet columns: raise x0 or nx")

    return voxels, watertight