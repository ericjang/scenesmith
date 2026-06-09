from __future__ import annotations

import numpy as np


class _Vector(np.ndarray):
    def __new__(cls, values, dtype):
        return np.asarray(values, dtype=dtype).view(cls)


class utility:
    @staticmethod
    def Vector3dVector(values):
        return _Vector(values, np.float64)

    @staticmethod
    def Vector3iVector(values):
        return _Vector(values, np.int32)


class _Voxel:
    def __init__(self, grid_index):
        self.grid_index = np.asarray(grid_index, dtype=np.int32)


class _VoxelGrid:
    def __init__(self, indices):
        self._voxels = [_Voxel(index) for index in indices]

    def get_voxels(self):
        return self._voxels

    @staticmethod
    def create_from_triangle_mesh_within_bounds(mesh, voxel_size, min_bound, max_bound):
        vertices = np.asarray(mesh.vertices, dtype=np.float64)
        if vertices.size == 0:
            return _VoxelGrid(np.empty((0, 3), dtype=np.int32))

        min_bound = np.asarray(min_bound, dtype=np.float64)
        max_bound = np.asarray(max_bound, dtype=np.float64)
        clipped = np.clip(vertices, min_bound, np.nextafter(max_bound, min_bound))
        indices = np.floor((clipped - min_bound) / voxel_size).astype(np.int32)
        max_index = np.maximum(np.floor((max_bound - min_bound) / voxel_size).astype(np.int32) - 1, 0)
        indices = np.minimum(np.maximum(indices, 0), max_index)
        if len(indices):
            indices = np.unique(indices, axis=0)
        return _VoxelGrid(indices)


class _TriangleMesh:
    def __init__(self, vertices=None, triangles=None):
        self.vertices = utility.Vector3dVector([] if vertices is None else vertices)
        self.triangles = utility.Vector3iVector([] if triangles is None else triangles)

    def remove_duplicated_vertices(self):
        return self

    def remove_degenerate_triangles(self):
        return self

    def remove_duplicated_triangles(self):
        if len(self.triangles):
            self.triangles = utility.Vector3iVector(np.unique(np.asarray(self.triangles), axis=0))
        return self

    def remove_non_manifold_edges(self):
        return self

    def simplify_quadric_decimation(self, target_number_of_triangles):
        triangles = np.asarray(self.triangles)
        if len(triangles) <= target_number_of_triangles:
            return self
        simplified = _TriangleMesh(self.vertices, triangles[:target_number_of_triangles])
        return simplified


class _PointCloud:
    def __init__(self):
        self.points = utility.Vector3dVector([])

    def transform(self, transformation):
        points = np.asarray(self.points, dtype=np.float64)
        if points.size == 0:
            return self
        hom = np.concatenate([points, np.ones((len(points), 1))], axis=1)
        self.points = utility.Vector3dVector((hom @ np.asarray(transformation).T)[:, :3])
        return self

    def segment_plane(self, distance_threshold, ransac_n, num_iterations):
        points = np.asarray(self.points, dtype=np.float64)
        if len(points) < 3:
            return (0.0, 0.0, 1.0, 0.0), list(range(len(points)))
        centroid = points.mean(axis=0)
        _, _, vh = np.linalg.svd(points - centroid, full_matrices=False)
        normal = vh[-1]
        normal_norm = np.linalg.norm(normal)
        if normal_norm > 0:
            normal = normal / normal_norm
        d = -float(normal @ centroid)
        distances = np.abs(points @ normal + d)
        inliers = np.nonzero(distances <= distance_threshold)[0].tolist()
        return (float(normal[0]), float(normal[1]), float(normal[2]), d), inliers


class geometry:
    PointCloud = _PointCloud
    TriangleMesh = _TriangleMesh
    VoxelGrid = _VoxelGrid


class _ICPResult:
    def __init__(self, transformation):
        self.transformation = transformation


class _TransformationEstimationPointToPoint:
    pass


def _registration_icp(source, target, threshold, trans_init, estimation):
    transformation = np.asarray(trans_init, dtype=np.float64).copy()
    src = np.asarray(source.points, dtype=np.float64)
    tgt = np.asarray(target.points, dtype=np.float64)
    if len(src) and len(tgt):
        transformation[:3, 3] += tgt.mean(axis=0) - src.mean(axis=0)
    return _ICPResult(transformation)


class pipelines:
    class registration:
        TransformationEstimationPointToPoint = _TransformationEstimationPointToPoint
        registration_icp = staticmethod(_registration_icp)

