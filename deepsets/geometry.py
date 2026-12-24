"""Tumor distances and skeleton geometry for Deep Sets features and alignment plots."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy import ndimage

from features.tumor_size import load_tumor_mask_zyx
from graph_extraction.masks import _OFFSETS_3D

ENDPOINT_DEGREE = 1
CHAIN_DEGREE = 2


def load_mask_with_spacing(
    tumor_mask_path: Path,
    *,
    expected_shape_zyx: tuple[int, int, int],
    threshold: float,
) -> tuple[np.ndarray, tuple[float, float, float]]:
    """Load tumor mask and spacing in zyx order."""
    mask = load_tumor_mask_zyx(
        tumor_mask_path,
        expected_shape_zyx=expected_shape_zyx,
        threshold=threshold,
    )
    path_lower = str(tumor_mask_path).lower()
    if path_lower.endswith(".npy"):
        spacing_mm_zyx = (1.0, 1.0, 1.0)
    else:
        import SimpleITK as sitk

        image = sitk.ReadImage(str(tumor_mask_path))
        spacing_xyz = tuple(float(v) for v in image.GetSpacing())
        spacing_mm_zyx = (spacing_xyz[2], spacing_xyz[1], spacing_xyz[0])
    return mask, spacing_mm_zyx


def build_signed_distance_mm(
    tumor_mask_zyx: np.ndarray,
    spacing_mm_zyx: tuple[float, float, float],
) -> np.ndarray:
    """Return signed distance to tumor boundary in mm."""
    tumor = np.asarray(tumor_mask_zyx, dtype=bool)
    outside_mm = ndimage.distance_transform_edt(~tumor, sampling=spacing_mm_zyx)
    inside_mm = ndimage.distance_transform_edt(tumor, sampling=spacing_mm_zyx)
    return outside_mm - inside_mm


def sample_signed_distance_mm(
    xyz_vox: tuple[int, int, int],
    signed_dist_mm: np.ndarray,
) -> float:
    """Sample signed distance for an xyz voxel coordinate."""
    x, y, z = (int(v) for v in xyz_vox)
    z = int(np.clip(z, 0, signed_dist_mm.shape[0] - 1))
    y = int(np.clip(y, 0, signed_dist_mm.shape[1] - 1))
    x = int(np.clip(x, 0, signed_dist_mm.shape[2] - 1))
    return float(signed_dist_mm[z, y, x])


def build_neighbor_map(
    skeleton_mask_zyx: np.ndarray,
) -> tuple[
    list[tuple[int, int, int]], dict[tuple[int, int, int], list[tuple[int, int, int]]]
]:
    """Return skeleton voxel coordinates and their 26-neighborhood adjacency."""
    coords_zyx = np.argwhere(skeleton_mask_zyx)
    if coords_zyx.size == 0:
        return [], {}
    coords_xyz = [(int(x), int(y), int(z)) for z, y, x in coords_zyx]
    coord_set = set(coords_xyz)
    neighbors: dict[tuple[int, int, int], list[tuple[int, int, int]]] = {}
    for x, y, z in coords_xyz:
        node_neighbors: list[tuple[int, int, int]] = []
        for dz, dy, dx in _OFFSETS_3D:
            neighbor = (x + int(dx), y + int(dy), z + int(dz))
            if neighbor in coord_set:
                node_neighbors.append(neighbor)
        neighbors[(x, y, z)] = node_neighbors
    return coords_xyz, neighbors


def point_mm(
    xyz_vox: tuple[int, int, int], spacing_mm_zyx: tuple[float, float, float]
) -> np.ndarray:
    """Convert xyz voxel coordinates into xyz millimeter coordinates."""
    x, y, z = (float(v) for v in xyz_vox)
    return np.asarray(
        [
            x * float(spacing_mm_zyx[2]),
            y * float(spacing_mm_zyx[1]),
            z * float(spacing_mm_zyx[0]),
        ],
        dtype=np.float32,
    )


def compute_curvature(
    *,
    xyz_vox: tuple[int, int, int],
    neighbor_xyz: list[tuple[int, int, int]],
    spacing_mm_zyx: tuple[float, float, float],
) -> float:
    """Return a simple pointwise curvature proxy from neighboring skeleton voxels."""
    center = point_mm(xyz_vox, spacing_mm_zyx)
    neighbor_vectors = [
        point_mm(neighbor, spacing_mm_zyx) - center for neighbor in neighbor_xyz
    ]
    valid_vectors = [vec for vec in neighbor_vectors if np.linalg.norm(vec) > 0.0]
    if len(valid_vectors) != CHAIN_DEGREE:
        return 0.0

    v1 = valid_vectors[0] / np.linalg.norm(valid_vectors[0])
    v2 = valid_vectors[1] / np.linalg.norm(valid_vectors[1])
    return float(np.arccos(np.clip(np.dot(v1, v2), -1.0, 1.0)))
