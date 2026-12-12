"""Skeleton/PCA/quadratic morphology targets regenerated after augmentation."""

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage as ndi
from skimage.morphology import skeletonize


def morphology_targets(mask: NDArray) -> dict[str, NDArray]:
    """Return geometry [7,H,W], validity [4,H,W], boundary and skeleton.

    Orientation is (ex²-ey²,2exey) in (x,y). Width=2*EDT/32;
    curvature=min(abs(2a)/(1+b²)^1.5/0.5,1). Endpoints and dilated
    crossing-number junctions do not supervise orientation or curvature.
    """
    y = np.asarray(mask, dtype=bool)
    if y.ndim != 2:
        raise ValueError("Expected a two-dimensional binary mask")
    height, width = y.shape
    skel = skeletonize(y)
    geometry = np.zeros((7, height, width), np.float32)
    valid = np.zeros((4, height, width), np.float32)
    geometry[0] = y
    boundary = ndi.binary_dilation(y) ^ ndi.binary_erosion(y, border_value=0)
    if not skel.any():
        return {
            "geometry": geometry,
            "valid": valid,
            "skeleton": skel.astype(np.float32)[None],
            "boundary": boundary.astype(np.float32)[None],
        }
    padded = np.pad(skel, 1)
    offsets = ((-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1))
    neighbors = [padded[1 + dy : 1 + dy + height, 1 + dx : 1 + dx + width] for dy, dx in offsets]
    crossing = sum(np.abs(a.astype(int) - b.astype(int)) for a, b in zip(neighbors, neighbors[1:] + neighbors[:1])) / 2
    junction = ndi.binary_dilation(skel & (crossing >= 3), iterations=2)
    endpoints = sum(n.astype(int) for n in neighbors) <= 1
    distance = ndi.distance_transform_edt(np.pad(y, 1))[1:-1, 1:-1]
    geometry[4] = np.minimum(2 * distance / 32, 1)
    geometry[5] = junction * y
    for yy, xx in np.argwhere(skel):
        y0, y1, x0, x1 = max(0, yy - 3), min(height, yy + 4), max(0, xx - 3), min(width, xx + 4)
        points = np.argwhere(skel[y0:y1, x0:x1]).astype(float) + [y0, x0]
        if len(points) < 3 or endpoints[yy, xx] or junction[yy, xx]:
            continue
        xy = points[:, ::-1]
        centered = xy - xy.mean(0)
        eigenvalues, eigenvectors = np.linalg.eigh(centered.T @ centered / (len(points) - 1))
        if eigenvalues[-1] <= 1e-8:
            continue
        ex, ey = eigenvectors[:, -1]
        geometry[1:3, yy, xx] = [ex * ex - ey * ey, 2 * ex * ey]
        geometry[6, yy, xx] = (eigenvalues[-1] - eigenvalues[0]) / (eigenvalues.sum() + 1e-8)
        valid[0, yy, xx] = valid[3, yy, xx] = 1
        tangent = centered @ np.array([ex, ey])
        normal = centered @ np.array([-ey, ex])
        design = np.stack((tangent**2, tangent, np.ones_like(tangent)), 1)
        if np.linalg.matrix_rank(design) == 3:
            a, b, _ = np.linalg.lstsq(design, normal, rcond=None)[0]
            geometry[3, yy, xx] = min(abs(2 * a) / ((1 + b * b) ** 1.5) / 0.5, 1)
            valid[1, yy, xx] = 1
    valid[2] = skel
    nearest = ndi.distance_transform_edt(~skel, return_distances=False, return_indices=True)
    for channel in (1, 2, 3, 4, 6):
        geometry[channel] = geometry[channel, nearest[0], nearest[1]] * y
    for channel in range(4):
        valid[channel] = valid[channel, nearest[0], nearest[1]] * y
    for channel in (0, 1, 3):
        valid[channel, junction] = 0
    return {
        "geometry": geometry,
        "valid": valid,
        "skeleton": skel.astype(np.float32)[None],
        "boundary": boundary.astype(np.float32)[None],
    }
