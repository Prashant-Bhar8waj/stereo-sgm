"""From disparity to metric 3D points, planes and a pick pose."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .io import Calib


def disparity_to_points(disp: np.ndarray, calib: Calib) -> np.ndarray:
    """Back-project every pixel. Returns (H, W, 3) in millimetres, camera frame:
    x to the right, y down, z forward. NaN where the disparity is unknown.

    Z = f * B / (d + doffs). The term doffs is there because the two principal
    points of the Middlebury cameras differ in x.
    """
    h, w = disp.shape
    xx, yy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    z = calib.f * calib.baseline / (disp + calib.doffs)
    x = (xx - calib.cx) * z / calib.f
    y = (yy - calib.cy) * z / calib.f
    return np.dstack([x, y, z]).astype(np.float32)


def depth_error_mm(z_mm: float, calib: Calib, disp_err_px: float = 0.25) -> float:
    """How far off the depth is if the disparity is wrong by disp_err_px.
    dZ = Z^2 / (f * B) * dd: the error grows with the square of the distance."""
    return z_mm ** 2 / (calib.f * calib.baseline) * disp_err_px


def fit_plane(points: np.ndarray):
    """Least-squares plane through points (N, 3): returns unit normal n and offset d with n.p + d = 0."""
    centroid = points.mean(axis=0)
    _, _, vt = np.linalg.svd(points - centroid, full_matrices=False)
    normal = vt[2]                              # direction of least variance
    return normal, -normal @ centroid


def ransac_plane(points: np.ndarray, tol_mm, iters: int = 400, rng=None):
    """Plane with the most points within tol_mm. Returns (normal, d, inlier mask).
    tol_mm may be one number or one value per point."""
    rng = rng or np.random.default_rng(0)
    best_count, best = 0, None
    n = len(points)
    for _ in range(iters):
        a, b, c = points[rng.choice(n, 3, replace=False)]
        normal = np.cross(b - a, c - a)
        length = np.linalg.norm(normal)
        if length < 1e-6:                        # the three points lie on a line
            continue
        normal /= length
        dist = np.abs(points @ normal - normal @ a)
        count = int((dist < tol_mm).sum())
        if count > best_count:
            best_count, best = count, (normal, -normal @ a)
    normal, d = best
    inliers = np.abs(points @ normal + d) < tol_mm
    normal, d = fit_plane(points[inliers])       # refit on all inliers
    inliers = np.abs(points @ normal + d) < tol_mm
    return normal, d, inliers


@dataclass
class Patch:
    """A flat, connected piece of surface."""

    mask: np.ndarray        # (H, W) bool
    normal: np.ndarray      # unit normal, pointing towards the camera
    centroid: np.ndarray    # mm
    rms_mm: float           # spread of the points around the plane
    size_mm: tuple          # extent along the two in-plane axes
    pose: np.ndarray        # 4x4, patch frame -> camera frame


def patch_pose(points: np.ndarray, normal: np.ndarray):
    """Frame on the patch: origin at the centroid, z along the normal (out of the surface),
    x along the longer side. A gripper would approach along -z."""
    centroid = points.mean(axis=0)
    centred = points - centroid
    flat = centred - np.outer(centred @ normal, normal)       # project into the plane
    _, _, vt = np.linalg.svd(flat, full_matrices=False)
    x_axis = vt[0]
    y_axis = np.cross(normal, x_axis)
    pose = np.eye(4)
    pose[:3, 0], pose[:3, 1], pose[:3, 2], pose[:3, 3] = x_axis, y_axis, normal, centroid
    along_x, along_y = flat @ x_axis, flat @ y_axis
    size = (float(np.percentile(along_x, 98) - np.percentile(along_x, 2)),
            float(np.percentile(along_y, 98) - np.percentile(along_y, 2)))
    return pose, size


def point_tolerance(z_mm: np.ndarray, calib: Calib, min_mm: float = 3.0, disp_px: float = 0.5):
    """How far a point may sit from a plane and still count as on it.
    Stereo noise grows with the square of the distance, so one fixed number would be
    too strict for the far wall or too loose for the box in front."""
    return np.maximum(min_mm, depth_error_mm(z_mm, calib, disp_px))


def find_patches(points: np.ndarray, calib: Calib, max_planes: int = 10,
                 min_pixels: int = 2500, rng=None) -> list[Patch]:
    """Pull out planes one after another with RANSAC, then split each plane into
    connected pieces in the image. Two box faces that happen to lie in one plane
    are still two patches."""
    rng = rng or np.random.default_rng(0)
    h, w, _ = points.shape
    tol_all = point_tolerance(points[..., 2], calib).reshape(-1)
    remaining = np.isfinite(points[..., 2])
    patches = []
    for _ in range(max_planes):
        idx = np.flatnonzero(remaining.ravel())
        if len(idx) < min_pixels:
            break
        pts = points.reshape(-1, 3)[idx]
        tol = tol_all[idx]
        pick = rng.choice(len(pts), min(len(pts), 20000), replace=False)
        normal, d, _ = ransac_plane(pts[pick], tol[pick], rng=rng)
        on_plane = np.zeros(h * w, bool)
        on_plane[idx] = np.abs(pts @ normal + d) < tol
        on_plane = on_plane.reshape(h, w)
        # Close small holes, then label the connected pieces.
        closed = cv2.morphologyEx(on_plane.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        count, labels, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
        for label in range(1, count):
            if stats[label, cv2.CC_STAT_AREA] < min_pixels:
                continue
            mask = (labels == label) & on_plane
            p = points[mask]
            n, dd = fit_plane(p)
            if n @ p.mean(axis=0) > 0:            # make the normal look at the camera
                n = -n
            pose, size = patch_pose(p, n)
            rms = float(np.sqrt(np.mean((p @ n - n @ p.mean(axis=0)) ** 2)))
            patches.append(Patch(mask, n, p.mean(axis=0), rms, size, pose))
        remaining &= ~on_plane
    return patches


def tilt_deg(patch: Patch) -> float:
    """Angle between the patch normal and the viewing direction."""
    return float(np.degrees(np.arccos(np.clip(-patch.normal[2], -1, 1))))


def touches_border(patch: Patch, margin: int = 3) -> bool:
    m = patch.mask
    return bool(m[:margin].any() or m[-margin:].any() or m[:, :margin].any() or m[:, -margin:].any())


def choose_pick(patches: list[Patch], min_side_mm: float = 100.0, max_side_mm: float = 600.0,
                max_tilt_deg: float = 50.0):
    """A simple rule. Keep patches that are box-sized, roughly face the camera and lie
    fully inside the image (a face cut by the border has an unknown centre). Of those,
    take the one closest to the camera."""
    ok = [p for p in patches
          if min_side_mm <= min(p.size_mm) and max(p.size_mm) <= max_side_mm
          and tilt_deg(p) <= max_tilt_deg and not touches_border(p)]
    return min(ok, key=lambda p: p.centroid[2]) if ok else None


def project(points_cam: np.ndarray, calib: Calib) -> np.ndarray:
    """Pinhole projection of (N, 3) camera-frame points to pixels."""
    return np.stack([calib.f * points_cam[:, 0] / points_cam[:, 2] + calib.cx,
                     calib.f * points_cam[:, 1] / points_cam[:, 2] + calib.cy], axis=1)


def write_ply(path: Path, points: np.ndarray, colors_bgr: np.ndarray):
    """Save a coloured point cloud as binary PLY (opens in MeshLab or CloudCompare)."""
    ok = np.isfinite(points[..., 2])
    xyz = points[ok].astype("<f4")
    rgb = colors_bgr[ok][:, ::-1].astype(np.uint8)
    header = ("ply\nformat binary_little_endian 1.0\n"
              f"element vertex {len(xyz)}\nproperty float x\nproperty float y\nproperty float z\n"
              "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
    rec = np.empty(len(xyz), dtype=[("xyz", "<f4", 3), ("rgb", "u1", 3)])
    rec["xyz"], rec["rgb"] = xyz, rgb
    with open(path, "wb") as fh:
        fh.write(header.encode())
        fh.write(rec.tobytes())
