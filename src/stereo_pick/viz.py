"""Figures: disparity maps, error maps, point clouds."""
from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_ERR = plt.get_cmap("magma").copy()
_ERR.set_bad("lightgray")


def disparity_figure(left, gt, cost_only, ours, ref, max_disp, path: Path, title=""):
    """Left image, ground truth, three disparity maps, and the error of ours against ground truth."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 7.4))
    kw = dict(cmap="turbo", vmin=0, vmax=max_disp)
    panels = [
        (cv2.cvtColor(left, cv2.COLOR_BGR2RGB), "left image", {}),
        (gt, "ground truth disparity", kw),
        (cost_only, "census cost only, no aggregation", kw),
        (ours, "ours: NumPy SGM (white = rejected)", kw),
        (ref, "OpenCV SGBM (white = rejected)", kw),
        (np.abs(ours - gt), "ours: absolute error in pixels (grey = no value)", dict(cmap=_ERR, vmin=0, vmax=3)),
    ]
    for ax, (img, name, opts) in zip(axes.ravel(), panels):
        im = ax.imshow(img, **opts)
        ax.set_title(name, fontsize=11)
        ax.axis("off")
        if opts:
            fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    if title:
        fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def _axes_pixels(pose, calib, length_mm):
    """Pixel positions of the frame origin and the tips of its x, y, z axes."""
    from .cloud import project
    tips = np.vstack([np.zeros(3), np.eye(3) * length_mm])
    cam = tips @ pose[:3, :3].T + pose[:3, 3]
    return project(cam, calib)


def pick_figure(left, patches, pick, calib, path: Path):
    """Left image with every flat patch tinted, and the pick frame drawn on the chosen one."""
    rgb = cv2.cvtColor(left, cv2.COLOR_BGR2RGB).astype(np.float32)
    colors = plt.get_cmap("tab10")(np.arange(len(patches)) % 10)[:, :3] * 255
    for patch, color in zip(patches, colors):
        rgb[patch.mask] = 0.55 * rgb[patch.mask] + 0.45 * color
    fig, ax = plt.subplots(figsize=(10, 6.8))
    ax.imshow(rgb.astype(np.uint8))
    for patch in patches:
        u, v = _axes_pixels(patch.pose, calib, 1)[0]
        ax.text(u, v, f"{patch.centroid[2] / 1000:.2f} m", color="white", fontsize=8, ha="center",
                bbox=dict(facecolor="black", alpha=0.5, pad=1.5, lw=0))
    if pick is not None:
        o, x, y, z = _axes_pixels(pick.pose, calib, 0.6 * min(pick.size_mm))
        for tip, color, name in [(x, "red", "x"), (y, "lime", "y"), (z, "deepskyblue", "z")]:
            ax.annotate("", xy=tip, xytext=o, arrowprops=dict(arrowstyle="-|>", color=color, lw=2.5))
            ax.text(*tip, name, color=color, fontsize=11, weight="bold")
        ax.set_title(f"pick: {pick.size_mm[0]:.0f} x {pick.size_mm[1]:.0f} mm face at "
                     f"{pick.centroid[2] / 1000:.2f} m, plane fit RMS {pick.rms_mm:.1f} mm", fontsize=11)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def _rotation(yaw_deg: float, pitch_deg: float) -> np.ndarray:
    y, p = np.radians(yaw_deg), np.radians(pitch_deg)
    ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    rx = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]])
    return rx @ ry


def render_view(xyz, rgb, calib, rot, pivot, size, splat: int = 3):
    """Draw the points as seen by the camera after turning the scene about a pivot.
    Points are painted from far to near, so near points cover far ones."""
    from .cloud import project
    w, h = size
    moved = (xyz - pivot) @ rot.T + pivot
    front = moved[:, 2] > 50
    moved, colors = moved[front], rgb[front]
    order = np.argsort(-moved[:, 2])
    uv = np.rint(project(moved[order], calib)).astype(int)
    colors = colors[order]
    image = np.full((h, w, 3), 18, np.uint8)
    for du in range(splat):
        for dv in range(splat):
            u, v = uv[:, 0] + du, uv[:, 1] + dv
            ok = (u >= 0) & (u < w) & (v >= 0) & (v < h)
            image[v[ok], u[ok]] = colors[ok]
    return image


def cloud_gif(points, left, pick, calib, path: Path, frames: int = 30, swing_deg: float = 14,
              z_max_mm: float = 4500):
    """The point cloud seen from a camera that swings left and right, with the pick frame."""
    import imageio.v2 as imageio
    from .cloud import project

    ok = np.isfinite(points[..., 2]) & (points[..., 2] < z_max_mm)
    xyz = points[ok].astype(np.float64)
    rgb = cv2.cvtColor(left, cv2.COLOR_BGR2RGB)[ok]
    h, w = left.shape[:2]
    # Turn about a point at the depth of the pick, so the foreground stays in view.
    pivot_z = pick.centroid[2] if pick is not None else np.percentile(xyz[:, 2], 30)
    pivot = np.array([0.0, 0.0, float(pivot_z)])
    images = []
    for i in range(frames):
        phase = 2 * np.pi * i / frames
        rot = _rotation(swing_deg * np.sin(phase), 4 * np.cos(phase))
        image = render_view(xyz, rgb, calib, rot, pivot, (w, h))
        if pick is not None:
            tips = np.vstack([np.zeros(3), np.eye(3) * 0.9 * min(pick.size_mm)]) @ pick.pose[:3, :3].T + pick.pose[:3, 3]
            px = np.rint(project((tips - pivot) @ rot.T + pivot, calib)).astype(int)
            for tip, color in zip(px[1:], [(255, 60, 60), (60, 255, 60), (60, 170, 255)]):
                cv2.line(image, tuple(int(v) for v in px[0]), tuple(int(v) for v in tip), color, 3, cv2.LINE_AA)
        images.append(image)
    imageio.mimsave(path, images, duration=0.08, loop=0)
