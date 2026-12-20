"""Disparity -> point cloud -> flat patches -> pick pose. Saves an overlay, a GIF and a PLY."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from stereo_pick import cloud, sgm, viz
from stereo_pick.io import load_scene

sys.path.insert(0, str(Path(__file__).resolve().parent))
import notes_style  # noqa: E402  (the look of my study notes)

notes_style.use()


ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default="Storage")
    ap.add_argument("--scale", type=float, default=0.25)
    args = ap.parse_args()

    left, right, gt, calib = load_scene(ROOT / "data/middlebury" / args.scene, args.scale)
    disp = sgm.sgm(left, right, sgm.SGMParams(max_disp=calib.ndisp))
    points = cloud.disparity_to_points(disp, calib)
    patches = cloud.find_patches(points, calib)
    pick = cloud.choose_pick(patches)

    # Check every patch against a plane fitted to the ground-truth points under the same mask.
    # The ground-truth fit uses RANSAC too: a mask always catches a few background pixels at
    # its rim, and a plain least-squares fit through those tilts the reference plane.
    gt_points_all = cloud.disparity_to_points(gt, calib)
    checks = []
    print(f"{len(patches)} flat patches")
    print("   depth        size        tilt   fit RMS   centre err   normal err")
    for p in patches:
        g = gt_points_all[p.mask]
        g = g[np.isfinite(g[:, 2])]
        n_gt, _, inl = cloud.ransac_plane(g, cloud.point_tolerance(g[:, 2], calib))
        if n_gt @ g[inl].mean(axis=0) > 0:
            n_gt = -n_gt
        centre_err = float(np.linalg.norm(p.centroid - g[inl].mean(axis=0)))
        normal_err = float(np.degrees(np.arccos(np.clip(p.normal @ n_gt, -1, 1))))
        checks.append((centre_err, normal_err))
        mark = "  <- pick" if p is pick else ""
        print(f"  {p.centroid[2] / 1000:5.2f} m  {p.size_mm[0]:5.0f} x {p.size_mm[1]:4.0f} mm  "
              f"{cloud.tilt_deg(p):3.0f} deg  {p.rms_mm:5.1f} mm  {centre_err:7.1f} mm  {normal_err:7.1f} deg{mark}")

    name = args.scene.lower()
    viz.pick_figure(left, patches, pick, calib, ROOT / f"docs/figures/pick_{name}.png")
    viz.cloud_gif(points, left, pick, calib, ROOT / f"docs/figures/cloud_{name}.gif")
    cloud.write_ply(ROOT / f"data/middlebury/{args.scene}/cloud.ply", points, left)

    if pick is not None:
        centre_err, normal_err = checks[[p is pick for p in patches].index(True)]
        report = {
            "pose_patch_to_camera_mm": np.round(pick.pose, 3).tolist(),
            "size_mm": [round(v, 1) for v in pick.size_mm],
            "plane_rms_mm": round(pick.rms_mm, 2),
            "centre_error_vs_ground_truth_mm": round(centre_err, 2),
            "normal_error_vs_ground_truth_deg": round(normal_err, 2),
            "depth_change_per_quarter_pixel_mm": round(float(cloud.depth_error_mm(pick.centroid[2], calib)), 2),
        }
        (ROOT / f"docs/pick_{name}.json").write_text(json.dumps(report, indent=1))
        print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
