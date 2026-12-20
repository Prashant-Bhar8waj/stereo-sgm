"""Calibrate a stereo pair from checkerboard images, rectify, and check the result."""
import json
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from stereo_pick import calib, sgm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import notes_style  # noqa: E402  (the look of my study notes)

notes_style.use()


ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "data/calib"


def main():
    cal = calib.calibrate(FOLDER)
    mean_row, max_row = calib.row_error(cal, FOLDER)
    report = {
        "pairs_used": len(cal.pairs_used),
        "rms_left_px": round(cal.rms_left, 3),
        "rms_right_px": round(cal.rms_right, 3),
        "rms_stereo_px": round(cal.rms_stereo, 3),
        "focal_left_px": [round(float(cal.K1[0, 0]), 1), round(float(cal.K1[1, 1]), 1)],
        "baseline_in_board_squares": round(float(np.linalg.norm(cal.T)), 3),
        "rotation_between_cameras_deg": round(float(np.degrees(np.linalg.norm(cv2.Rodrigues(cal.R)[0]))), 2),
        "row_error_after_rectification_px": {"mean": round(mean_row, 3), "max": round(max_row, 3)},
    }
    print(json.dumps(report, indent=1))
    (ROOT / "docs/calibration.json").write_text(json.dumps(report, indent=1))

    # Figure: one pair before and after rectification, with horizontal lines to check rows by eye,
    # and our SGM run on the rectified pair.
    tag = cal.pairs_used[0]
    left = cv2.imread(str(FOLDER / f"left{tag}.jpg"))
    right = cv2.imread(str(FOLDER / f"right{tag}.jpg"))
    map_l, map_r, _ = calib.rectify_maps(cal)
    rect_l = cv2.remap(left, *map_l, cv2.INTER_LINEAR)
    rect_r = cv2.remap(right, *map_r, cv2.INTER_LINEAR)
    disp = sgm.sgm(rect_l, rect_r, sgm.SGMParams(max_disp=96))

    fig, axes = plt.subplots(1, 3, figsize=(16, 3.6), gridspec_kw=dict(width_ratios=[2, 2, 1.15]))
    for ax, pair, name in [(axes[0], (left, right), "as captured"), (axes[1], (rect_l, rect_r), "rectified")]:
        ax.imshow(cv2.cvtColor(np.hstack(pair), cv2.COLOR_BGR2RGB))
        for y in range(30, left.shape[0], 45):
            ax.axhline(y, color="yellow", lw=0.6)
        ax.set_title(f"{name}: left | right", fontsize=11)
        ax.axis("off")
    im = axes[2].imshow(disp, cmap="turbo")
    axes[2].set_title("our SGM on the rectified pair", fontsize=11)
    axes[2].axis("off")
    fig.colorbar(im, ax=axes[2], fraction=0.035, pad=0.02)
    fig.tight_layout()
    fig.savefig(ROOT / "docs/figures/calibration.png", dpi=110)


if __name__ == "__main__":
    main()
