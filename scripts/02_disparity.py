"""Run our SGM and OpenCV's SGBM on Middlebury scenes, print the error table, save figures."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from stereo_pick import sgm, viz
from stereo_pick.io import load_scene

sys.path.insert(0, str(Path(__file__).resolve().parent))
import notes_style  # noqa: E402  (the look of my study notes)

notes_style.use()


ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", nargs="+", default=["Adirondack", "Playtable", "Recycle", "Storage"])
    ap.add_argument("--scale", type=float, default=0.25)
    args = ap.parse_args()

    rows = []
    for name in args.scenes:
        left, right, gt, calib = load_scene(ROOT / "data/middlebury" / name, args.scale)
        params = sgm.SGMParams(max_disp=calib.ndisp)

        t = time.perf_counter()
        ours, steps = sgm.sgm(left, right, params, return_steps=True)
        t_ours = time.perf_counter() - t
        t = time.perf_counter()
        ref = sgm.opencv_sgbm(left, right, calib.ndisp)
        t_ref = time.perf_counter() - t

        for method, disp, secs in [("cost only (no aggregation)", steps["cost_only"], None),
                                   ("ours (NumPy SGM)", ours, t_ours),
                                   ("OpenCV SGBM", ref, t_ref)]:
            rows.append({"scene": name, "method": method, "seconds": secs, **sgm.evaluate(disp, gt)})

        np.save(ROOT / "data/middlebury" / name / "disp_ours.npy", ours)
        viz.disparity_figure(left, gt, steps["cost_only"], ours, ref, calib.ndisp,
                             ROOT / f"docs/figures/disparity_{name.lower()}.png", title=name)

    (ROOT / "docs/results.json").write_text(json.dumps(rows, indent=1))
    print(f"{'scene':<11}{'method':<28}{'density':>8}{'bad1':>7}{'bad2':>7}{'MAE':>7}{'time':>8}")
    for r in rows:
        secs = "" if r["seconds"] is None else f"{r['seconds']:.2f}s"
        print(f"{r['scene']:<11}{r['method']:<28}{r['density']:>8.1%}{r['bad1']:>7.1%}{r['bad2']:>7.1%}"
              f"{r['mae']:>7.2f}{secs:>8}")


if __name__ == "__main__":
    main()
