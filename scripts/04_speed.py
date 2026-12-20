"""Time the path aggregation in NumPy and in C++, and the whole pipeline against OpenCV."""
import json
import sys
import time
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from stereo_pick import sgm, sgm_cpp
from stereo_pick.io import load_scene

sys.path.insert(0, str(Path(__file__).resolve().parent))
import notes_style  # noqa: E402  (the look of my study notes)

notes_style.use()


ROOT = Path(__file__).resolve().parents[1]
SCENES = ["Adirondack", "Playtable", "Recycle", "Storage"]


def best_of(fn, runs=3):
    times = []
    for _ in range(runs):
        t = time.perf_counter()
        out = fn()
        times.append(time.perf_counter() - t)
    return min(times), out


def main():
    if "--plot-only" in sys.argv:                    # redraw the figure from the saved timings
        plot(json.loads((ROOT / "docs/speed.json").read_text()))
        return
    rows = []
    for name in SCENES:
        left, right, gt, calib = load_scene(ROOT / "data/middlebury" / name)
        gl, gr = (cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for im in (left, right))
        cost = sgm.cost_volume(sgm.census_transform(gl), sgm.census_transform(gr), calib.ndisp)

        t_np, agg_np = best_of(lambda: sgm.aggregate(cost, 8.0, 96.0))
        t_cpp, agg_cpp = best_of(lambda: sgm_cpp.aggregate(cost, 8.0, 96.0))
        t_full_np, d_np = best_of(lambda: sgm.sgm(left, right, sgm.SGMParams(max_disp=calib.ndisp)))
        t_full_cpp, d_cpp = best_of(lambda: sgm.sgm(left, right, sgm.SGMParams(max_disp=calib.ndisp, backend="cpp")))
        t_cv, _ = best_of(lambda: sgm.opencv_sgbm(left, right, calib.ndisp))

        rows.append({
            "scene": name, "size": f"{left.shape[1]} x {left.shape[0]}", "disparities": calib.ndisp,
            "aggregation_numpy_s": round(t_np, 3), "aggregation_cpp_s": round(t_cpp, 3),
            "pipeline_numpy_s": round(t_full_np, 3), "pipeline_cpp_s": round(t_full_cpp, 3),
            "opencv_s": round(t_cv, 3),
            "max_abs_difference": float(np.abs(agg_np - agg_cpp).max()),
            "bad1_numpy": round(sgm.evaluate(d_np, gt)["bad1"], 4),
            "bad1_cpp": round(sgm.evaluate(d_cpp, gt)["bad1"], 4),
        })
        r = rows[-1]
        print(f"{name:<11} aggregation {r['aggregation_numpy_s']:.2f}s -> {r['aggregation_cpp_s']:.2f}s   "
              f"pipeline {r['pipeline_numpy_s']:.2f}s -> {r['pipeline_cpp_s']:.2f}s   OpenCV {r['opencv_s']:.2f}s   "
              f"max diff {r['max_abs_difference']:.4f}   bad1 {r['bad1_numpy']:.3f} / {r['bad1_cpp']:.3f}")
    (ROOT / "docs/speed.json").write_text(json.dumps(rows, indent=1))
    plot(rows)


def plot(rows):
    fig, ax = plt.subplots(figsize=(8, 3.6))
    x = np.arange(len(rows))
    for i, (key, label, color) in enumerate([("pipeline_numpy_s", "NumPy aggregation", "#9aa5b1"),
                                             ("pipeline_cpp_s", "C++ aggregation", "#2F80ED"),
                                             ("opencv_s", "OpenCV SGBM", "#12936B")]):
        vals = [r[key] for r in rows]
        bars = ax.bar(x + (i - 1) * 0.27, vals, 0.27, label=label, color=color)
        ax.bar_label(bars, fmt="%.2f", fontsize=8, padding=2)
    ax.set_xticks(x, [f"{r['scene']}\n{r['disparities']} disparities" for r in rows])
    ax.set_ylabel("seconds per image pair")
    ax.set_title("Whole pipeline, best of three runs", fontsize=11)
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(ROOT / "docs/figures/speed.png", dpi=120)


if __name__ == "__main__":
    main()
