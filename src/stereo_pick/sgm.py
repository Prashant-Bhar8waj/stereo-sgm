"""Semi-global matching (Hirschmueller, 2005/2008) in plain NumPy.

Pipeline:
  1. census transform of both images
  2. matching cost = Hamming distance between census codes        -> C[y, x, d]
  3. aggregate the cost along 8 directions with penalties P1, P2  -> S[y, x, d]
  4. pick the cheapest disparity per pixel, refine to sub-pixel
  5. left-right consistency check and a small median filter

Everything is written for reading, not for speed. The only loops run over image
columns or rows; the work inside each step is vectorised over the other axes.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

# The 8 path directions (dy, dx): a path arrives at a pixel coming from (y - dy, x - dx).
PATHS_8 = [(0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (-1, -1), (1, -1), (-1, 1)]


@dataclass
class SGMParams:
    max_disp: int = 64      # disparities 0 .. max_disp-1 are searched
    census: tuple = (7, 9)  # census window (rows, cols); at most 64 bits including the centre
    p1: float = 8.0         # penalty for a disparity change of 1 pixel between neighbours
    p2: float = 96.0        # penalty for any larger change
    lr_tol: float = 1.0     # left-right check: allowed disagreement in pixels
    backend: str = "numpy"  # "numpy" or "cpp" (needs cpp/build.sh) for the path aggregation
    median: int = 3         # median filter size, 0 to switch off
    paths: tuple = tuple(PATHS_8)


def census_transform(gray: np.ndarray, window=(7, 9)) -> np.ndarray:
    """Describe every pixel by a bit string: is each neighbour darker than the centre?

    The code depends only on the order of brightness values, so it survives the gain
    and exposure differences that a real stereo pair always has.
    """
    wh, ww = window
    assert wh % 2 == 1 and ww % 2 == 1 and wh * ww - 1 <= 64
    ry, rx = wh // 2, ww // 2
    g = gray.astype(np.int16)
    pad = np.pad(g, ((ry, ry), (rx, rx)), mode="edge")
    h, w = g.shape
    code = np.zeros((h, w), np.uint64)
    for dy in range(wh):
        for dx in range(ww):
            if dy == ry and dx == rx:
                continue
            code = (code << np.uint64(1)) | (pad[dy:dy + h, dx:dx + w] < g).astype(np.uint64)
    return code


def _popcount(x: np.ndarray) -> np.ndarray:
    """Number of set bits in each uint64."""
    return np.bitwise_count(x).astype(np.uint8)


def cost_volume(census_left: np.ndarray, census_right: np.ndarray, max_disp: int) -> np.ndarray:
    """C[y, x, d] = Hamming distance between left pixel (y, x) and right pixel (y, x - d)."""
    h, w = census_left.shape
    bits = 64
    cost = np.full((h, w, max_disp), bits, np.uint8)     # no partner in the image: worst cost
    for d in range(max_disp):
        cost[:, d:, d] = _popcount(census_left[:, d:] ^ census_right[:, :w - d])
    return cost


def aggregate_path(cost: np.ndarray, dy: int, dx: int, p1: float, p2: float) -> np.ndarray:
    """Dynamic programming along one direction.

    L(p, d) = C(p, d) + min( L(q, d),
                             L(q, d-1) + P1,
                             L(q, d+1) + P1,
                             min_k L(q, k) + P2 )  -  min_k L(q, k)

    q is the previous pixel on the path. Subtracting min_k L(q, k) keeps the numbers
    bounded and does not change which disparity is cheapest.
    """
    h, w, nd = cost.shape
    c = cost.astype(np.float32)
    out = np.empty_like(c)
    big = np.float32(1e9)

    def step(cur_cost, prev):
        """One step of the recursion for a whole line of pixels at once. Shapes (n, nd)."""
        prev_min = prev.min(axis=1, keepdims=True)
        minus = np.concatenate([np.full((prev.shape[0], 1), big, np.float32), prev[:, :-1]], axis=1)
        plus = np.concatenate([prev[:, 1:], np.full((prev.shape[0], 1), big, np.float32)], axis=1)
        best = np.minimum(np.minimum(prev, prev_min + p2), np.minimum(minus, plus) + p1)
        return cur_cost + best - prev_min

    if dx != 0:
        # Walk over the columns. The previous pixel sits in the previous column,
        # dy rows up or down (dy = 0 for the horizontal paths).
        cols = range(w) if dx > 0 else range(w - 1, -1, -1)
        prev = None
        for x in cols:
            if prev is None:
                out[:, x] = c[:, x]                       # a path starts at the image border
            else:
                shifted = np.roll(prev, dy, axis=0)
                line = step(c[:, x], shifted)
                # Rows that have no previous pixel start a new path.
                if dy > 0:
                    line[:dy] = c[:dy, x]
                elif dy < 0:
                    line[dy:] = c[dy:, x]
                out[:, x] = line
            prev = out[:, x]
    else:
        rows = range(h) if dy > 0 else range(h - 1, -1, -1)
        prev = None
        for y in rows:
            out[y] = c[y] if prev is None else step(c[y], prev)
            prev = out[y]
    return out


def aggregate(cost: np.ndarray, p1: float, p2: float, paths=PATHS_8) -> np.ndarray:
    """S(p, d) = sum over all paths of L(p, d)."""
    total = np.zeros(cost.shape, np.float32)
    for dy, dx in paths:
        total += aggregate_path(cost, dy, dx, p1, p2)
    return total


def winner_take_all(volume: np.ndarray) -> np.ndarray:
    """Cheapest disparity per pixel, refined by fitting a parabola through its neighbours."""
    nd = volume.shape[2]
    d = volume.argmin(axis=2)
    dc = np.clip(d, 1, nd - 2)
    yy, xx = np.indices(d.shape)
    c0 = volume[yy, xx, dc - 1]
    c1 = volume[yy, xx, dc]
    c2 = volume[yy, xx, dc + 1]
    denom = c0 - 2 * c1 + c2
    offset = np.where(denom > 1e-6, 0.5 * (c0 - c2) / np.maximum(denom, 1e-6), 0.0)
    inner = (d >= 1) & (d <= nd - 2)
    return np.where(inner, dc + np.clip(offset, -0.5, 0.5), d).astype(np.float32)


def right_volume(volume: np.ndarray) -> np.ndarray:
    """The same costs seen from the right image: S_R(y, x, d) = S_L(y, x + d, d)."""
    h, w, nd = volume.shape
    out = np.full_like(volume, volume.max() + 1)
    for d in range(nd):
        out[:, :w - d, d] = volume[:, d:, d]
    return out


def left_right_check(disp_left: np.ndarray, disp_right: np.ndarray, tol: float) -> np.ndarray:
    """Keep a left pixel only if its partner in the right image points back at it.

    Pixels that fail are mostly occluded: visible in one camera and hidden in the other.
    """
    h, w = disp_left.shape
    xx = np.tile(np.arange(w), (h, 1))
    xr = np.clip(np.rint(xx - disp_left).astype(int), 0, w - 1)
    back = disp_right[np.arange(h)[:, None], xr]
    ok = (np.abs(disp_left - back) <= tol) & (xx - disp_left >= 0)
    return np.where(ok, disp_left, np.nan).astype(np.float32)


def sgm(left_bgr: np.ndarray, right_bgr: np.ndarray, params: SGMParams = SGMParams(), return_steps=False):
    """Disparity map of the left image. NaN marks pixels that failed the consistency check."""
    gl = cv2.cvtColor(left_bgr, cv2.COLOR_BGR2GRAY)
    gr = cv2.cvtColor(right_bgr, cv2.COLOR_BGR2GRAY)
    cost = cost_volume(census_transform(gl, params.census), census_transform(gr, params.census),
                       params.max_disp)
    if params.backend == "cpp":
        from . import sgm_cpp
        agg = sgm_cpp.aggregate(cost, params.p1, params.p2, params.paths)
    else:
        agg = aggregate(cost, params.p1, params.p2, params.paths)
    disp_l = winner_take_all(agg)
    disp_r = winner_take_all(right_volume(agg))
    disp = left_right_check(disp_l, disp_r, params.lr_tol)
    if params.median:
        filled = cv2.medianBlur(np.nan_to_num(disp, nan=0.0), params.median)
        disp = np.where(np.isnan(disp), np.nan, filled).astype(np.float32)
    if return_steps:
        raw = winner_take_all(cost.astype(np.float32))     # what you get without aggregation
        return disp, {"cost_only": raw, "aggregated": disp_l}
    return disp


def opencv_sgbm(left_bgr, right_bgr, max_disp: int) -> np.ndarray:
    """OpenCV's semi-global block matching, as the reference to compare against."""
    nd = int(np.ceil(max_disp / 16) * 16)
    block = 5
    matcher = cv2.StereoSGBM_create(minDisparity=0, numDisparities=nd, blockSize=block,
                                    P1=8 * 3 * block ** 2, P2=32 * 3 * block ** 2,
                                    disp12MaxDiff=1, uniquenessRatio=10,
                                    speckleWindowSize=100, speckleRange=2,
                                    mode=cv2.STEREO_SGBM_MODE_HH)
    disp = matcher.compute(left_bgr, right_bgr).astype(np.float32) / 16.0
    return np.where(disp > 0, disp, np.nan).astype(np.float32)


def evaluate(disp: np.ndarray, gt: np.ndarray, thresholds=(1.0, 2.0)) -> dict:
    """Error against ground truth on pixels where both exist."""
    known = np.isfinite(gt)
    both = known & np.isfinite(disp)
    err = np.abs(disp[both] - gt[both])
    out = {"density": both.sum() / known.sum(), "mae": float(err.mean())}
    for t in thresholds:
        out[f"bad{t:g}"] = float((err > t).mean())
    return out
