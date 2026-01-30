"""Reading Middlebury 2014 scenes: images, ground-truth disparity (PFM) and calibration."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class Calib:
    """Calibration of a rectified pair. Lengths in pixels, baseline in millimetres."""

    f: float          # focal length
    cx: float         # principal point of the left camera
    cy: float
    baseline: float   # distance between the camera centres, mm
    doffs: float      # cx_right - cx_left: disparity of a point at infinity is -doffs
    ndisp: int        # upper bound on the disparity

    def scaled(self, s: float) -> "Calib":
        """Calibration after resizing the images by factor s (s = 0.25 for quarter size)."""
        return Calib(self.f * s, self.cx * s, self.cy * s, self.baseline,
                     self.doffs * s, int(np.ceil(self.ndisp * s)))


def read_calib(path: Path) -> Calib:
    text = Path(path).read_text()
    cam0 = [float(v) for v in re.findall(r"[-\d.]+", text.split("cam0=")[1].split("]")[0])]
    get = lambda key: float(re.search(rf"{key}=([-\d.]+)", text).group(1))
    return Calib(f=cam0[0], cx=cam0[2], cy=cam0[5], baseline=get("baseline"),
                 doffs=get("doffs"), ndisp=int(get("ndisp")))


def read_pfm(path: Path) -> np.ndarray:
    """Read a single-channel PFM file. Unknown disparities are stored as inf."""
    with open(path, "rb") as fh:
        assert fh.readline().strip() == b"Pf", "expected a single-channel PFM"
        w, h = map(int, fh.readline().split())
        scale = float(fh.readline())
        data = np.frombuffer(fh.read(), "<f4" if scale < 0 else ">f4").reshape(h, w)
    return np.flipud(data).copy()          # PFM stores the bottom row first


def load_scene(folder: Path, scale: float = 0.25):
    """Return left, right (BGR, resized), ground-truth disparity (resized, NaN = unknown), calib."""
    folder = Path(folder)
    left = cv2.imread(str(folder / "im0.png"))
    right = cv2.imread(str(folder / "im1.png"))
    gt = read_pfm(folder / "disp0.pfm")
    calib = read_calib(folder / "calib.txt")
    if scale != 1.0:
        size = (round(left.shape[1] * scale), round(left.shape[0] * scale))
        left = cv2.resize(left, size, interpolation=cv2.INTER_AREA)
        right = cv2.resize(right, size, interpolation=cv2.INTER_AREA)
        # Nearest neighbour: averaging disparities across a depth edge would invent
        # surfaces that do not exist. A disparity also shrinks with the image.
        gt = cv2.resize(gt, size, interpolation=cv2.INTER_NEAREST) * scale
        calib = calib.scaled(scale)
    gt = np.where(np.isfinite(gt), gt, np.nan).astype(np.float32)
    return left, right, gt, calib
