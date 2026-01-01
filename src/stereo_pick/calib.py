"""Stereo calibration and rectification with a checkerboard (OpenCV does the optimisation)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class StereoCalibration:
    K1: np.ndarray
    D1: np.ndarray
    K2: np.ndarray
    D2: np.ndarray
    R: np.ndarray            # rotation from camera 1 to camera 2
    T: np.ndarray            # translation from camera 1 to camera 2, in board squares
    rms_left: float          # reprojection error of each camera alone, pixels
    rms_right: float
    rms_stereo: float        # reprojection error of the joint solution, pixels
    image_size: tuple
    pairs_used: list


def find_corners(gray: np.ndarray, pattern=(9, 6)):
    found, corners = cv2.findChessboardCorners(gray, pattern)
    if not found:
        return None
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)
    return cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)


def calibrate(folder: Path, pattern=(9, 6)) -> StereoCalibration:
    """Calibrate from pairs named leftNN.jpg / rightNN.jpg. Lengths come out in board squares."""
    board = np.zeros((pattern[0] * pattern[1], 3), np.float32)
    board[:, :2] = np.mgrid[0:pattern[0], 0:pattern[1]].T.reshape(-1, 2)
    obj, pts_l, pts_r, used = [], [], [], []
    size = None
    for left_path in sorted(Path(folder).glob("left*.jpg")):
        right_path = left_path.with_name(left_path.name.replace("left", "right"))
        gl = cv2.imread(str(left_path), cv2.IMREAD_GRAYSCALE)
        gr = cv2.imread(str(right_path), cv2.IMREAD_GRAYSCALE)
        cl, cr = find_corners(gl, pattern), find_corners(gr, pattern)
        if cl is None or cr is None:
            continue                                  # the board must be seen by both cameras
        obj.append(board); pts_l.append(cl); pts_r.append(cr); used.append(left_path.stem[-2:])
        size = gl.shape[::-1]
    rms_l, K1, D1, _, _ = cv2.calibrateCamera(obj, pts_l, size, None, None)
    rms_r, K2, D2, _, _ = cv2.calibrateCamera(obj, pts_r, size, None, None)
    # Keep the intrinsics found per camera and solve only for the pose between the cameras.
    rms_s, K1, D1, K2, D2, R, T, _, _ = cv2.stereoCalibrate(
        obj, pts_l, pts_r, K1, D1, K2, D2, size, flags=cv2.CALIB_FIX_INTRINSIC)
    return StereoCalibration(K1, D1, K2, D2, R, T, rms_l, rms_r, rms_s, size, used)


def rectify_maps(cal: StereoCalibration):
    """Remapping tables that turn both images so that matching points share a row."""
    R1, R2, P1, P2, Q, roi1, roi2 = cv2.stereoRectify(cal.K1, cal.D1, cal.K2, cal.D2,
                                                      cal.image_size, cal.R, cal.T, alpha=0)
    map_l = cv2.initUndistortRectifyMap(cal.K1, cal.D1, R1, P1, cal.image_size, cv2.CV_32FC1)
    map_r = cv2.initUndistortRectifyMap(cal.K2, cal.D2, R2, P2, cal.image_size, cv2.CV_32FC1)
    return map_l, map_r, (R1, R2, P1, P2, Q)


def row_error(cal: StereoCalibration, folder: Path, pattern=(9, 6)):
    """After rectification a corner must sit on the same row in both images.
    Returns the mean and the maximum row difference over all corners, in pixels."""
    _, _, (R1, R2, P1, P2, _) = rectify_maps(cal)
    diffs = []
    for tag in cal.pairs_used:
        cl = find_corners(cv2.imread(str(Path(folder) / f"left{tag}.jpg"), 0), pattern)
        cr = find_corners(cv2.imread(str(Path(folder) / f"right{tag}.jpg"), 0), pattern)
        ul = cv2.undistortPoints(cl, cal.K1, cal.D1, R=R1, P=P1)
        ur = cv2.undistortPoints(cr, cal.K2, cal.D2, R=R2, P=P2)
        diffs.append(np.abs(ul[:, 0, 1] - ur[:, 0, 1]))
    diffs = np.concatenate(diffs)
    return float(diffs.mean()), float(diffs.max())
