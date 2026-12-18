"""The C++ path aggregation, loaded with ctypes. Build it first with cpp/build.sh."""
from __future__ import annotations

import ctypes
from pathlib import Path

import numpy as np

from .sgm import PATHS_8

_LIB_DIR = Path(__file__).resolve().parents[2] / "cpp"


def _load():
    for name in ("libsgm_core.dylib", "libsgm_core.so"):
        if (_LIB_DIR / name).exists():
            lib = ctypes.CDLL(str(_LIB_DIR / name))
            lib.sgm_aggregate.restype = None
            lib.sgm_aggregate.argtypes = [
                np.ctypeslib.ndpointer(np.uint8, flags="C_CONTIGUOUS"),      # cost
                ctypes.c_int, ctypes.c_int, ctypes.c_int,                    # h, w, nd
                np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS"),      # paths
                ctypes.c_int, ctypes.c_float, ctypes.c_float,                # n_paths, p1, p2
                np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS"),    # total (output)
            ]
            return lib
    return None


_lib = _load()


def available() -> bool:
    return _lib is not None


def aggregate(cost: np.ndarray, p1: float, p2: float, paths=PATHS_8) -> np.ndarray:
    """Same result as stereo_pick.sgm.aggregate, computed in C++."""
    if _lib is None:
        raise RuntimeError("C++ library not built; run cpp/build.sh")
    cost = np.ascontiguousarray(cost, np.uint8)
    h, w, nd = cost.shape
    total = np.empty((h, w, nd), np.float32)
    path_array = np.ascontiguousarray(paths, np.int32)
    _lib.sgm_aggregate(cost, h, w, nd, path_array, len(paths), p1, p2, total)
    return total
