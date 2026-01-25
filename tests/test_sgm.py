import numpy as np

from stereo_pick import sgm


def _pair(shift_fn, h=60, w=120, seed=0):
    """A random-texture left image and the right image it would produce for a given disparity."""
    rng = np.random.default_rng(seed)
    left = rng.integers(0, 255, (h, w), dtype=np.uint8)
    left = np.stack([left] * 3, axis=2)
    disp = shift_fn(h, w)
    right = np.zeros_like(left)
    for y in range(h):
        for x in range(w):
            xr = x - int(disp[y, x])
            if 0 <= xr < w:
                right[y, xr] = left[y, x]
    return left, right, disp.astype(np.float32)


def test_census_ignores_brightness_change():
    rng = np.random.default_rng(1)
    img = rng.integers(0, 200, (20, 30)).astype(np.uint8)
    brighter = (img.astype(np.float32) * 1.2 + 10).astype(np.uint8)   # monotonic change
    assert np.array_equal(sgm.census_transform(img), sgm.census_transform(brighter))


def test_constant_shift_is_recovered():
    left, right, gt = _pair(lambda h, w: np.full((h, w), 7))
    disp = sgm.sgm(left, right, sgm.SGMParams(max_disp=16))
    inner = disp[5:-5, 12:-5]
    assert np.nanmean(np.abs(inner - 7)) < 0.1
    assert np.isfinite(inner).mean() > 0.95


def test_two_planes():
    def two(h, w):
        d = np.full((h, w), 4)
        d[:, w // 2:] = 10          # the right half is closer to the camera
        return d
    left, right, gt = _pair(two)
    disp = sgm.sgm(left, right, sgm.SGMParams(max_disp=16))
    ok = np.isfinite(disp)
    assert np.mean(np.abs(disp[ok] - gt[ok]) <= 1) > 0.9


def test_cost_volume_zero_at_true_disparity():
    left, right, _ = _pair(lambda h, w: np.full((h, w), 3))
    gl, gr = left[..., 0], right[..., 0]
    cost = sgm.cost_volume(sgm.census_transform(gl), sgm.census_transform(gr), 8)
    assert np.median(cost[10:-10, 15:-10, 3]) == 0
