import numpy as np
import pytest

from stereo_pick import sgm, sgm_cpp

pytestmark = pytest.mark.skipif(not sgm_cpp.available(), reason="run cpp/build.sh first")


def test_cpp_matches_numpy_on_random_costs():
    rng = np.random.default_rng(0)
    cost = rng.integers(0, 64, (23, 31, 12), dtype=np.uint8)
    ours = sgm.aggregate(cost, 8.0, 96.0)
    fast = sgm_cpp.aggregate(cost, 8.0, 96.0)
    assert np.allclose(ours, fast, atol=1e-3)


@pytest.mark.parametrize("path", sgm.PATHS_8)
def test_each_direction_matches(path):
    rng = np.random.default_rng(1)
    cost = rng.integers(0, 64, (9, 14, 7), dtype=np.uint8)
    assert np.allclose(sgm.aggregate_path(cost, *path, 8.0, 96.0),
                       sgm_cpp.aggregate(cost, 8.0, 96.0, [path]), atol=1e-3)
