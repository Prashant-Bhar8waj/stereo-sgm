import numpy as np

from stereo_pick import cloud
from stereo_pick.io import Calib

CALIB = Calib(f=1000.0, cx=160.0, cy=120.0, baseline=100.0, doffs=0.0, ndisp=64)


def _plane_disparity(h=240, w=320, z0=1000.0, slope_x=0.4):
    """Disparity image of a tilted plane z = z0 + slope_x * x (millimetres)."""
    xx, yy = np.meshgrid(np.arange(w), np.arange(h))
    # Ray through pixel: x = (u - cx) z / f. Solve z = z0 + slope_x * x for z.
    z = z0 / (1 - slope_x * (xx - CALIB.cx) / CALIB.f)
    return (CALIB.f * CALIB.baseline / z).astype(np.float32), z


def test_depth_from_disparity():
    disp, z = _plane_disparity()
    points = cloud.disparity_to_points(disp, CALIB)
    assert np.allclose(points[..., 2], z, rtol=1e-4)
    assert abs(points[120, 160, 0]) < 1e-3 and abs(points[120, 160, 1]) < 1e-3   # centre pixel on the axis


def test_plane_normal_is_recovered():
    disp, _ = _plane_disparity(slope_x=0.4)
    points = cloud.disparity_to_points(disp, CALIB).reshape(-1, 3)
    normal, d, inliers = cloud.ransac_plane(points, tol_mm=1.0)
    expected = np.array([0.4, 0.0, -1.0]) / np.linalg.norm([0.4, 0.0, -1.0])
    assert abs(abs(normal @ expected) - 1) < 1e-4
    assert inliers.mean() > 0.99


def test_ransac_ignores_outliers():
    rng = np.random.default_rng(0)
    plane = np.c_[rng.uniform(-100, 100, (500, 2)), np.full(500, 800.0)]
    junk = rng.uniform(-100, 100, (200, 3)) + [0, 0, 600]
    normal, d, inliers = cloud.ransac_plane(np.vstack([plane, junk]), tol_mm=1.0, rng=rng)
    assert abs(abs(normal[2]) - 1) < 1e-3
    assert inliers[:500].all()


def test_pose_is_a_rotation_and_sits_on_the_patch():
    disp, _ = _plane_disparity(slope_x=0.2)
    points = cloud.disparity_to_points(disp, CALIB)
    patches = cloud.find_patches(points, CALIB, min_pixels=1000)
    assert len(patches) == 1
    pose = patches[0].pose
    r = pose[:3, :3]
    assert np.allclose(r.T @ r, np.eye(3), atol=1e-5) and np.linalg.det(r) > 0.99
    assert pose[2, 2] < 0                         # z axis points back at the camera


def test_depth_error_grows_with_square_of_distance():
    near = cloud.depth_error_mm(1000, CALIB)
    far = cloud.depth_error_mm(2000, CALIB)
    assert abs(far / near - 4) < 1e-6
