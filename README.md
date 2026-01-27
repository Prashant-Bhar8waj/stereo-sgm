# Stereo depth from scratch, ending in a pick pose

Semi-global matching written in plain NumPy, checked against ground truth and against OpenCV,
then used to find a flat box face and the pose a gripper would need to reach it.

![Point cloud of the Storage scene with the pick frame](docs/figures/cloud_storage.gif)

The three steps:

1. **Calibrate and rectify** a stereo pair from checkerboard images.
2. **Compute disparity** with semi-global matching (census cost, 8 paths, sub-pixel, left-right check).
3. **Turn disparity into 3D points**, pull out flat patches with RANSAC, and choose one to pick.

All images are public: four scenes from the Middlebury 2014 stereo set and the checkerboard pairs
that ship with OpenCV.

## Results

### Disparity

Quarter-resolution images (about 720 x 480), all pixels with ground truth, four scenes.
`bad1` is the share of pixels that are off by more than one pixel.

| Scene | Method | Pixels kept | bad1 | bad2 | Mean error (px) | Time |
|---|---|---|---|---|---|---|
| Adirondack | census cost only | 100% | 46.3% | 39.4% | 6.99 | |
| | this repo | 85.3% | 8.2% | 5.0% | 1.05 | 0.8 s |
| | OpenCV SGBM | 81.1% | 9.8% | 6.4% | 1.17 | 0.05 s |
| Playtable | census cost only | 100% | 56.9% | 51.7% | 8.72 | |
| | this repo | 83.3% | 13.6% | 9.4% | 1.53 | 0.7 s |
| | OpenCV SGBM | 81.9% | 15.1% | 10.4% | 1.13 | 0.05 s |
| Recycle | census cost only | 100% | 50.4% | 43.1% | 7.03 | |
| | this repo | 86.0% | 11.4% | 6.6% | 1.09 | 0.7 s |
| | OpenCV SGBM | 82.8% | 10.3% | 6.0% | 0.79 | 0.05 s |
| Storage | census cost only | 100% | 59.9% | 54.8% | 20.51 | |
| | this repo | 78.0% | 11.3% | 8.5% | 2.24 | 1.7 s |
| | OpenCV SGBM | 64.7% | 9.3% | 6.9% | 1.67 | 0.1 s |

Averaged over the four scenes both methods have 11.1% bad1. This version keeps more pixels (83% against
78%) and has a larger mean error (1.48 px against 1.19 px), so its wrong pixels are wrong by more.
It is 10 to 25 times slower. Times are from one run on an Apple M4 Pro and vary by a few tenths of a second between runs.

The comparison is not fully even. OpenCV's matcher also applies a uniqueness test and a speckle
filter, which throw away doubtful pixels; this version has only the left-right check and a 3 x 3
median. Errors are measured on the pixels each method keeps.

The first row of each scene shows what the matching cost gives without aggregation: about half of
all pixels are wrong. The aggregation along 8 paths is what brings that to about one in nine.

![Disparity on the Storage scene](docs/figures/disparity_storage.png)

### Pick pose

On the Storage scene the code finds 7 flat patches and picks the front of the small cardboard box.

![Flat patches and the chosen pick frame](docs/figures/pick_storage.png)

Each patch is compared with a plane fitted to the ground-truth points under the same mask:

| Depth | Size (mm) | Tilt | Fit RMS | Centre error | Normal error | |
|---|---|---|---|---|---|---|
| 0.88 m | 169 x 124 | 14° | 0.9 mm | 0.2 mm | 0.1° | cut by the image border |
| 1.42 m | 152 x 111 | 32° | 1.8 mm | 1.2 mm | 0.7° | **picked** |
| 1.70 m | 331 x 307 | 20° | 2.7 mm | 1.6 mm | 0.1° | |
| 3.03 m | 633 x 92 | 42° | 7.9 mm | 3.0 mm | 43.4° | a cardboard tube, not a plane |
| 3.15 m | 772 x 114 | 17° | 13.7 mm | 10.1 mm | 4.0° | |
| 3.16 m | 791 x 241 | 17° | 13.3 mm | 33.5 mm | 5.5° | |
| 3.63 m | 379 x 208 | 4° | 12.5 mm | 0.5 mm | 6.8° | wall |

Up to 1.7 m the centre is within 2 mm and the normal within 1°. At 3 m and beyond the normal is off
by 4° to 7°. That follows from the geometry: with this camera a quarter-pixel disparity error moves
a point by 3 mm at 1.4 m and by about 15 mm at 3.1 m, because depth error grows with the square of
the distance.

The pick rule is simple on purpose. A patch must be box-sized (100 to 600 mm), face the camera within 50°,
and lie fully inside the image, because a face cut by the border has an unknown centre. Of the
patches that pass, the closest one wins. The pose has its origin at the patch centre, z along the
normal pointing out of the surface, and x along the longer side.

### Calibration

13 checkerboard pairs from the OpenCV samples (640 x 480).

| | |
|---|---|
| Reprojection RMS, left / right camera | 0.41 px / 0.46 px |
| Reprojection RMS, stereo | 0.45 px |
| Row difference of corners after rectification | mean 0.14 px, max 3.6 px |
| Rotation between the cameras | 0.31° |
| Baseline | 3.35 board squares (the square size of the sample board is not documented) |

![Rectification and SGM on a checkerboard pair](docs/figures/calibration.png)

The right panel is a failure case kept on purpose. A checkerboard repeats every two squares, so many
disparities have the same cost, and the white wall behind it has no texture at all. The matcher
returns patchy, partly wrong depth on the board and rejects most of the wall.

## Where it fails

- **Repeating patterns and plain surfaces**, as on the checkerboard pair above.
- **Curved objects.** The plane search reports a cardboard tube as a flat patch with a normal 43° off.
  There is no test yet that rejects a patch because it is curved.
- **Thin structures and depth edges.** The error map shows the errors along object outlines.
- **Speed.** About one second for a 720 x 480 pair with 65 to 163 disparities. The cost volume is
  held as float32 in memory, so full-resolution Middlebury images (2880 x 1988, 290 disparities)
  would need about 6 GB per volume, and the code holds three of them.
- **Slanted surfaces.** The penalty P1 favours constant disparity, which pulls slanted surfaces
  towards steps. On the faces measured here the effect stayed under 1°.
- The pick rule knows nothing about the gripper, collisions or what is behind the face.

## How the matcher works

`src/stereo_pick/sgm.py`, about 200 lines:

- **Census transform.** Each pixel becomes a 62-bit code: is each neighbour in a 7 x 9 window darker
  than the centre? The code depends only on the order of brightness values, so a gain or exposure
  difference between the cameras does not change it.
- **Cost volume.** `C[y, x, d]` is the Hamming distance between the code at `(y, x)` in the left image
  and at `(y, x - d)` in the right image.
- **Path aggregation.** Along each of 8 directions,
  `L(p, d) = C(p, d) + min(L(q, d), L(q, d±1) + P1, min_k L(q, k) + P2) - min_k L(q, k)`
  where `q` is the previous pixel on the path. P1 = 8 allows small changes (slanted surfaces), P2 = 96 makes jumps
  expensive (they should happen only at object borders). The 8 results are added up.
- **Winner takes all**, then a parabola through the cost at `d - 1, d, d + 1` for sub-pixel precision.
- **Left-right check.** The right image's disparity is read from the same volume
  (`S_R(y, x, d) = S_L(y, x + d, d)`); a left pixel is kept only if its partner points back within one pixel.

The loops run over image columns or rows only; each step works on a whole line of pixels and all
disparities at once.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e . pytest
python scripts/download_data.py        # about 130 MB of public images
python scripts/01_calibrate.py         # calibration report and figure
python scripts/02_disparity.py         # error table and disparity figures
python scripts/03_pick_pose.py         # patches, pick pose, GIF and PLY point cloud
pytest                                 # 9 tests on synthetic data
```

## References

- H. Hirschmüller, "Stereo Processing by Semiglobal Matching and Mutual Information", IEEE TPAMI 30(2), 2008.
- R. Zabih and J. Woodfill, "Non-parametric Local Transforms for Computing Visual Correspondence", ECCV 1994.
- D. Scharstein et al., "High-Resolution Stereo Datasets with Subpixel-Accurate Ground Truth", GCPR 2014.
- M. Fischler and R. Bolles, "Random Sample Consensus", Communications of the ACM 24(6), 1981.
