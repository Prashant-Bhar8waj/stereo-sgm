"""Download the public images this project uses (about 130 MB).

Middlebury 2014 stereo scenes: Scharstein et al., GCPR 2014, https://vision.middlebury.edu/stereo/data/
Checkerboard pairs: OpenCV sample data, https://github.com/opencv/opencv/tree/4.x/samples/data
"""
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCENES = ["Adirondack", "Playtable", "Recycle", "Storage"]
MIDD = "https://vision.middlebury.edu/stereo/data/scenes2014/datasets/{scene}-perfect/{name}"
OCV = "https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/{name}"


def fetch(url: str, dest: Path):
    if dest.exists():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    print("downloading", dest.relative_to(ROOT))
    urllib.request.urlretrieve(url, dest)


def main():
    for scene in SCENES:
        for name in ["im0.png", "im1.png", "calib.txt", "disp0.pfm"]:
            fetch(MIDD.format(scene=scene, name=name), ROOT / "data/middlebury" / scene / name)
    for i in [1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14]:      # pair 10 does not exist in the sample set
        for side in ["left", "right"]:
            name = f"{side}{i:02d}.jpg"
            fetch(OCV.format(name=name), ROOT / "data/calib" / name)


if __name__ == "__main__":
    main()
