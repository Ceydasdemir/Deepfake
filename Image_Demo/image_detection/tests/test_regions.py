"""Run directly or with pytest from the repository."""
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from face_regions import describe_peak

BOX = (20, 30, 148, 286)
POINTS = np.array([[52, 108], [116, 108], [84, 150], [61, 188], [107, 188]])


def peak(x, y):
    heat = np.zeros((256, 128))
    heat[y, x] = 1
    return heat


def test_features():
    assert describe_peak(peak(96, 78), BOX, POINTS) == "near an eye"
    assert describe_peak(peak(64, 120), BOX, POINTS) == "near the nose"
    assert describe_peak(peak(64, 158), BOX, POINTS) == "near the mouth"


def test_fallback():
    assert describe_peak(peak(64, 139), BOX, POINTS) == "in the centre of the face crop"
    assert describe_peak(peak(64, 158), BOX, None) == "in the centre of the face crop"
    assert describe_peak(peak(0, 0), BOX, POINTS) == "in the upper left of the face crop"


def test_unusable():
    assert describe_peak(np.zeros((5, 5)), BOX, POINTS) is None
    assert describe_peak(peak(2, 2) + peak(90, 140), BOX, POINTS) is None
    assert describe_peak(np.array([[1, np.nan]]), BOX, POINTS) is None


if __name__ == "__main__":
    test_features()
    test_fallback()
    test_unusable()
    print("Region checks passed.")
