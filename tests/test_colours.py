import cv2
import numpy as np
import pytest

from colour_counter.colours import classify_shirt_color, colour_histogram


def patch_hsv(h, s, v, size=(40, 30)):
    hsv = np.full((*size, 3), (h, s, v), np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


@pytest.mark.parametrize(
    "hsv, expected",
    [
        ((0, 0, 20), "black"),
        ((0, 10, 240), "white"),
        ((0, 10, 120), "gray"),
        ((5, 200, 200), "red"),
        ((175, 200, 200), "red"),
        ((18, 200, 220), "orange"),
        ((30, 200, 220), "yellow"),
        ((60, 200, 150), "green"),
        ((110, 200, 150), "blue"),
        ((150, 200, 150), "purple"),
    ],
)
def test_solid_colours(hsv, expected):
    assert classify_shirt_color(patch_hsv(*hsv)) == expected


def test_red_split_across_hue_wraparound_is_still_red():
    # half the pixels at hue 2, half at hue 177: the mean hue (~90) would say cyan/green
    left, right = patch_hsv(2, 220, 200, (40, 20)), patch_hsv(177, 220, 200, (40, 20))
    assert classify_shirt_color(np.hstack([left, right])) == "red"


def test_logo_on_shirt_does_not_change_majority():
    shirt = patch_hsv(110, 200, 150, (60, 60))
    shirt[20:35, 20:35] = (255, 255, 255)  # white print
    assert classify_shirt_color(shirt) == "blue"


def test_unknown_and_other():
    assert classify_shirt_color(None) == "unknown"
    assert classify_shirt_color(np.zeros((0, 0, 3), np.uint8)) == "unknown"
    # low saturation but not gray (S between 41 and 69) matches no range
    assert classify_shirt_color(patch_hsv(60, 55, 150)) == "other"


def test_histogram_sums_to_one():
    rng = np.random.default_rng(1)
    img = rng.integers(0, 255, (50, 50, 3), dtype=np.uint8)
    assert sum(colour_histogram(img).values()) == pytest.approx(1.0)
