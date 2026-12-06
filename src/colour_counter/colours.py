"""
Colour names for a torso crop.

Every pixel of the (downscaled) crop is labelled with an HSV range and the label that covers
the most pixels wins. Voting per pixel avoids a classic pitfall of averaging hue: red sits at
both ends of OpenCV's hue axis (0 and 179), so the *mean* hue of a red shirt lands near 90,
which is cyan/green.
"""

import cv2
import numpy as np

# OpenCV HSV: H in [0, 179], S and V in [0, 255].  name -> list of (lower, upper) ranges
HSV_COLOR_RANGES = {
    "black":  [((0, 0, 0), (179, 255, 50))],
    "white":  [((0, 0, 200), (179, 40, 255))],
    "gray":   [((0, 0, 51), (179, 40, 199))],
    "red":    [((0, 70, 51), (10, 255, 255)), ((170, 70, 51), (179, 255, 255))],
    "orange": [((11, 70, 51), (24, 255, 255))],
    "yellow": [((25, 70, 51), (35, 255, 255))],
    "green":  [((36, 70, 51), (85, 255, 255))],
    "blue":   [((86, 70, 51), (130, 255, 255))],
    "purple": [((131, 70, 51), (169, 255, 255))],
}

# Achromatic colours are checked first: a dark or washed-out pixel has no reliable hue.
PRIORITY = ["black", "white", "gray", "red", "orange", "yellow", "green", "blue", "purple"]

# Drawing colours (BGR) for the overlay and the report chart
SWATCH_BGR = {
    "black": (40, 40, 40), "white": (245, 245, 245), "gray": (150, 150, 150),
    "red": (40, 40, 220), "orange": (30, 140, 255), "yellow": (40, 220, 240),
    "green": (60, 180, 60), "blue": (220, 110, 40), "purple": (170, 60, 150),
    "other": (120, 120, 120), "unknown": (90, 90, 90),
}


def colour_histogram(crop_bgr, ranges=HSV_COLOR_RANGES, size=32):
    """Returns {colour_name: fraction_of_pixels}; pixels matching no range count as 'other'."""
    small = cv2.resize(crop_bgr, (size, size), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    unassigned = np.ones(hsv.shape[:2], dtype=bool)
    total = unassigned.size
    hist = {}
    for name in PRIORITY:
        if name not in ranges:
            continue
        mask = np.zeros_like(unassigned)
        for lower, upper in ranges[name]:
            mask |= cv2.inRange(hsv, np.array(lower, np.uint8), np.array(upper, np.uint8)) > 0
        mask &= unassigned
        unassigned &= ~mask
        hist[name] = float(mask.sum()) / total
    hist["other"] = float(unassigned.sum()) / total
    return hist


def classify_shirt_color(crop_bgr, ranges=HSV_COLOR_RANGES, min_share=0.30):
    """
    Dominant colour name of a torso crop.
    Returns 'unknown' for an empty crop and 'other' if no named colour covers `min_share`.
    """
    if crop_bgr is None or crop_bgr.size == 0:
        return "unknown"
    hist = colour_histogram(crop_bgr, ranges)
    named = {k: v for k, v in hist.items() if k != "other"}
    best = max(named, key=named.get)
    return best if named[best] >= min_share else "other"
