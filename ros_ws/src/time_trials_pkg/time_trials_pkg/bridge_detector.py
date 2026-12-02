"""The bridge in the grass section. Pure functions: image in, numbers out. No ROS.

Detection: the water is a pale, very uniform lavender (H ~120, S ~59, V ~134 on
the front camera). Nothing else on the course has that colour: the clue boards'
blue frames have the same hue but are much more saturated (S 255) and darker
(V ~100). On the bridge there's water on both sides of the image, so a detection
needs at least MIN_SIDE_PX water pixels in each half.

Following: on the bridge, steer to the centroid of the grass in a band of rows
just below the horizon (BAND_TOP..BAND_BOTTOM), where the bridge strip has
water on either side. Lower rows are grass across the whole image, so their
centroid is always the image centre and says nothing. The tree walls have the
same hue as the grass but are much darker (V ~50 vs ~139), so V_MIN removes them.

All settings are for the front camera (720x480). Tune with hsv_tuner.
"""

import cv2
import numpy as np

# --- water (bridge detection) ---
WATER_H_MIN, WATER_H_MAX = 110, 130
WATER_S_MIN, WATER_S_MAX = 35, 100
WATER_V_MIN, WATER_V_MAX = 100, 170
WATER_TOP_ROW = 150    # ignore rows above this (sky / far background)
# On the bridge (the reference frame) each side had ~6700-7900 water px; this is
# a generous fraction of that so it triggers as soon as water is clearly on both sides.
MIN_SIDE_PX = 3000

# --- grass (bridge following) ---
GRASS_H_MIN, GRASS_H_MAX = 15, 45
GRASS_S_MIN, GRASS_S_MAX = 40, 200
GRASS_V_MIN, GRASS_V_MAX = 90, 220   # V_MIN drops the dark tree walls (V ~50)
BAND_TOP = 280         # rows used for the centroid
BAND_BOTTOM = 340
MIN_GRASS_PX = 2000    # fewer grass px than this in the band = no centroid

OPEN_KERNEL = 5        # opening removes stray specks from both masks


def _mask(image, lo, hi):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, lo, hi)
    if OPEN_KERNEL > 1:
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((OPEN_KERNEL, OPEN_KERNEL), np.uint8))
    return mask


def water_mask(image):
    """@return binary mask (255 = water), zero above WATER_TOP_ROW"""
    mask = _mask(image, (WATER_H_MIN, WATER_S_MIN, WATER_V_MIN),
                 (WATER_H_MAX, WATER_S_MAX, WATER_V_MAX))
    mask[:WATER_TOP_ROW] = 0
    return mask


def water_sides(image):
    """@return (left_px, right_px): water pixels in the left / right half of the image"""
    mask = water_mask(image)
    mid = mask.shape[1] // 2
    return cv2.countNonZero(mask[:, :mid]), cv2.countNonZero(mask[:, mid:])


def water_on_both_sides(image, min_side_px=MIN_SIDE_PX):
    """@return (detected, left_px, right_px)"""
    left, right = water_sides(image)
    return left >= min_side_px and right >= min_side_px, left, right


def grass_mask(image):
    """@return binary mask (255 = grass, including the pale lines)"""
    return _mask(image, (GRASS_H_MIN, GRASS_S_MIN, GRASS_V_MIN),
                 (GRASS_H_MAX, GRASS_S_MAX, GRASS_V_MAX))


def grass_centroid(image, band_top=None, band_bottom=None):
    """
    @param band_top, band_bottom rows used (default BAND_TOP / BAND_BOTTOM)
    @return (cx, px, mask): column of the grass centroid in the band (None if
            fewer than MIN_GRASS_PX grass pixels), grass pixel count, full grass mask
    """
    top = BAND_TOP if band_top is None else band_top
    bottom = BAND_BOTTOM if band_bottom is None else band_bottom
    mask = grass_mask(image)
    xs = np.nonzero(mask[top:bottom])[1]
    if len(xs) < MIN_GRASS_PX:
        return None, len(xs), mask
    return float(xs.mean()), len(xs), mask


def draw_debug(image, cx, mask, band_top=None, band_bottom=None):
    """Front camera view with the grass mask tinted green, the band, the centroid
    (red) and the image centre (white)."""
    view = image.copy()
    view[mask > 0] = (view[mask > 0] * 0.6 + np.array([0, 100, 0])).astype(np.uint8)
    view[water_mask(image) > 0] = (255, 0, 255)
    w = view.shape[1]
    top = BAND_TOP if band_top is None else band_top
    bottom = BAND_BOTTOM if band_bottom is None else band_bottom
    cv2.rectangle(view, (0, top), (w - 1, bottom), (0, 255, 255), 2)
    cv2.line(view, (w // 2, top - 20), (w // 2, bottom + 20), (255, 255, 255), 1)
    if cx is not None:
        cv2.line(view, (int(cx), top - 20), (int(cx), bottom + 20), (0, 0, 255), 4)
    return view
