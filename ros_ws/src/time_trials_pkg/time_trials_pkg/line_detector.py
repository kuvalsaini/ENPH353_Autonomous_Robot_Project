"""Coloured line detection (red crosswalk, purple line, ...). No ROS.

A line across the road shows up as image rows that are mostly that colour.
find_line() reports how far above the bottom of the image the closest such
row is; LineWatcher turns that into "have we reached the line yet".
"""

import math

import cv2
import numpy as np


class LineColor:
    """HSV range for a line colour (tune with: ros2 run time_trials_pkg hsv_tuner).
    If h_min > h_max the hue wraps around 179 -> 0 (needed for red)."""

    def __init__(self, name, h_min, h_max, s_min, s_max, v_min, v_max):
        self.name = name
        self.h_min, self.h_max = h_min, h_max
        self.s_min, self.s_max = s_min, s_max
        self.v_min, self.v_max = v_min, v_max


RED = LineColor('red', 170, 10, 110, 255, 80, 255)       # wraps: 170..179 plus 0..10
PURPLE = LineColor('purple', 140, 179, 100, 255, 80, 255)

# a row counts as part of the line when at least this fraction of it is the colour
MIN_ROW_FRACTION = 0.1


def color_mask(image, color):
    """
    @param image BGR openCV image
    @param color LineColor
    @return binary mask (255 = that colour) the same size as the image
    """
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    c = color
    if c.h_min <= c.h_max:
        return cv2.inRange(hsv, (c.h_min, c.s_min, c.v_min), (c.h_max, c.s_max, c.v_max))
    return (cv2.inRange(hsv, (c.h_min, c.s_min, c.v_min), (179, c.s_max, c.v_max))
            | cv2.inRange(hsv, (0, c.s_min, c.v_min), (c.h_max, c.s_max, c.v_max)))


def find_line(image, color, min_row_fraction=MIN_ROW_FRACTION):
    """
    Find the closest line of this colour across the road.

    @param image BGR openCV image
    @param color LineColor
    @return height of the line's lowest row above the bottom of the image, in
            pixels (smaller = closer to the robot), or None if no line
    """
    mask = color_mask(image, color)
    per_row = np.count_nonzero(mask, axis=1)
    line_rows = np.flatnonzero(per_row >= min_row_fraction * image.shape[1])
    if line_rows.size == 0:
        return None
    return image.shape[0] - 1 - int(line_rows[-1])


def find_line_angle(image, color, min_area=300):
    """
    Angle of the biggest blob of this colour, e.g. a line across the road seen up close.
    On flat ground a line square across the robot's heading looks level in the image, so
    this is how far the robot is turned away from square to the line.

    @param image BGR openCV image
    @param color LineColor
    @param min_area px, smaller blobs are ignored
    @return (angle, points): angle in degrees, 0 = level, + = the line's left end is higher
            in the image (farther away: the robot is turned left of square), or None if no
            big enough blob; points = two image points on the fitted line, for drawing
    """
    mask = color_mask(image, color)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None, None
    blob = max(contours, key=cv2.contourArea)
    if cv2.contourArea(blob) < min_area:
        return None, None
    vx, vy, x0, y0 = (float(v) for v in cv2.fitLine(blob, cv2.DIST_L2, 0, 0.01, 0.01).ravel())
    if vx < 0:
        vx, vy = -vx, -vy  # point the direction left to right
    angle = math.degrees(math.atan2(vy, vx))  # image y points down, so left end higher = right end lower = +
    reach = image.shape[1]
    points = ((int(x0 - vx * reach), int(y0 - vy * reach)), (int(x0 + vx * reach), int(y0 + vy * reach)))
    return angle, points


class LineWatcher:
    """
    Decides when the robot has reached a line of one colour.

    Reached = the line is within trigger_height px of the bottom of the image,
    or (safety net) a close line (<= pass_height) vanished or jumped up by more
    than pass_jump within pass_window s, meaning we drove over it between frames.
    """

    def __init__(self, color, trigger_height, pass_height, pass_jump, pass_window):
        self.color = color
        self.trigger_height = trigger_height
        self.pass_height = pass_height
        self.pass_jump = pass_jump
        self.pass_window = pass_window
        self.min_row_fraction = MIN_ROW_FRACTION  # lower it for lines seen at an angle
        self.last = None  # (height, time) of the last sighting

    def update(self, image, now):
        """
        @param image BGR openCV image
        @param now time in seconds
        @return (reached, height, passed): reached is True once the line is
                reached, height is this frame's line height (None if not seen),
                passed is True if it was the safety net that triggered
        """
        height = find_line(image, self.color, self.min_row_fraction)
        if self._passed(height, now):
            return True, height, True
        if height is None:
            return False, None, False
        self.last = (height, now)
        return height <= self.trigger_height, height, False

    def _passed(self, height, now):
        if self.last is None:
            return False
        last_height, last_time = self.last
        if now - last_time > self.pass_window or last_height > self.pass_height:
            return False
        return height is None or height > last_height + self.pass_jump
