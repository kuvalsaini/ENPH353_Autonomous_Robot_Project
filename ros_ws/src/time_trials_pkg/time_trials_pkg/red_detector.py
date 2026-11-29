"""Red crosswalk line detection. Pure functions: image in, numbers out. No ROS."""

import cv2
import numpy as np

# HSV thresholds for red (tune with: ros2 run time_trials_pkg hsv_tuner).
# Red wraps around hue 179 -> 0, so H_MIN > H_MAX means 170..179 plus 0..10.
H_MIN, H_MAX = 170, 10
S_MIN, S_MAX = 110, 255
V_MIN, V_MAX = 80, 255

# a row counts as "red line" when at least this fraction of it is red
MIN_ROW_FRACTION = 0.1


def red_mask(image):
    """
    @param image BGR openCV image
    @return binary mask (255 = red) the same size as the image
    """
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    if H_MIN <= H_MAX:
        return cv2.inRange(hsv, (H_MIN, S_MIN, V_MIN), (H_MAX, S_MAX, V_MAX))
    return (cv2.inRange(hsv, (H_MIN, S_MIN, V_MIN), (179, S_MAX, V_MAX))
            | cv2.inRange(hsv, (0, S_MIN, V_MIN), (H_MAX, S_MAX, V_MAX)))


def find_red_line(image):
    """
    Find the closest red line across the road.

    @param image BGR openCV image
    @return height of the line's lowest row above the bottom of the image, in
            pixels (smaller = closer to the robot), or None if no red line
    """
    mask = red_mask(image)
    red_per_row = np.count_nonzero(mask, axis=1)
    line_rows = np.flatnonzero(red_per_row >= MIN_ROW_FRACTION * image.shape[1])
    if line_rows.size == 0:
        return None
    return image.shape[0] - 1 - int(line_rows[-1])


def red_line_within(image, max_height):
    """
    @param image BGR openCV image
    @param max_height pixels above the bottom of the image
    @return True if a red line is within max_height of the bottom of the image
    """
    height = find_red_line(image)
    return height is not None and height <= max_height
