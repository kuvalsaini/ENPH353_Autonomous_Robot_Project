"""Motion detection by frame differencing. No ROS.

Only meaningful while the robot (and so the camera) is standing still.
Judges motion by the largest moving blob, so small far-away movers (e.g. the
truck in the background) are ignored while the nearby pedestrian is not.
"""

import cv2
import numpy as np

DIFF_THRESHOLD = 25    # grey-level change for a pixel to count as "changed"
MIN_BLOB_AREA = 1400    # px area the largest moving blob needs to count as motion
BLUR_KERNEL = 5        # blur before differencing to ignore pixel noise
MERGE_KERNEL = 7       # dilation size that merges an object's pieces into one blob


class MotionDetector:
    def __init__(self, diff_threshold=DIFF_THRESHOLD, min_blob_area=MIN_BLOB_AREA):
        self.diff_threshold = diff_threshold
        self.min_blob_area = min_blob_area
        self.merge_kernel = np.ones((MERGE_KERNEL, MERGE_KERNEL), np.uint8)
        self.reset()

    def reset(self):
        """Forget the previous frame (call when the camera starts a new still view)."""
        self.prev = None
        self.last_blob_x = None  # centre column of the largest moving blob in the last update

    def update(self, image):
        """
        Compare this frame with the previous one.

        @param image BGR openCV image
        @return (moving, area, view): moving is True if the largest moving blob
                is at least min_blob_area, area is that blob's size in px, view
                is a debug image of the moving blobs with the largest boxed
                (None on the first frame)
        """
        grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        grey = cv2.GaussianBlur(grey, (BLUR_KERNEL, BLUR_KERNEL), 0)

        if self.prev is None:
            self.prev = grey
            return False, 0, None

        diff = cv2.absdiff(grey, self.prev)
        self.prev = grey
        _, mask = cv2.threshold(diff, self.diff_threshold, 255, cv2.THRESH_BINARY)

        # merge each object's edges into one blob, then measure the blobs
        mask = cv2.dilate(mask, self.merge_kernel)
        count, _, stats, _ = cv2.connectedComponentsWithStats(mask)

        view = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        if count <= 1:  # label 0 is the background
            return False, 0, view

        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        x, y, w, h, area = (int(v) for v in stats[largest])
        self.last_blob_x = x + w // 2
        moving = area >= self.min_blob_area

        colour = (0, 0, 255) if moving else (0, 255, 255)  # red = counts, yellow = too small
        cv2.rectangle(view, (x, y), (x + w, y + h), colour, 2)
        cv2.putText(view, str(area), (x, max(15, y - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2)
        return moving, area, view
