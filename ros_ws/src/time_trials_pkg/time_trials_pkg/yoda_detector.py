"""Baby Yoda detection by colour. No ROS.

Yoda is a brown coat with a green head and ears on top. Green alone would match
the grass and brown alone the dirt, so a detection needs both: a big enough
brown (coat) blob with enough green (skin) pixels just above or inside it.

Tune the ranges live with: ros2 run time_trials_pkg yoda_tuner
(Starting values come from the model's material colours, not from camera
frames, so expect to adjust them.)
"""

import cv2
import numpy as np

from time_trials_pkg.line_detector import LineColor, color_mask

COAT = LineColor('coat', 5, 25, 80, 230, 30, 170)    # brown
SKIN = LineColor('skin', 30, 60, 50, 180, 50, 230)   # muted green

COAT_MIN_AREA = 800   # px, smallest coat blob that can be Yoda
SKIN_MIN_AREA = 150   # px of skin needed in/above the coat blob
SKIN_SEARCH_UP = 1.0  # look for skin this many coat-heights above the coat's top
REQUIRE_SKIN = True   # False = any big coat blob counts (if the skin range won't tune)
MERGE_KERNEL = 7      # dilation that joins a blob's pieces before measuring it


class YodaDetector:
    def __init__(self, coat=COAT, skin=SKIN, coat_min_area=COAT_MIN_AREA,
                 skin_min_area=SKIN_MIN_AREA, require_skin=REQUIRE_SKIN):
        self.coat = coat
        self.skin = skin
        self.coat_min_area = coat_min_area
        self.skin_min_area = skin_min_area
        self.require_skin = require_skin
        self.kernel = np.ones((MERGE_KERNEL, MERGE_KERNEL), np.uint8)

    def detect(self, image):
        """
        @param image BGR openCV image
        @return (found, coat_area, skin_area, view): found is True if Yoda is in
                view, the areas are for the best candidate (0 if none), view is a
                debug image with coat pixels brown, skin pixels green and the
                best candidate boxed (red = counts, yellow = not enough)
        """
        coat_mask = cv2.dilate(color_mask(image, self.coat), self.kernel)
        skin_mask = color_mask(image, self.skin)

        view = image.copy()
        view[coat_mask > 0] = (40, 70, 120)
        view[skin_mask > 0] = (60, 200, 60)

        count, _, stats, _ = cv2.connectedComponentsWithStats(coat_mask)
        best = None  # (score, coat_area, skin_area, box)
        for i in range(1, count):  # label 0 is the background
            x, y, w, h, area = (int(v) for v in stats[i])
            if area < self.coat_min_area // 4:
                continue  # far too small to bother with
            top = max(0, y - int(SKIN_SEARCH_UP * h))
            skin_area = int(np.count_nonzero(skin_mask[top:y + h, x:x + w]))
            ok = area >= self.coat_min_area and (
                not self.require_skin or skin_area >= self.skin_min_area)
            score = (ok, area)
            if best is None or score > best[0]:
                best = (score, area, skin_area, (x, top, w, y + h - top))

        if best is None:
            return False, 0, 0, view
        (found, _), coat_area, skin_area, (x, y, w, h) = best
        colour = (0, 0, 255) if found else (0, 255, 255)
        cv2.rectangle(view, (x, y), (x + w, y + h), colour, 2)
        cv2.putText(view, f'coat {coat_area} skin {skin_area}', (x, max(15, y - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 2)
        return found, coat_area, skin_area, view
