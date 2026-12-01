"""Off-road (grass) lane detection. Pure functions: image in, numbers out. No ROS.

In the off-road section the lane is two faint pale lines (low saturation,
brighter than the ground) on a noisy grass/dirt texture. Pipeline:
blur -> threshold (HSV, adaptive on V, or LAB) -> median -> open/close ->
keep big, line-shaped contours (redrawn filled) -> column histogram of a
near band -> left/right peaks.
"""

import cv2
import numpy as np

# --- masking (tune with: ros2 run time_trials_pkg grass_tuner <frames folder>) ---
BLUR_KERNEL = 7          # heavy blur to wash out the grass texture (odd)
S_MAX = 91               # lines are pale: saturation below this
V_MIN = 140             # ... and brighter than the ground: value above this
MASK_MODE = 0            # 0 = HSV (S_MAX / V_MIN), 1 = adaptiveThreshold on V, 2 = LAB (chroma / L)
ADAPTIVE_BLOCK = 51      # neighbourhood size for adaptiveThreshold (odd)
ADAPTIVE_C = -10         # negative = pixel must be this much brighter than its neighbourhood
ADAPTIVE_S_MAX = 90      # adaptive mode still requires lowish saturation
LAB_CHROMA_MAX = 22      # LAB mode: lines are neutral grey-white, sqrt((a-128)^2+(b-128)^2) below this
LAB_L_MIN = 148          # LAB mode: ... and bright, L above this
MEDIAN_KERNEL = 0        # median blur on the mask after thresholding, removes specks (0 = off, odd)
MORPH_KERNEL = 1         # open (remove specks) then close (join line pieces)
MIN_CONTOUR_AREA = 1500  # px, smaller blobs are texture noise (with ADAPTIVE_MIN_AREA: the start/max)
ADAPTIVE_MIN_AREA = False # lower MIN_CONTOUR_AREA on frames where no line is found, then creep back up
MIN_AREA_FLOOR = 300      # px, never go below this
MIN_AREA_LOWER_FACTOR = 0.7  # each retry on a frame with no lines: area *= this
MIN_AREA_RAISE_STEP = 100    # px added back per frame while lines are found
MIN_LINE_ASPECT = 0.0    # keep only line-shaped blobs: minAreaRect long/short side ratio above this
SMOOTH_FILTER = False    # also require low texture: local std dev of brightness below SMOOTH_STD_MAX
SMOOTH_WINDOW = 5        # px window for the local std dev (odd)
SMOOTH_STD_MAX = 4.0     # lines are smooth (~3), bright dirt is busier (~5)

# --- line finding ---
GRASS_ROW = 121          # near band centre, counted from the bottom
GRASS_BAND_HEIGHT = 11   # rows in the near band
HIST_SMOOTH = 5          # px, box filter on the column histogram
PEAK_MIN_FRACTION = 0.08  # a peak needs line pixels in at least this fraction of band rows
PEAK_MIN_SEPARATION = 180 # px, two peaks closer than this are the same line
TRACK_LINES = True       # search only within TRACK_WINDOW px of last frame's lines (full search otherwise)
TRACK_WINDOW = 120       # px either side of last frame's line
TRACK_LOST_FRAMES = 1    # frames a tracked line can go unseen before it's forgotten (-> full search)
TRACK_WIDTH_TOLERANCE = 0.2   # a newly searched-for line must be within this fraction of the
                              # remembered lane width from the other line (rejects mid-lane noise)


TUNABLE = ['MASK_MODE', 'S_MAX', 'V_MIN', 'BLUR_KERNEL', 'ADAPTIVE_BLOCK', 'ADAPTIVE_C',
           'ADAPTIVE_S_MAX', 'LAB_CHROMA_MAX', 'LAB_L_MIN', 'MEDIAN_KERNEL', 'MORPH_KERNEL', 'MIN_CONTOUR_AREA', 'ADAPTIVE_MIN_AREA', 'MIN_LINE_ASPECT', 'GRASS_ROW',
           'GRASS_BAND_HEIGHT', 'HIST_SMOOTH', 'PEAK_MIN_FRACTION', 'PEAK_MIN_SEPARATION', 'SMOOTH_FILTER', 'SMOOTH_WINDOW', 'SMOOTH_STD_MAX',
           'TRACK_LINES', 'TRACK_WINDOW', 'TRACK_LOST_FRAMES', 'TRACK_WIDTH_TOLERANCE']


def settings(**overrides):
    """
    The detection settings: the module constants above, with any overrides
    applied. Overrides use the lowercase name, e.g. settings(s_max=70).
    """
    cfg = {name: globals()[name] for name in TUNABLE}
    for key, value in overrides.items():
        name = key.upper()
        if name not in cfg:
            raise KeyError(f'unknown grass setting {key!r}')
        cfg[name] = value
    return cfg


def odd(n):
    return max(1, int(n) | 1)


def _blobs(image, c):
    """
    Threshold + median + open/close, then find the blobs (external contours).
    @return (image shape, list of (contour, area, aspect)), before any filtering
    """
    blur = odd(c['BLUR_KERNEL'])
    blurred = cv2.GaussianBlur(image, (blur, blur), 0)
    mode = int(c['MASK_MODE'])
    if mode == 2:  # LAB: neutral (low chroma) and bright
        lab = cv2.cvtColor(blurred, cv2.COLOR_BGR2LAB).astype(np.int32)
        chroma_sq = (lab[..., 1] - 128) ** 2 + (lab[..., 2] - 128) ** 2
        mask = ((chroma_sq < c['LAB_CHROMA_MAX'] ** 2)
                & (lab[..., 0] > c['LAB_L_MIN'])).astype(np.uint8) * 255
    else:
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
        s, v = hsv[..., 1], hsv[..., 2]
        if mode == 1:  # adaptive threshold on V
            bright = cv2.adaptiveThreshold(v, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY,
                                           max(3, odd(c['ADAPTIVE_BLOCK'])), c['ADAPTIVE_C'])
            mask = cv2.bitwise_and(bright, (s < c['ADAPTIVE_S_MAX']).astype(np.uint8) * 255)
        else:  # HSV
            mask = ((s < c['S_MAX']) & (v > c['V_MIN'])).astype(np.uint8) * 255

    if c['SMOOTH_FILTER']:  # bright AND smooth: drop busy (textured) pixels
        gray = cv2.cvtColor(blurred, cv2.COLOR_BGR2GRAY).astype(np.float32)
        k = odd(c['SMOOTH_WINDOW'])
        mean = cv2.blur(gray, (k, k))
        std = np.sqrt(np.maximum(cv2.blur(gray * gray, (k, k)) - mean * mean, 0))
        mask[std >= c['SMOOTH_STD_MAX']] = 0

    if c['MEDIAN_KERNEL'] > 1:
        mask = cv2.medianBlur(mask, odd(c['MEDIAN_KERNEL']))

    k = max(1, int(c['MORPH_KERNEL']))
    kernel = np.ones((k, k), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    blobs = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < MIN_AREA_FLOOR:
            continue  # never kept at any setting, skip the shape work
        (_, _), (rw, rh), _ = cv2.minAreaRect(contour)
        aspect = max(rw, rh) / max(1.0, min(rw, rh))
        blobs.append((contour, area, aspect))
    return mask.shape, blobs


def _filter(blobs, min_area, min_aspect):
    """Clean mask: only blobs at least min_area px and line-shaped (aspect above
    min_aspect), redrawn filled (which also fills holes inside a line)."""
    shape, items = blobs
    mask = np.zeros(shape, np.uint8)
    kept = [cnt for cnt, area, aspect in items if area >= min_area and aspect >= min_aspect]
    if kept:
        cv2.drawContours(mask, kept, -1, 255, cv2.FILLED)
    return mask


def line_mask(image, **overrides):
    """
    @param image BGR openCV image
    @param overrides any of the settings in TUNABLE, lowercase (for tuning)
    @return binary mask (255 = pale line) the same size as the image
    """
    c = settings(**overrides)
    return _filter(_blobs(image, c), c['MIN_CONTOUR_AREA'], c['MIN_LINE_ASPECT'])


def band_limits(height, row=GRASS_ROW, band=GRASS_BAND_HEIGHT):
    """Image y range [top, bottom) of the near band centred on `row` (from the bottom)."""
    centre = height - max(1, min(row, height))
    top = max(0, centre - band // 2)
    return top, min(height, top + max(1, band))


def find_peaks(hist, min_height, min_separation, max_peaks=2):
    """Strongest peaks in a 1D histogram, at least min_separation apart."""
    h = hist.astype(float).copy()
    peaks = []
    while len(peaks) < max_peaks:
        x = int(np.argmax(h))
        if h[x] < min_height:
            break
        peaks.append(x)
        h[max(0, x - min_separation):x + min_separation + 1] = 0
    return sorted(peaks)


def _strongest(hist, lo, hi, min_height):
    """Column of the highest histogram value in [lo, hi), or None if below min_height."""
    lo, hi = max(0, int(lo)), min(len(hist), int(hi))
    if hi <= lo:
        return None
    x = lo + int(np.argmax(hist[lo:hi]))
    return x if hist[x] >= min_height else None


def _lines_from_mask(mask, c, width, prev=(None, None)):
    """
    Find the left/right lines in the band of a clean mask.
    @param prev (left, right) from last frame; with TRACK_LINES a known line is only
           searched for within TRACK_WINDOW px of it, a missing one by full search
           (on the correct side of the other line)
    """
    top, bottom = band_limits(mask.shape[0], max(1, c['GRASS_ROW']), max(1, c['GRASS_BAND_HEIGHT']))
    hist = np.count_nonzero(mask[top:bottom], axis=0).astype(float)
    smooth = max(1, int(c['HIST_SMOOTH']))
    hist = np.convolve(hist, np.ones(smooth) / smooth, mode='same')
    min_h = c['PEAK_MIN_FRACTION'] * (bottom - top)
    sep = int(c['PEAK_MIN_SEPARATION'])
    if not c['TRACK_LINES']:
        prev = (None, None)
    win = int(c['TRACK_WINDOW'])

    left = right = None
    windows = []
    tracked = {'left': False, 'right': False}
    if prev[0] is not None:
        windows.append((prev[0] - win, prev[0] + win))
        left = _strongest(hist, prev[0] - win, prev[0] + win + 1, min_h)
        tracked['left'] = left is not None
    if prev[1] is not None:
        windows.append((prev[1] - win, prev[1] + win))
        right = _strongest(hist, prev[1] - win, prev[1] + win + 1, min_h)
        tracked['right'] = right is not None
    if left is not None and right is not None and right - left < sep:
        right = None  # both windows landed on the same line
        tracked['right'] = False

    if prev == (None, None):  # nothing tracked: full search, as before
        peaks = find_peaks(hist, min_h, sep)
        if len(peaks) == 2:
            left, right = peaks
        elif len(peaks) == 1:  # one line: decide which by which side of centre it's on
            if peaks[0] < width // 2:
                left = peaks[0]
            else:
                right = peaks[0]
    else:  # look for a line we don't have yet (not one we're tracking but lost this frame)
        if prev[0] is None and right is not None:
            left = _strongest(hist, 0, right - sep + 1, min_h)
        if prev[1] is None and left is not None:
            right = _strongest(hist, left + sep, width, min_h)
    return {'left': left, 'right': right, 'mask': mask, 'hist': hist,
            'top': top, 'bottom': bottom, 'windows': windows, 'tracked': tracked}


def detect_grass(image, **overrides):
    """
    Find the two lane lines in the near band (fixed MIN_CONTOUR_AREA).

    @param overrides any of the settings in TUNABLE, lowercase (for tuning)
    @return dict with
        left, right   column of each line (None if not seen)
        mask          the full line mask
        hist          smoothed column histogram of the band
        top, bottom   band rows in the image
        min_area      the blob size filter used
    """
    c = settings(**overrides)
    det = _lines_from_mask(line_mask(image, **overrides), c, image.shape[1])
    det['min_area'] = c['MIN_CONTOUR_AREA']
    return det


class GrassDetector:
    """
    detect_grass with memory between frames, for the two optional features:
      TRACK_LINES        search near last frame's lines (forgotten after
                         TRACK_LOST_FRAMES unseen frames -> full search)
      ADAPTIVE_MIN_AREA  on a frame with no lines, retry with smaller blob size
                         filters (x MIN_AREA_LOWER_FACTOR, down to MIN_AREA_FLOOR);
                         while lines are found, raise it back by MIN_AREA_RAISE_STEP
                         per frame toward MIN_CONTOUR_AREA
    Only the cheap size filter is repeated when retrying.
    """

    def __init__(self):
        self.prev = [None, None]  # last known left / right line
        self.lost = [0, 0]
        self.width = None         # lane width from the last frame with both lines tracked
        self.area = None          # current adaptive blob size filter

    def detect(self, image, **overrides):
        c = settings(**overrides)
        blobs = _blobs(image, c)
        max_area = c['MIN_CONTOUR_AREA']
        adaptive = c['ADAPTIVE_MIN_AREA']
        area = min(self.area if (adaptive and self.area is not None) else max_area, max_area)
        while True:
            det = _lines_from_mask(_filter(blobs, area, c['MIN_LINE_ASPECT']), c, image.shape[1],
                                   tuple(self.prev))
            found = det['left'] is not None or det['right'] is not None
            if found or not adaptive or area <= MIN_AREA_FLOOR:
                break
            area = max(MIN_AREA_FLOOR, int(area * MIN_AREA_LOWER_FACTOR))
        det['min_area'] = area
        if c['TRACK_LINES']:
            self._check_width(det, c)
        if adaptive:
            self.area = min(max_area, area + MIN_AREA_RAISE_STEP) if found else area

        for i, x in enumerate((det['left'], det['right'])):
            if x is not None:
                self.prev[i], self.lost[i] = x, 0
            else:
                self.lost[i] += 1
                if self.lost[i] > c['TRACK_LOST_FRAMES']:
                    self.prev[i] = None
        return det

    def _check_width(self, det, c):
        """Drop a line found by searching (not tracked) if it isn't about one
        remembered lane width from the other line; remember the width when both
        lines are tracked."""
        left, right = det['left'], det['right']
        if left is None or right is None:
            return
        if det['tracked']['left'] and det['tracked']['right']:
            self.width = right - left
            return
        if self.width is None:
            return
        if abs((right - left) - self.width) > c['TRACK_WIDTH_TOLERANCE'] * self.width:
            side = 'right' if det['tracked']['left'] else 'left'
            det[side] = None
            det['rejected'] = side


def draw_half_lane(img, det, half_lane):
    """
    Shade half_lane px from each detected line toward the lane centre (blue tint
    from the left line, orange from the right), with a thin line where the
    target would be if that were the only line. With both lines visible and the
    right half_lane, the two strips meet at the midpoint.
    """
    top, bottom = det['top'], det['bottom']
    w = img.shape[1]
    overlay = img.copy()
    spans = []
    if det['left'] is not None:
        spans.append((det['left'], det['left'] + half_lane, (255, 0, 0)))
    if det['right'] is not None:
        spans.append((det['right'] - half_lane, det['right'], (0, 165, 255)))
    for x0, x1, col in spans:
        x0, x1 = int(max(0, min(w - 1, x0))), int(max(0, min(w - 1, x1)))
        cv2.rectangle(overlay, (min(x0, x1), top), (max(x0, x1), bottom), col, -1)
    cv2.addWeighted(overlay, 0.35, img, 0.65, 0, dst=img)
    for x0, x1, col in spans:  # thin line at the single-line target
        end = x1 if col == (255, 0, 0) else x0
        if 0 <= end < w:
            cv2.line(img, (int(end), top - 20), (int(end), bottom + 20), col, 1)


def draw_debug(image, det, target=None, half_lane=None):
    """Debug view: image with band, peaks and target, next to the mask with the histogram.
    With half_lane, also shows the half-lane distance from each line (draw_half_lane)."""
    h, w = image.shape[:2]
    view = image.copy()
    mask_bgr = cv2.cvtColor(det['mask'], cv2.COLOR_GRAY2BGR)
    for img in (view, mask_bgr):
        if half_lane is not None:
            draw_half_lane(img, det, half_lane)
        for lo, hi in det.get('windows', []):  # tracking search windows
            overlay = img.copy()
            cv2.rectangle(overlay, (int(max(0, lo)), det['top'] - 25),
                          (int(min(w - 1, hi)), det['bottom'] + 25), (255, 0, 255), -1)
            cv2.addWeighted(overlay, 0.25, img, 0.75, 0, dst=img)
        cv2.line(img, (0, det['top']), (w, det['top']), (0, 0, 255), 1)
        cv2.line(img, (0, det['bottom'] - 1), (w, det['bottom'] - 1), (0, 0, 255), 1)
        for x, col in ((det['left'], (255, 0, 0)), (det['right'], (0, 165, 255))):
            if x is not None:
                cv2.line(img, (x, det['top'] - 10), (x, det['bottom'] + 10), col, 3)
        if target is not None:
            cv2.line(img, (int(target), det['top'] - 15), (int(target), det['bottom'] + 15),
                     (0, 255, 0), 3)
        cv2.line(img, (w // 2, det['top'] - 5), (w // 2, det['bottom'] + 5), (255, 255, 255), 1)
    # histogram along the bottom of the mask view
    band_rows = max(1, det['bottom'] - det['top'])
    pts = [(x, h - 1 - int(det['hist'][x] / band_rows * 100)) for x in range(w)]
    cv2.polylines(mask_bgr, [np.array(pts, np.int32)], False, (0, 255, 255), 1)
    return np.hstack([view, mask_bgr])
