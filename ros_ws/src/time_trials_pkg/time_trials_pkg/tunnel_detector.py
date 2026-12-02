"""The brick tunnel in the mountain section. Pure functions: image in, numbers out. No ROS.

The tunnel walls are red-brown brick (H ~8, S ~133, V ~94 on the front camera), far
from the grass hue (H ~28); the grey mortar lines are low saturation and drop out.

Detection: brick in both halves of the image (at least MIN_SIDE_PX each).

Following: the tunnel is a circular arch, so near its top the two walls curve in and
join (no gap to measure). Rows are scanned from the bottom of the image up, and only
rows with a wall on BOTH sides and a gap between them are kept; the lowest N_ROWS of
those (where the walls meet the floor, the widest part of the opening) give the left
and right inner wall edges. A wall is a brick run at least MIN_WALL_RUN px wide, so
stray brown dirt in the grass doesn't count. If only one wall is found, the caller
offsets from it by half the last measured gap.

All settings are for the front camera (720x480). Tune with hsv_tuner.
"""

import cv2
import numpy as np

# brick colour (hue wraps: red-brown sits just above 0)
H_MAX_LOW = 14             # H 0..H_MAX_LOW
H_MIN_HIGH = 170           # or H H_MIN_HIGH..179
S_MIN, S_MAX = 90, 255
V_MIN, V_MAX = 60, 220
OPEN_KERNEL = 5            # opening removes specks

MIN_SIDE_PX = 30000        # brick px needed in EACH image half to count as the tunnel (at the
                           # entrance: ~34k left, ~42k right)
SCAN_TOP = 60              # rows scanned for wall edges: SCAN_BOTTOM up to SCAN_TOP
SCAN_BOTTOM = 470
SCAN_STEP = 2
MIN_WALL_RUN = 15          # px, shortest brick run that counts as a wall in a row
MIN_GAP = 60               # px, gap between the walls must be at least this
N_ROWS = 10                # lowest rows with both walls used (median)


def brick_mask(image):
    """@return binary mask (255 = brick)"""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (0, S_MIN, V_MIN), (H_MAX_LOW, S_MAX, V_MAX))
    mask |= cv2.inRange(hsv, (H_MIN_HIGH, S_MIN, V_MIN), (179, S_MAX, V_MAX))
    if OPEN_KERNEL > 1:
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((OPEN_KERNEL, OPEN_KERNEL), np.uint8))
    return mask


def brick_sides(mask):
    """@return (left_px, right_px): brick pixels in the left / right half"""
    mid = mask.shape[1] // 2
    return cv2.countNonZero(mask[:, :mid]), cv2.countNonZero(mask[:, mid:])


def _runs(row):
    """(start, end) of brick runs at least MIN_WALL_RUN long in one mask row (end exclusive)."""
    on = np.concatenate(([0], (row > 0).astype(np.int8), [0]))
    edges = np.flatnonzero(np.diff(on))
    starts, ends = edges[::2], edges[1::2]
    keep = (ends - starts) >= MIN_WALL_RUN
    return list(zip(starts[keep], ends[keep]))


def find_walls(mask):
    """
    @return (left, right, rows): inner edge columns of the left / right wall (None if not
            found) and the rows they came from. Uses the lowest rows with both walls;
            if there are none, the lowest rows with a single wall (one of left/right None).
    """
    w = mask.shape[1]
    both, single = [], []
    for y in range(min(SCAN_BOTTOM, mask.shape[0] - 1), SCAN_TOP - 1, -SCAN_STEP):
        runs = _runs(mask[y])
        if not runs:
            continue
        # widest gap between consecutive wall runs = the tunnel opening in this row
        best = None
        for (s0, e0), (s1, e1) in zip(runs, runs[1:]):
            if s1 - e0 >= MIN_GAP and (best is None or s1 - e0 > best[1] - best[0]):
                best = (e0 - 1, s1)
        if best is not None:
            both.append((y, best[0], best[1]))
            if len(both) >= N_ROWS:
                break
        elif len(single) < N_ROWS:
            # one wall only: which side is it on?
            cx = (runs[0][0] + runs[-1][1]) / 2
            single.append((y, runs[-1][1] - 1, None) if cx < w / 2 else (y, None, runs[0][0]))
    if both:
        rows = [r[0] for r in both]
        return int(np.median([r[1] for r in both])), int(np.median([r[2] for r in both])), rows
    if single:
        rows = [r[0] for r in single]
        lefts = [r[1] for r in single if r[1] is not None]
        rights = [r[2] for r in single if r[2] is not None]
        left = int(np.median(lefts)) if len(lefts) >= len(rights) and lefts else None
        right = int(np.median(rights)) if left is None and rights else None
        return left, right, rows
    return None, None, []


def detect(image, min_side_px=MIN_SIDE_PX):
    """
    @return dict: in_tunnel (brick on both sides), left_px, right_px, left, right
            (inner wall edges, None if not found), rows (rows used), mask
    """
    mask = brick_mask(image)
    left_px, right_px = brick_sides(mask)
    left, right, rows = find_walls(mask)
    return {'in_tunnel': left_px >= min_side_px and right_px >= min_side_px,
            'left_px': left_px, 'right_px': right_px,
            'left': left, 'right': right, 'rows': rows, 'mask': mask}


def draw_debug(image, det, target=None):
    """Front camera view: brick tinted, rows used (cyan), wall edges (blue/orange),
    target (green), image centre (white)."""
    view = image.copy()
    m = det['mask'] > 0
    view[m] = (view[m] * 0.5 + np.array([0, 0, 120])).astype(np.uint8)
    w = view.shape[1]
    for y in det['rows']:
        cv2.line(view, (0, y), (w - 1, y), (255, 255, 0), 1)
    if det['rows']:
        y0, y1 = min(det['rows']) - 15, max(det['rows']) + 15
        for x, col in ((det['left'], (255, 0, 0)), (det['right'], (0, 165, 255))):
            if x is not None:
                cv2.line(view, (x, y0), (x, y1), col, 3)
        if target is not None:
            cv2.line(view, (int(target), y0 - 10), (int(target), y1 + 10), (0, 255, 0), 3)
    cv2.line(view, (w // 2, 0), (w // 2, view.shape[0] - 1), (255, 255, 255), 1)
    return view
