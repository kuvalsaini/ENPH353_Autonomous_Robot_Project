"""Road detection. Pure functions: image in, numbers out. No ROS."""

import cv2
import numpy as np

PIXEL_ROW = 160    # centre of the scan band, counted from the bottom
BAND_HEIGHT = 40   # number of rows in the scan band
MIN_ROW_FRACTION = 0.5  # fraction of band rows that must see road, else "lost"

# second band, farther ahead, used only to measure road width (roundabout check);
# farther rows cover more ground sideways, so wide areas don't max out at 720 px
WIDTH_ROW = 232          # rows 229-236: the road reads 650+ px wide only at the roundabout
WIDTH_BAND_HEIGHT = 8

# HSV thresholds for the road (tune with: ros2 run time_trials_pkg hsv_tuner)
# The road is dark grey: any hue, low saturation, low brightness.
H_MIN, H_MAX = 0, 179
S_MIN, S_MAX = 0, 15
V_MIN, V_MAX = 0, 90


def band_limits(height, row=PIXEL_ROW, band=BAND_HEIGHT):
    """
    Image y range of a band of rows centred on `row`.

    @param height image height in pixels
    @param row band centre, counted from the bottom
    @param band number of rows in the band
    @return (top, bottom) so the band is rows top .. bottom-1
    """
    band = max(1, band)
    centre = height - max(1, min(row, height))
    top = max(0, centre - band // 2)
    bottom = min(height, top + band)
    return top, bottom


def longest_run(mask_row):
    """
    @param mask_row one row of a binary mask
    @return (start, end) columns of the longest run of set pixels, or None
    """
    pixels = np.flatnonzero(mask_row)
    if pixels.size == 0:
        return None
    breaks = np.where(np.diff(pixels) != 1)[0] + 1
    run = max(np.split(pixels, breaks), key=len)
    return int(run[0]), int(run[-1])


def scan_band(band_mask, top=0):
    """
    Find the road centre in a band of mask rows.

    Takes the middle of the longest run on each row, then the median of those
    middles, so a few noisy rows can't drag the result around.

    @param band_mask binary mask of just the band's rows
    @param top image y of the band's first row (only used to label rows)
    @return (centre, runs): centre column or None if too few rows see road,
            and a list of (y, start, end) for every row that found road
    """
    runs = []
    for i, mask_row in enumerate(band_mask):
        run = longest_run(mask_row)
        if run is not None:
            runs.append((top + i, *run))

    if not runs or len(runs) < MIN_ROW_FRACTION * len(band_mask):
        return None, runs

    centre = int(np.median([(start + end) / 2 for _, start, end in runs]))
    return centre, runs


def find_road(image, row=PIXEL_ROW, band=BAND_HEIGHT):
    """
    @param image BGR openCV image
    @param row band centre, counted from the bottom
    @param band number of rows in the band
    @return (centre, width): column of the road's centre and its median width
            in px across the band, or (None, None) if the road is lost
    """
    top, bottom = band_limits(image.shape[0], row, band)
    hsv = cv2.cvtColor(image[top:bottom], cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (H_MIN, S_MIN, V_MIN), (H_MAX, S_MAX, V_MAX))
    centre, runs = scan_band(mask, top)
    if centre is None:
        return None, None
    width = int(np.median([end - start + 1 for _, start, end in runs]))
    return centre, width


def band_min_width(band_mask):
    """
    @param band_mask binary road mask of just the band's rows
    @return narrowest longest-run width across the band's rows (0 if any row
            has no road), i.e. how wide the road is on *every* row
    """
    widths = []
    for mask_row in band_mask:
        run = longest_run(mask_row)
        widths.append(0 if run is None else run[1] - run[0] + 1)
    return min(widths) if widths else 0


def min_road_width(image, row=WIDTH_ROW, band=WIDTH_BAND_HEIGHT):
    """
    @param image BGR openCV image
    @return road width in px on the narrowest row of the width band
    """
    top, bottom = band_limits(image.shape[0], row, band)
    hsv = cv2.cvtColor(image[top:bottom], cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (H_MIN, S_MIN, V_MIN), (H_MAX, S_MAX, V_MAX))
    return band_min_width(mask)


def road_width(image, row=WIDTH_ROW, band=WIDTH_BAND_HEIGHT):
    """
    @return median road width in px across the width band, or None if lost
    """
    return find_road(image, row, band)[1]


def find_left_edge(image, row=PIXEL_ROW, band=BAND_HEIGHT):
    """
    @param image BGR openCV image
    @return column of the road's left edge (median across the band), or None
            if the road is lost
    """
    top, bottom = band_limits(image.shape[0], row, band)
    hsv = cv2.cvtColor(image[top:bottom], cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (H_MIN, S_MIN, V_MIN), (H_MAX, S_MAX, V_MAX))
    centre, runs = scan_band(mask, top)
    if centre is None:
        return None
    return int(np.median([start for _, start, _ in runs]))


def find_line_center(image, row=PIXEL_ROW, band=BAND_HEIGHT):
    """
    @return column of the road's centre, or None if the road is lost
    """
    return find_road(image, row, band)[0]


def compute_error(image, row=PIXEL_ROW, band=BAND_HEIGHT):
    """
    Pixel offset of the road centre from the image centre.

    @param image BGR openCV image
    @return (image centre - road centre) in pixels, positive when the road is
            left of centre, or None if the road is lost
    """
    centre = find_line_center(image, row, band)
    if centre is None:
        return None
    return image.shape[1] // 2 - centre
