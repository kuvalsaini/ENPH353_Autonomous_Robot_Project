#!/usr/bin/env python3
"""
Live HSV threshold tuner.

Subscribes to the camera and shows the frame next to the HSV mask, with
sliders for the thresholds. Drive the robot around (e.g. teleop) while
tuning to check the values hold up on curves and in shadows.

Keys (with the tuner window focused):
    p    print the current values, ready to paste into lane_detector.py
         (or bridge_detector.py with preset:=centroid)
         (set LowerH > UpperH to wrap hue around 179 -> 0, for red)
    s    save the current raw frame to save_dir (default nn_training/images)
    Esc  quit
"""

import os
import time

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge, CvBridgeError
from rclpy.node import Node
from sensor_msgs.msg import Image

from time_trials_pkg import bridge_detector, lane_detector
from time_trials_pkg.driver_node import KEEP_LEFT_AFTER_FRACTION, KEEP_LEFT_OFFSET

WINDOW = 'HSV Tuner'
DEFAULT_SAVE_DIR = '~/2026_competition_ws/nn_training/images'

# (name, max, initial) -- OpenCV hue only goes to 179
SLIDERS = [
    ('LowerH', 179, lane_detector.H_MIN),
    ('UpperH', 179, lane_detector.H_MAX),
    ('LowerS', 255, lane_detector.S_MIN),
    ('UpperS', 255, lane_detector.S_MAX),
    ('LowerV', 255, lane_detector.V_MIN),
    ('UpperV', 255, lane_detector.V_MAX),
    ('Blur', 10, 0),  # median blur kernel = 2*value + 1, 0 = off
    ('Row', 479, lane_detector.PIXEL_ROW),  # band centre, counted from the bottom
    ('Band', 100, lane_detector.BAND_HEIGHT),  # rows in the band
    ('WidthRow', 479, lane_detector.WIDTH_ROW),  # roundabout width band centre
]


# preset:=centroid starts the H/S/V sliders at the grass centroid colour (bridge_detector.py: the
# bridge and the after-tunnel centroid), instead of the road colour (lane_detector.py)
CENTROID_PRESET = {
    'LowerH': bridge_detector.GRASS_H_MIN, 'UpperH': bridge_detector.GRASS_H_MAX,
    'LowerS': bridge_detector.GRASS_S_MIN, 'UpperS': bridge_detector.GRASS_S_MAX,
    'LowerV': bridge_detector.GRASS_V_MIN, 'UpperV': bridge_detector.GRASS_V_MAX,
}


class HSVTuner(Node):
    def draw_centroid(self, view, mask, key, v):
        """preset:=centroid view: the grass centroid the driver steers to, in the after-tunnel
        CENTROID-mode band (POST_TUNNEL_BAND, yellow) and the bridge band (cyan), instead of the
        road overlays."""
        from time_trials_pkg.driver_node import POST_TUNNEL_BAND as BAND
        h, w = mask.shape
        texts = [
            _centroid_overlay(view, mask, w, BAND[0], BAND[1], 'after tunnel', (0, 255, 255)),
            _centroid_overlay(view, mask, w, bridge_detector.BAND_TOP, bridge_detector.BAND_BOTTOM,
                              'bridge', (255, 255, 0)),
            f'image centre {w // 2}']
        for x_off in (0, w):
            cv2.line(view, (x_off + w // 2, 0), (x_off + w // 2, h - 1), (255, 255, 255), 1)
        for i, text in enumerate(texts):
            cv2.putText(view, text, (10, 25 + 25 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.imshow(WINDOW, view)
        if key == ord('p'):
            print(f"\n# bridge_detector.py (grass centroid)\n"
                  f"GRASS_H_MIN, GRASS_H_MAX = {v['LowerH']}, {v['UpperH']}\n"
                  f"GRASS_S_MIN, GRASS_S_MAX = {v['LowerS']}, {v['UpperS']}\n"
                  f"GRASS_V_MIN, GRASS_V_MAX = {v['LowerV']}, {v['UpperV']}\n", flush=True)
        elif key == ord('s'):
            os.makedirs(self.save_dir, exist_ok=True)
            path = os.path.join(self.save_dir, f'frame_{time.strftime("%Y%m%d_%H%M%S")}.png')
            cv2.imwrite(path, self.frame)
            self.get_logger().info(f'Saved {path}')

    def __init__(self):
        super().__init__('hsv_tuner')
        self.save_dir = os.path.expanduser(
            self.declare_parameter('save_dir', DEFAULT_SAVE_DIR).value)
        self.preset = self.declare_parameter('preset', 'road').value.lower()

        self.bridge = CvBridge()
        self.frame = None
        self.create_subscription(Image, '/camera/image_raw', self.image_callback, 1)

        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        start = CENTROID_PRESET if self.preset == 'centroid' else {}
        for name, maximum, initial in SLIDERS:
            cv2.createTrackbar(name, WINDOW, start.get(name, initial), maximum, lambda _: None)
        if self.preset == 'centroid':
            self.get_logger().info('Sliders start at the grass centroid colour (bridge_detector.py)')

        # GUI runs on a timer so it never blocks the camera callback
        self.create_timer(1 / 30, self.update_gui)
        self.get_logger().info('Keys: p = print values, s = save frame, Esc = quit')

    def image_callback(self, msg):
        try:
            self.frame = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
        except CvBridgeError as e:
            self.get_logger().error(str(e))

    def read_sliders(self):
        return {name: cv2.getTrackbarPos(name, WINDOW) for name, _, _ in SLIDERS}

    def update_gui(self):
        key = cv2.waitKey(1) & 0xFF
        if key == 27:  # Esc
            raise SystemExit

        if self.frame is None:
            return

        v = self.read_sliders()
        image = self.frame
        if v['Blur'] > 0:
            image = cv2.medianBlur(image, 2 * v['Blur'] + 1)

        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        lower = np.array([v['LowerH'], v['LowerS'], v['LowerV']])
        upper = np.array([v['UpperH'], v['UpperS'], v['UpperV']])
        if lower[0] <= upper[0]:
            mask = cv2.inRange(hsv, lower, upper)
        else:
            # LowerH > UpperH: hue wraps around 179 -> 0 (for red)
            mask = (cv2.inRange(hsv, lower, np.array([179, upper[1], upper[2]]))
                    | cv2.inRange(hsv, np.array([0, lower[1], lower[2]]), upper))

        # show what passes the mask in colour, next to the full frame
        kept = cv2.bitwise_and(image, image, mask=mask)
        view = np.hstack([image, kept])
        if self.preset == 'centroid':
            self.draw_centroid(view, mask, key, v)
            return

        # run the same band scan the driver uses
        h, w = image.shape[:2]
        top, bottom = lane_detector.band_limits(h, v['Row'], v['Band'])
        centre, runs = lane_detector.scan_band(mask[top:bottom], top)

        # band outline (red) on both halves
        cv2.line(view, (0, top), (2 * w, top), (0, 0, 255), 1)
        cv2.line(view, (0, bottom - 1), (2 * w, bottom - 1), (0, 0, 255), 1)

        # per row: road edges (blue) and row middle (yellow) on the mask side
        for y, start, end in runs:
            cv2.circle(view, (w + start, y), 2, (255, 0, 0), -1)
            cv2.circle(view, (w + end, y), 2, (255, 0, 0), -1)
            cv2.circle(view, (w + (start + end) // 2, y), 1, (0, 255, 255), -1)

        mid_y = (top + bottom) // 2
        if centre is not None:
            # median centre the robot steers to (red), plus image centre (white)
            for x_off in (0, w):
                cv2.line(view, (x_off + centre, top - 10), (x_off + centre, bottom + 10),
                         (0, 0, 255), 3)
                cv2.line(view, (x_off + w // 2, top - 5), (x_off + w // 2, bottom + 5),
                         (255, 255, 255), 1)
            # keep-left target (green): road's left edge + KEEP_LEFT_OFFSET, as the driver does
            left_edge = int(np.median([s for _, s, _ in runs]))
            keep_left = left_edge + KEEP_LEFT_OFFSET
            after = left_edge + int(KEEP_LEFT_AFTER_FRACTION
                                    * np.median([e - s + 1 for _, s, e in runs]))
            for x_off in (0, w):
                cv2.line(view, (x_off + keep_left, top - 10), (x_off + keep_left, bottom + 10),
                         (0, 255, 0), 3)   # green: during the left turn
                cv2.line(view, (x_off + after, top - 10), (x_off + after, bottom + 10),
                         (255, 255, 0), 3)  # cyan: after the turn
            width = int(np.median([e - s + 1 for _, s, e in runs]))
            status = (f'error {w // 2 - centre:+d}px  width {width}px  '
                      f'keep-left error {w // 2 - keep_left:+d}px  '
                      f'({len(runs)}/{bottom - top} rows)')
        else:
            status = f'ROAD LOST  ({len(runs)}/{bottom - top} rows)'
        cv2.putText(view, status, (10, max(20, top - 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        # roundabout width band (orange)
        wtop, wbottom = lane_detector.band_limits(h, v['WidthRow'],
                                                  lane_detector.WIDTH_BAND_HEIGHT)
        cv2.line(view, (0, wtop), (2 * w, wtop), (0, 165, 255), 1)
        cv2.line(view, (0, wbottom - 1), (2 * w, wbottom - 1), (0, 165, 255), 1)
        wtext = f'width band (narrowest row): {lane_detector.band_min_width(mask[wtop:wbottom])}px'
        cv2.putText(view, wtext, (10, max(20, wtop - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)
        cv2.putText(view, f'Lower {lower.tolist()}  Upper {upper.tolist()}',
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.imshow(WINDOW, view)

        if key == ord('p') and self.preset == 'centroid':
            print(f"\n# bridge_detector.py (grass centroid)\n"
                  f"GRASS_H_MIN, GRASS_H_MAX = {v['LowerH']}, {v['UpperH']}\n"
                  f"GRASS_S_MIN, GRASS_S_MAX = {v['LowerS']}, {v['UpperS']}\n"
                  f"GRASS_V_MIN, GRASS_V_MAX = {v['LowerV']}, {v['UpperV']}\n", flush=True)
        elif key == ord('p'):
            print(f"\nPIXEL_ROW = {v['Row']}\n"
                  f"BAND_HEIGHT = {max(1, v['Band'])}\n"
                  f"WIDTH_ROW = {v['WidthRow']}\n"
                  f"H_MIN, H_MAX = {v['LowerH']}, {v['UpperH']}\n"
                  f"S_MIN, S_MAX = {v['LowerS']}, {v['UpperS']}\n"
                  f"V_MIN, V_MAX = {v['LowerV']}, {v['UpperV']}\n", flush=True)
        elif key == ord('s'):
            os.makedirs(self.save_dir, exist_ok=True)
            path = os.path.join(self.save_dir, f'frame_{time.strftime("%Y%m%d_%H%M%S")}_{int(time.time() * 1000) % 1000:03d}.png')
            cv2.imwrite(path, self.frame)
            self.get_logger().info(f'Saved {path}')


def _centroid_overlay(view, mask, w, top, bottom, label, colour):
    """Grass centroid in rows top..bottom (as bridge_detector does), drawn on both halves."""
    m = mask
    if bridge_detector.OPEN_KERNEL > 1:  # same clean-up as bridge_detector
        k = bridge_detector.OPEN_KERNEL
        m = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    xs = np.nonzero(m[top:bottom])[1]
    cx = int(xs.mean()) if len(xs) >= bridge_detector.MIN_GRASS_PX else None
    for x_off in (0, w):
        cv2.rectangle(view, (x_off, top), (x_off + w - 1, bottom), colour, 2)
        if cx is not None:
            cv2.line(view, (x_off + cx, top - 15), (x_off + cx, bottom + 15), colour, 4)
    return f'{label} {top}-{bottom}: {cx if cx is not None else "none"}'


def main(args=None):
    rclpy.init(args=args)
    node = HSVTuner()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
