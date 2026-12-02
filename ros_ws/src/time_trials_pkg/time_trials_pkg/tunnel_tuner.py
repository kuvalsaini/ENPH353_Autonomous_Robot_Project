#!/usr/bin/env python3
"""
Tune the tunnel detection (tunnel_detector.py), live from the front camera or on saved frames.

    ros2 run time_trials_pkg tunnel_tuner                 live, front camera
    ros2 run time_trials_pkg tunnel_tuner <image|folder>  saved frames

Runs the same tunnel_detector code the driver uses, with sliders for its settings. The
view shows the camera with the brick tinted red, the rows used for the wall edges (cyan),
the left/right inner wall edges (blue/orange) and the target the driver would steer to
(green), next to the brick mask. The top line says whether this frame counts as "in the
tunnel" (brick on both sides) and the brick pixel counts per side.

Keys (tuner window focused):
    n / space   next frame         b   previous frame      (saved frames)
    s           save the current camera frame to SAVE_DIR  (live)
    p           print the current values, ready to paste into tunnel_detector.py
    q / Esc     quit
"""

import glob
import os
import sys
import time

import cv2
import numpy as np

from time_trials_pkg import tunnel_detector as T
from time_trials_pkg.driver_node import TUNNEL_HALF_WIDTH

WINDOW = 'Tunnel tuner'
SAVE_DIR = '~/2026_competition_ws/nn_training/tunnel_frames'

# (slider label, tunnel_detector setting, slider max, setting -> slider, slider -> setting)
SLIDERS = [
    ('H max (low red)', 'H_MAX_LOW', 179, int, int),
    ('H min (high red)', 'H_MIN_HIGH', 180, int, int),   # 180 = off (no wrap-around range)
    ('S min', 'S_MIN', 255, int, int),
    ('S max', 'S_MAX', 255, int, int),
    ('V min', 'V_MIN', 255, int, int),
    ('V max', 'V_MAX', 255, int, int),
    ('Open', 'OPEN_KERNEL', 21, int, int),
    ('Min side px /100', 'MIN_SIDE_PX', 400, lambda v: int(round(v / 100)), lambda x: x * 100),
    ('Scan top', 'SCAN_TOP', 479, int, int),
    ('Scan bottom', 'SCAN_BOTTOM', 479, int, int),
    ('Min wall run', 'MIN_WALL_RUN', 200, int, int),
    ('Min gap', 'MIN_GAP', 400, int, int),
    ('N rows', 'N_ROWS', 60, int, int),
]


class Tuner:
    def __init__(self):
        self.half = TUNNEL_HALF_WIDTH  # wall-to-centre offset when one wall is seen

    def make_window(self):
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        for label, name, maximum, to_slider, _ in SLIDERS:
            cv2.createTrackbar(label, WINDOW, min(maximum, max(0, to_slider(getattr(T, name)))),
                               maximum, lambda _: None)

    def apply_sliders(self):
        """Write the slider values into tunnel_detector (its functions read them at call time)."""
        for label, name, _, _, from_slider in SLIDERS:
            setattr(T, name, from_slider(cv2.getTrackbarPos(label, WINDOW)))
        T.N_ROWS = max(1, T.N_ROWS)
        T.SCAN_STEP = max(1, T.SCAN_STEP)

    def render(self, image, label):
        self.apply_sliders()
        det = T.detect(image, T.MIN_SIDE_PX)
        left, right = det['left'], det['right']
        if left is not None and right is not None:
            target = (left + right) / 2
            self.half = (right - left) / 2
        elif left is not None:
            target = left + self.half
        elif right is not None:
            target = right - self.half
        else:
            target = None
        view = T.draw_debug(image, det, target)
        mask = cv2.cvtColor(det['mask'], cv2.COLOR_GRAY2BGR)
        cv2.line(mask, (mask.shape[1] // 2, 0), (mask.shape[1] // 2, mask.shape[0] - 1),
                 (0, 255, 255), 1)  # the two halves counted for "brick on both sides"
        out = np.hstack([view, mask])
        lines = [
            f'{label}   {"IN TUNNEL" if det["in_tunnel"] else "not tunnel"}   brick L '
            f'{det["left_px"]}  R {det["right_px"]}  (need {T.MIN_SIDE_PX} each)',
            f'walls {left} {right}   target {None if target is None else round(target)}   '
            f'centre {image.shape[1] // 2}   rows {min(det["rows"]) if det["rows"] else "-"}..'
            f'{max(det["rows"]) if det["rows"] else "-"}',
        ]
        for i, text in enumerate(lines):
            cv2.putText(out, text, (10, 25 + 25 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.imshow(WINDOW, out)

    def print_values(self):
        print('\n# tunnel_detector.py\n' + '\n'.join(
            f'{name} = {getattr(T, name)!r}' for _, name, _, _, _ in SLIDERS) + '\n', flush=True)

    def run_files(self, paths):
        self.make_window()
        i = 0
        while True:
            self.render(cv2.imread(paths[i]), f'{i + 1}/{len(paths)} {os.path.basename(paths[i])}')
            key = cv2.waitKey(50) & 0xFF
            if key in (27, ord('q')):
                break
            if key in (ord('n'), ord(' ')):
                i = min(i + 1, len(paths) - 1)
            elif key == ord('b'):
                i = max(i - 1, 0)
            elif key == ord('p'):
                self.print_values()
        cv2.destroyAllWindows()

    def run_live(self, topic='/camera/image_raw'):
        import rclpy
        from cv_bridge import CvBridge
        from rclpy.node import Node
        from sensor_msgs.msg import Image

        tuner = self

        class LiveTunnelTuner(Node):
            def __init__(self):
                super().__init__('tunnel_tuner')
                self.bridge = CvBridge()
                self.frame = None
                self.create_subscription(Image, topic, self.on_image, 1)
                tuner.make_window()
                self.create_timer(1 / 30, self.update_gui)  # GUI on a timer, never blocks the camera
                self.get_logger().info(f'Live from {topic}: p = print values, s = save frame, Esc = quit')

            def on_image(self, msg):
                self.frame = self.bridge.imgmsg_to_cv2(msg, 'bgr8')

            def update_gui(self):
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord('q')):
                    raise SystemExit
                if self.frame is None:
                    return
                tuner.render(self.frame, 'live')
                if key == ord('p'):
                    tuner.print_values()
                elif key == ord('s'):
                    folder = os.path.expanduser(SAVE_DIR)
                    os.makedirs(folder, exist_ok=True)
                    path = os.path.join(folder, f'tunnel_{time.strftime("%Y%m%d_%H%M%S")}_'
                                                f'{int(time.time() * 1000) % 1000:03d}.png')
                    cv2.imwrite(path, self.frame)
                    self.get_logger().info(f'Saved {path}')

        rclpy.init()
        node = LiveTunnelTuner()
        try:
            rclpy.spin(node)
        except (KeyboardInterrupt, SystemExit):
            pass
        finally:
            cv2.destroyAllWindows()
            node.destroy_node()
            rclpy.try_shutdown()


def load_paths(arg):
    if os.path.isdir(arg):
        paths = sorted(p for ext in ('*.jpg', '*.jpeg', '*.png')
                       for p in glob.glob(os.path.join(arg, ext)))
    else:
        paths = [arg]
    return [p for p in paths if os.path.isfile(p)]


def main():
    args = sys.argv[1:]
    tuner = Tuner()
    if not args or args[0] == '--ros-args':
        tuner.run_live()
        return
    paths = load_paths(args[0])
    if not paths:
        print(f'No images found at {args[0]}')
        sys.exit(1)
    tuner.run_files(paths)


if __name__ == '__main__':
    main()
