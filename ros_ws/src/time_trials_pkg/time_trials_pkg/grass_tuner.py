#!/usr/bin/env python3
"""
Tune off-road (grass) line detection, live from the camera or on saved frames.
Two separate tuners, one colour space each, so HSV and LAB never mix:

    ros2 run time_trials_pkg grass_tuner [image or folder]   HSV  (S max / V min)
    ros2 run time_trials_pkg lab_tuner   [image or folder]   LAB  (chroma max / L min)

With no argument it runs live: lab_tuner from the 130 deg grass camera (it
starts that camera's bridge), grass_tuner from the main camera. Override with
--grass-camera or --main-camera. Both run the same
detect_grass() the driver uses (forced to their colour space), with sliders for
that colour space's thresholds plus the shared clean-up / band / peak settings
and GRASS_HALF_LANE_PX. The debug view shows the near band, left line (blue),
right line (orange), target (green) and half-lane strips, next to the mask with
the column histogram (yellow).

Keys (tuner window focused):
    n / space   next frame         b   previous frame      (saved frames)
    s           save the current camera frame to SAVE_DIR  (live)
    p           print the current values, ready to paste into grass_detector.py
    q / Esc     quit
"""

import glob
import os
import sys

import cv2

from time_trials_pkg import grass_camera
from time_trials_pkg import grass_detector as G
from time_trials_pkg.driver_node import GRASS_HALF_LANE_PX as HALF_LANE_PX
from time_trials_pkg.grass_follower import GrassFollower

SAVE_DIR = '~/2026_competition_ws/nn_training/grass_frames'

# (slider label, setting name, slider max, setting -> slider, slider -> setting)
HSV_SLIDERS = [
    ('S max', 'S_MAX', 255, int, int),
    ('V min', 'V_MIN', 255, int, int),
]
LAB_SLIDERS = [
    ('LAB chroma max', 'LAB_CHROMA_MAX', 100, int, int),
    ('LAB L min', 'LAB_L_MIN', 255, int, int),
]
COMMON_SLIDERS = [
    ('Blur', 'BLUR_KERNEL', 31, int, int),
    ('Median', 'MEDIAN_KERNEL', 31, int, int),
    ('Morph', 'MORPH_KERNEL', 21, int, int),
    ('Min area', 'MIN_CONTOUR_AREA', 5000, int, int),
    ('Auto area', 'ADAPTIVE_MIN_AREA', 1, int, bool),
    ('Aspect x10', 'MIN_LINE_ASPECT', 200, lambda f: int(round(f * 10)), lambda x: x / 10),
    ('Smooth on', 'SMOOTH_FILTER', 1, int, bool),
    ('Smooth win', 'SMOOTH_WINDOW', 31, int, int),
    ('Std max x10', 'SMOOTH_STD_MAX', 200, lambda f: int(round(f * 10)), lambda x: x / 10),
    ('Track', 'TRACK_LINES', 1, int, bool),
    ('Track win', 'TRACK_WINDOW', 200, int, int),
    ('Track lost', 'TRACK_LOST_FRAMES', 20, int, int),
    ('Width tol %', 'TRACK_WIDTH_TOLERANCE', 100, lambda f: int(round(f * 100)), lambda x: x / 100),
    ('Row', 'GRASS_ROW', 479, int, int),
    ('Band', 'GRASS_BAND_HEIGHT', 200, int, int),
    ('Hist smooth', 'HIST_SMOOTH', 60, int, int),
    ('Peak %', 'PEAK_MIN_FRACTION', 100, lambda f: int(round(f * 100)), lambda x: x / 100),
    ('Peak sep', 'PEAK_MIN_SEPARATION', 400, int, int),
]
HALF_LANE_SLIDER = 'Half lane'  # GRASS_HALF_LANE_PX in driver_node.py (target with one line)

# profile: window title, mask mode it forces, its own threshold sliders, live camera by default
PROFILES = {
    'hsv': ('Grass tuner (HSV)', 0, HSV_SLIDERS, 'main'),
    'lab': ('Grass tuner (LAB)', 2, LAB_SLIDERS, 'grass'),
}


class Tuner:
    def __init__(self, profile):
        self.window, self.mask_mode, own, self.default_camera = PROFILES[profile]
        self.sliders = own + COMMON_SLIDERS
        self.detector = G.GrassDetector()  # remembers lines between frames (tracking)

    def make_window(self):
        cv2.namedWindow(self.window, cv2.WINDOW_NORMAL)
        defaults = G.settings()
        for label, name, maximum, to_slider, _ in self.sliders:
            cv2.createTrackbar(label, self.window, min(maximum, max(0, to_slider(defaults[name]))),
                               maximum, lambda _: None)
        cv2.createTrackbar(HALF_LANE_SLIDER, self.window, HALF_LANE_PX, 400, lambda _: None)

    def read_sliders(self):
        """@return (detector overrides, half lane px)"""
        overrides = {name.lower(): from_slider(cv2.getTrackbarPos(label, self.window))
                     for label, name, _, _, from_slider in self.sliders}
        overrides['mask_mode'] = self.mask_mode
        return overrides, cv2.getTrackbarPos(HALF_LANE_SLIDER, self.window)

    def render(self, image, label):
        """Run detect_grass with the slider values and show the debug view."""
        overrides, half_lane = self.read_sliders()
        det = self.detector.detect(image, **overrides)  # Min area = start/max when Auto area is on
        target, width = GrassFollower(half_lane, alpha=1.0).update(det['left'], det['right'])
        view = G.draw_debug(image, det, target, half_lane)
        text = (f'{label}   left {det["left"]}  right {det["right"]}  width {width}  '
                f'half lane {half_lane}' + (f' (measured {width / 2:.0f})' if width else '')
                + f'  target {target}  area {det["min_area"]}'
                + '  ' + ' '.join(f'{side}:{"tracked" if det["tracked"][side] else "search"}'
                                  for side in ('left', 'right') if det[side] is not None)
                + (f'  (rejected {det["rejected"]}: wrong lane width)' if det.get('rejected') else ''))
        cv2.putText(view, text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.imshow(self.window, view)
        return overrides, half_lane

    def print_values(self, values):
        overrides, half_lane = values
        cfg = G.settings(**overrides)
        lines = [f'MASK_MODE = {self.mask_mode}'] + [
            f'{name} = {cfg[name]!r}' for _, name, _, _, _ in self.sliders]
        print('\n# grass_detector.py\n' + '\n'.join(lines) +
              f'\n# driver_node.py\nGRASS_HALF_LANE_PX = {half_lane}\n', flush=True)

    def run_files(self, paths):
        self.make_window()
        i = 0
        while True:
            values = self.render(cv2.imread(paths[i]),
                                 f'{i + 1}/{len(paths)} {os.path.basename(paths[i])}')
            key = cv2.waitKey(50) & 0xFF
            if key in (27, ord('q')):
                break
            if key in (ord('n'), ord(' ')):
                i = min(i + 1, len(paths) - 1)
            elif key == ord('b'):
                i = max(i - 1, 0)
            elif key == ord('p'):
                self.print_values(values)
        cv2.destroyAllWindows()

    def run_live(self, topic='/camera/image_raw'):
        import time

        import rclpy
        from cv_bridge import CvBridge
        from rclpy.node import Node
        from sensor_msgs.msg import Image

        tuner = self

        class LiveGrassTuner(Node):
            def __init__(self):
                super().__init__('grass_tuner')
                self.bridge = CvBridge()
                self.frame = None
                self.create_subscription(Image, topic, self.on_image, 1)
                tuner.make_window()
                self.create_timer(1 / 30, self.update_gui)  # GUI on a timer, never blocks the camera
                self.get_logger().info(f'Live from {topic}: p = print values, s = save frame, '
                                       f'Esc = quit')

            def on_image(self, msg):
                self.frame = self.bridge.imgmsg_to_cv2(msg, 'bgr8')

            def update_gui(self):
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord('q')):
                    raise SystemExit
                if self.frame is None:
                    return
                values = tuner.render(self.frame, 'live')
                if key == ord('p'):
                    tuner.print_values(values)
                elif key == ord('s'):
                    folder = os.path.expanduser(SAVE_DIR)
                    os.makedirs(folder, exist_ok=True)
                    path = os.path.join(folder, f'grass_{time.strftime("%Y%m%d_%H%M%S")}_'
                                                f'{int(time.time() * 1000) % 1000:03d}.png')
                    cv2.imwrite(path, self.frame)
                    self.get_logger().info(f'Saved {path}')

        rclpy.init()
        node = LiveGrassTuner()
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


def run(profile):
    tuner = Tuner(profile)
    flags = ('--grass-camera', '--main-camera')
    args = [a for a in sys.argv[1:] if a not in flags]
    if not args or args[0] == '--ros-args':
        camera = tuner.default_camera
        if '--grass-camera' in sys.argv:
            camera = 'grass'
        elif '--main-camera' in sys.argv:
            camera = 'main'
        if camera == 'grass':
            bridge = grass_camera.start_bridge()
            try:
                tuner.run_live(grass_camera.TOPIC)
            finally:
                grass_camera.stop_bridge(bridge)
        else:
            tuner.run_live()
        return
    paths = load_paths(args[0])
    if not paths:
        print(f'No images found at {args[0]}')
        sys.exit(1)
    tuner.run_files(paths)


def main():
    run('hsv')


def main_lab():
    run('lab')


if __name__ == '__main__':
    main()
