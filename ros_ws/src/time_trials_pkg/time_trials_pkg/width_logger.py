#!/usr/bin/env python3
"""
Road width logger, for finding a row that detects the roundabout.

Waits until the driver submits clue board 3 on /score_tracker, then records the
road width (same road thresholds and longest-run logic as the driver) on every
row from ROW_MIN to ROW_MAX (counted from the bottom) for every camera frame.
Run it alongside the sim and the driver; stop it with Ctrl+C.

Saves to ~/2026_competition_ws/width_logs/run_<date>_<time>/:
    widths.csv    one line per frame: frame number, time since recording
                  started, snapshot file name, then one width per row
                  (0 = no road on that row)
    frames/       the camera image for every frame, e.g. 0042_t003.21.jpg
                  (frame 42, 3.21 s in) -- matches the CSV line for that frame
    overview_NN.jpg  thumbnail grids of all frames labelled with frame numbers,
                  for finding a moment quickly (made when you stop it)
    heatmap.png   time across, row up, colour = width (made when you stop it)

To browse frames one by one: eog <run folder>/frames/  (arrow keys step
through them; the file name shows the frame number).

Parameters:
    start_location (int, default 3)  clue number that starts the recording
    start_now (bool, default false)  start recording immediately instead
"""

import csv
import os
import time

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge, CvBridgeError
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String

from time_trials_pkg import lane_detector

ROW_MIN = 1
ROW_MAX = 479
THUMB_SIZE = (240, 160)  # overview thumbnail size
THUMBS_PER_ROW = 8
THUMB_ROWS_PER_SHEET = 8
OUT_ROOT = '~/2026_competition_ws/width_logs'


class WidthLogger(Node):
    def __init__(self):
        super().__init__('width_logger')
        self.start_location = self.declare_parameter('start_location', 3).value
        start_now = self.declare_parameter('start_now', False).value

        self.bridge = CvBridge()
        self.rows = list(range(ROW_MIN, ROW_MAX + 1))
        self.recording = False
        self.out_dir = None
        self.csv_file = None
        self.writer = None
        self.t0 = None
        self.frame_count = 0
        self.snapshots = []
        self.times = []
        self.widths = []

        self.create_subscription(String, '/score_tracker', self.score_callback, 10)
        self.create_subscription(Image, '/camera/image_raw', self.image_callback, 1)

        if start_now:
            self.start_recording('start_now parameter')
        else:
            self.get_logger().info(
                f'Waiting for clue {self.start_location} on /score_tracker...')

    def score_callback(self, msg):
        parts = msg.data.split(',')
        if (not self.recording and len(parts) >= 3
                and parts[2].strip() == str(self.start_location)):
            self.start_recording(f'clue {self.start_location} submitted ({parts[3:]})')

    def start_recording(self, reason):
        stamp = time.strftime('%Y%m%d_%H%M%S')
        self.out_dir = os.path.join(os.path.expanduser(OUT_ROOT), f'run_{stamp}')
        os.makedirs(os.path.join(self.out_dir, 'frames'))
        self.csv_file = open(os.path.join(self.out_dir, 'widths.csv'), 'w', newline='')
        self.writer = csv.writer(self.csv_file)
        self.writer.writerow(['frame', 't', 'snapshot'] + [f'row_{r}' for r in self.rows])
        self.t0 = time.monotonic()
        self.recording = True
        self.get_logger().info(f'Recording ({reason}) -> {self.out_dir}')

    def image_callback(self, msg):
        if not self.recording:
            return
        try:
            image = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
        except CvBridgeError as e:
            self.get_logger().error(str(e))
            return

        t = time.monotonic() - self.t0
        h = image.shape[0]
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv,
                           (lane_detector.H_MIN, lane_detector.S_MIN, lane_detector.V_MIN),
                           (lane_detector.H_MAX, lane_detector.S_MAX, lane_detector.V_MAX))

        widths = []
        for r in self.rows:
            run = lane_detector.longest_run(mask[h - r])
            widths.append(0 if run is None else run[1] - run[0] + 1)

        self.frame_count += 1
        name = f'{self.frame_count:04d}_t{t:06.2f}.jpg'
        cv2.imwrite(os.path.join(self.out_dir, 'frames', name), image,
                    [cv2.IMWRITE_JPEG_QUALITY, 90])
        self.writer.writerow([self.frame_count, f'{t:.3f}', name] + widths)
        self.times.append(t)
        self.widths.append(widths)
        self.snapshots.append(name)

    def finish(self):
        if not self.recording:
            self.get_logger().info('Nothing recorded (clue never seen)')
            return
        self.csv_file.close()
        if self.widths:
            self.save_heatmap()
            self.save_overviews()
        self.get_logger().info(f'Saved {len(self.widths)} frames to {self.out_dir}')

    def save_overviews(self):
        """Thumbnail grids of every frame, labelled with frame number and time."""
        per_sheet = THUMBS_PER_ROW * THUMB_ROWS_PER_SHEET
        tw, th = THUMB_SIZE
        for sheet, start in enumerate(range(0, len(self.snapshots), per_sheet), 1):
            names = self.snapshots[start:start + per_sheet]
            grid = np.zeros((th * THUMB_ROWS_PER_SHEET, tw * THUMBS_PER_ROW, 3), np.uint8)
            for i, name in enumerate(names):
                img = cv2.imread(os.path.join(self.out_dir, 'frames', name))
                thumb = cv2.resize(img, THUMB_SIZE)
                label = f'#{name[:4].lstrip("0")}  {name[6:12].lstrip("0") or "0"}s'
                cv2.rectangle(thumb, (0, 0), (tw, 18), (0, 0, 0), -1)
                cv2.putText(thumb, label, (4, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                            (0, 255, 255), 1)
                r, c = divmod(i, THUMBS_PER_ROW)
                grid[r * th:(r + 1) * th, c * tw:(c + 1) * tw] = thumb
            used_rows = (len(names) + THUMBS_PER_ROW - 1) // THUMBS_PER_ROW
            cv2.imwrite(os.path.join(self.out_dir, f'overview_{sheet:02d}.jpg'),
                        grid[:used_rows * th], [cv2.IMWRITE_JPEG_QUALITY, 85])

    def save_heatmap(self):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        data = np.array(self.widths).T  # rows x frames
        fig, ax = plt.subplots(figsize=(14, 6))
        im = ax.imshow(data, aspect='auto', origin='lower', cmap='viridis',
                       vmin=0, vmax=720, interpolation='nearest',
                       extent=[self.times[0], self.times[-1], ROW_MIN, ROW_MAX])
        ax.set_xlabel('time since recording started (s)  -- frame files are named NNNN_tSSS.SS.jpg')
        ax.set_ylabel('row (px from bottom of image)')
        ax.set_title('Road width per row')
        fig.colorbar(im, ax=ax, label='road width (px)')
        fig.tight_layout()
        fig.savefig(os.path.join(self.out_dir, 'heatmap.png'), dpi=110)
        plt.close(fig)


def main(args=None):
    rclpy.init(args=args)
    node = WidthLogger()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.finish()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
