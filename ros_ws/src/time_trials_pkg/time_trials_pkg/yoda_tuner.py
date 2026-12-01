#!/usr/bin/env python3
"""
Live tuner for the Baby Yoda colour detector (yoda_detector.py).

Shows the camera frame with coat pixels (brown) and skin pixels (green) painted
over it and the best Yoda candidate boxed: red = counts as Yoda, yellow = not
enough. Park the robot at the second purple line and tune until Yoda is boxed
red when it's there and nothing is boxed red when it isn't.

Keys (with the tuner window focused):
    p    print the current values, ready to paste into yoda_detector.py
    Esc  quit
"""

import cv2
import rclpy
from cv_bridge import CvBridge, CvBridgeError
from rclpy.node import Node
from sensor_msgs.msg import Image

from time_trials_pkg import yoda_detector as yd
from time_trials_pkg.line_detector import LineColor

WINDOW = 'Yoda Tuner'
TOPIC = '/camera/image_raw'

# (name, max, initial) -- OpenCV hue only goes to 179
SLIDERS = [
    ('CoatHmin', 179, yd.COAT.h_min), ('CoatHmax', 179, yd.COAT.h_max),
    ('CoatSmin', 255, yd.COAT.s_min), ('CoatSmax', 255, yd.COAT.s_max),
    ('CoatVmin', 255, yd.COAT.v_min), ('CoatVmax', 255, yd.COAT.v_max),
    ('SkinHmin', 179, yd.SKIN.h_min), ('SkinHmax', 179, yd.SKIN.h_max),
    ('SkinSmin', 255, yd.SKIN.s_min), ('SkinSmax', 255, yd.SKIN.s_max),
    ('SkinVmin', 255, yd.SKIN.v_min), ('SkinVmax', 255, yd.SKIN.v_max),
    ('CoatArea/10', 1000, yd.COAT_MIN_AREA // 10),
    ('SkinArea/10', 1000, yd.SKIN_MIN_AREA // 10),
    ('RequireSkin', 1, int(yd.REQUIRE_SKIN)),
]


class YodaTuner(Node):
    def __init__(self):
        super().__init__('yoda_tuner')
        self.bridge = CvBridge()
        self.frame = None
        self.create_subscription(Image, TOPIC, self.image_callback, 1)

        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        for name, maximum, initial in SLIDERS:
            cv2.createTrackbar(name, WINDOW, initial, maximum, lambda _: None)
        self.create_timer(1 / 30, self.update_gui)  # GUI on a timer so it never blocks the camera
        self.get_logger().info('Keys: p = print values, Esc = quit')

    def image_callback(self, msg):
        try:
            self.frame = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
        except CvBridgeError as e:
            self.get_logger().error(str(e))

    def update_gui(self):
        key = cv2.waitKey(1) & 0xFF
        if key == 27:  # Esc
            raise SystemExit
        if self.frame is None:
            return

        v = {name: cv2.getTrackbarPos(name, WINDOW) for name, _, _ in SLIDERS}
        coat = LineColor('coat', v['CoatHmin'], v['CoatHmax'], v['CoatSmin'],
                         v['CoatSmax'], v['CoatVmin'], v['CoatVmax'])
        skin = LineColor('skin', v['SkinHmin'], v['SkinHmax'], v['SkinSmin'],
                         v['SkinSmax'], v['SkinVmin'], v['SkinVmax'])
        detector = yd.YodaDetector(coat, skin, v['CoatArea/10'] * 10, v['SkinArea/10'] * 10,
                                   bool(v['RequireSkin']))
        found, coat_area, skin_area, view = detector.detect(self.frame)
        cv2.putText(view, f'{"YODA" if found else "no yoda"}  coat {coat_area}px  skin {skin_area}px',
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (0, 0, 255) if found else (0, 255, 255), 2)
        cv2.imshow(WINDOW, view)

        if key == ord('p'):
            print(f"\nCOAT = LineColor('coat', {v['CoatHmin']}, {v['CoatHmax']}, {v['CoatSmin']}, "
                  f"{v['CoatSmax']}, {v['CoatVmin']}, {v['CoatVmax']})\n"
                  f"SKIN = LineColor('skin', {v['SkinHmin']}, {v['SkinHmax']}, {v['SkinSmin']}, "
                  f"{v['SkinSmax']}, {v['SkinVmin']}, {v['SkinVmax']})\n"
                  f"COAT_MIN_AREA = {v['CoatArea/10'] * 10}\n"
                  f"SKIN_MIN_AREA = {v['SkinArea/10'] * 10}\n"
                  f"REQUIRE_SKIN = {bool(v['RequireSkin'])}\n", flush=True)


def main(args=None):
    rclpy.init(args=args)
    node = YodaTuner()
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
