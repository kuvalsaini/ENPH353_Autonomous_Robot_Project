#!/usr/bin/env python3
"""Time trials driver: follows the blue line and talks to the score tracker."""

import cv2
import rclpy
from cv_bridge import CvBridge, CvBridgeError
from geometry_msgs.msg import Twist
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String

from time_trials_pkg import lane_detector
from time_trials_pkg.pid import PID

TEAM = 'AlphaWlf'
PASSWORD = 'multi21'
START_TIMER_MSG = f'{TEAM},{PASSWORD},0,nothing'
STOP_TIMER_MSG = f'{TEAM},{PASSWORD},-1,nothing'

START_DELAY = 2.0     # s to wait before starting, so publishers connect
RUN_DURATION = 30.0   # s of line following before stopping the timer
LINEAR_SPEED = 0.5    # m/s

# states
WAITING = 'WAITING'
FOLLOWING = 'FOLLOWING'
DONE = 'DONE'


class DriverNode(Node):
    def __init__(self):
        super().__init__('driver_node')

        self.bridge = CvBridge()
        self.pid = PID(kp=0.003, ki=0.0, kd=0.0, output_limit=1.4)

        self.cmd_vel_pub = self.create_publisher(Twist, '/cmd_vel', 1)
        self.score_pub = self.create_publisher(String, '/score_tracker', 10)
        self.image_sub = self.create_subscription(
            Image, '/camera/image_raw', self.image_callback, 1)

        self.state = WAITING
        self.prev_time = None
        self.start_timer = self.create_timer(START_DELAY, self.start_run)
        self.stop_timer = None

    # ---------- state transitions ----------

    def start_run(self):
        self.start_timer.cancel()
        self.score_pub.publish(String(data=START_TIMER_MSG))
        self.get_logger().info('Timer started, following line')
        self.state = FOLLOWING
        self.stop_timer = self.create_timer(RUN_DURATION, self.end_run)

    def end_run(self):
        self.stop_timer.cancel()
        self.state = DONE
        self.cmd_vel_pub.publish(Twist())  # stop the robot
        self.score_pub.publish(String(data=STOP_TIMER_MSG))
        self.get_logger().info('Timer stopped, robot stopped')

    # ---------- camera ----------

    def image_callback(self, msg):
        try:
            image = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
        except CvBridgeError as e:
            self.get_logger().error(str(e))
            return

        cv2.imshow('raw-image', image)
        cv2.waitKey(1)

        if self.state == FOLLOWING:
            self.follow_line(image)

    def follow_line(self, image):
        now = self.get_clock().now()
        dt = 0.0 if self.prev_time is None else (now - self.prev_time).nanoseconds / 1e9
        self.prev_time = now

        error = lane_detector.compute_error(image)
        if error is None:
            return  # line lost: keep the last command, same as before

        move = Twist()
        move.linear.x = LINEAR_SPEED
        move.angular.z = self.pid.update(error, dt)
        self.cmd_vel_pub.publish(move)


def main(args=None):
    rclpy.init(args=args)
    node = DriverNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.cmd_vel_pub.publish(Twist())
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
