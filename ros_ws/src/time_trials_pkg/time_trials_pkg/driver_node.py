#!/usr/bin/env python3
"""Time trials driver: follows the road and starts the score tracker timer."""

import subprocess

import cv2
import rclpy
from cv_bridge import CvBridge, CvBridgeError
from geometry_msgs.msg import Twist
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String

from time_trials_pkg import lane_detector, red_detector
from time_trials_pkg.motion_detector import MotionDetector
from time_trials_pkg.pid import PID

TEAM = 'AlphaWlf'
PASSWORD = 'multi21'
START_TIMER_MSG = f'{TEAM},{PASSWORD},0,nothing'

RESET_ON_START = True  # teleport robot + NPCs back to spawn when the node starts
PRE_RESET_DELAY = 0.5  # s of sending stop before resetting, so it gets through
START_DELAY = 2.0     # s to hold still (after the reset, if any) before driving
LINEAR_SPEED = 0.75    # m/s
STOP_AT_CROSSWALK = True  # set True to stop at the red crosswalk line
STOP_HEIGHT = 183     # stop when the red line is this many px above the image bottom
# safety net: if the line was close (<= PASS_HEIGHT) and then vanishes or jumps up
# by PASS_JUMP within PASS_WINDOW s, we just drove over it -> stop anyway
PASS_HEIGHT = 210
PASS_JUMP = 40
PASS_WINDOW = 1.5

# pedestrian crossing (frame differencing while stopped)
SETTLE_TIME = 0.4     # s to ignore motion after stopping (robot still rocking)
MIN_STILL_FRAMES = 0  # still frames needed before motion counts (camera is 15 fps)
CROSS_DELAY = 0.75     # s to wait after motion is detected before going
CROSS_SPEED = 1.5     # m/s burst used to get across the crosswalk
CROSS_BOOST_TIME = 2  # s to drive at CROSS_SPEED before back to LINEAR_SPEED

# roundabout: only checked after the pedestrian crossing
STOP_AT_ROUNDABOUT = True
ROUNDABOUT_WIDTH = 600   # stop when the road in the width band (lane_detector.WIDTH_ROW)
                         # is at least this wide (px, max 720)
ROUNDABOUT_FRAMES = 8    # consecutive wide frames needed (15 fps), so brief spikes can't trigger

# states
WAITING = 'WAITING'
FOLLOWING = 'FOLLOWING'
STOPPED_AT_CROSSWALK = 'STOPPED_AT_CROSSWALK'  # watching for pedestrian motion
WAITING_TO_CROSS = 'WAITING_TO_CROSS'          # motion seen, waiting CROSS_DELAY
STOPPED_AT_ROUNDABOUT = 'STOPPED_AT_ROUNDABOUT'


class DriverNode(Node):
    def __init__(self):
        super().__init__('driver_node')

        self.bridge = CvBridge()
        self.pid = PID(kp=0.006, ki=0.0, kd=0.0, output_limit=1.4)

        self.cmd_vel_pub = self.create_publisher(Twist, '/cmd_vel', 1)
        self.score_pub = self.create_publisher(String, '/score_tracker', 10)
        self.image_sub = self.create_subscription(
            Image, '/camera/image_raw', self.image_callback, 1)

        self.state = WAITING
        self.prev_time = None

        self.motion = MotionDetector()
        self.crosswalk_done = False  # only stop at the crosswalk once
        self.stop_time = None
        self.still_frames = 0
        self.go_time = None
        self.boost_until = 0.0  # drive at CROSS_SPEED until this time
        self.last_red = None    # (height, time) of the last red line seen
        self.wide_frames = 0    # consecutive frames with the road at least ROUNDABOUT_WIDTH wide

        # startup: hold still -> reset -> hold still START_DELAY -> drive
        self.hold_timer = self.create_timer(0.05, self.hold_still)
        self.start_timer = None
        if RESET_ON_START:
            self.reset_timer = self.create_timer(PRE_RESET_DELAY, self.reset_then_wait)
        else:
            self.start_timer = self.create_timer(START_DELAY, self.start_run)

    def hold_still(self):
        self.cmd_vel_pub.publish(Twist())

    def reset_then_wait(self):
        self.reset_timer.cancel()
        self.cmd_vel_pub.publish(Twist())
        self.reset_sim()
        self.cmd_vel_pub.publish(Twist())
        self.start_timer = self.create_timer(START_DELAY, self.start_run)

    def reset_sim(self):
        """Same as pressing R in Gazebo: the competition's ResetSimPlugin
        teleports every moving model back to its spawn point."""
        try:
            subprocess.run(['gz', 'topic', '-t', '/keyboard/keypress',
                            '-m', 'gz.msgs.Int32', '-p', 'data: 114'],  # 114 = 'r'
                           check=True, timeout=5, capture_output=True)
            self.get_logger().info('Simulation reset')
        except (OSError, subprocess.SubprocessError) as e:
            self.get_logger().warn(f'Could not reset simulation: {e}')

    # ---------- state transitions ----------

    def start_run(self):
        self.start_timer.cancel()
        self.hold_timer.cancel()
        self.score_pub.publish(String(data=START_TIMER_MSG))
        self.get_logger().info('Timer started, following line')
        self.state = FOLLOWING

    def stop_at_crosswalk(self):
        self.cmd_vel_pub.publish(Twist())
        self.state = STOPPED_AT_CROSSWALK
        self.stop_time = self.now()
        self.still_frames = 0
        self.motion.reset()
        self.get_logger().info('Reached crosswalk, stopping and watching for motion')

    def motion_detected(self):
        self.state = WAITING_TO_CROSS
        self.go_time = self.now() + CROSS_DELAY
        self.get_logger().info(f'Pedestrian motion detected, going in {CROSS_DELAY:.1f}s')

    def cross(self):
        self.crosswalk_done = True
        self.state = FOLLOWING
        self.prev_time = None  # don't let the stop time look like one huge PID step
        self.pid.reset()
        self.boost_until = self.now() + CROSS_BOOST_TIME
        try:
            cv2.destroyWindow('motion')
        except cv2.error:
            pass  # window was never opened
        self.get_logger().info('Crossing')

    def now(self):
        return self.get_clock().now().nanoseconds / 1e9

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
            if (STOP_AT_CROSSWALK and not self.crosswalk_done
                    and self.at_crosswalk(image)):
                self.stop_at_crosswalk()
            else:
                self.follow_line(image)
                if (self.roundabout_armed()
                        and self.at_roundabout(lane_detector.road_width(image))):
                    self.stop_at_roundabout()

        elif self.state == STOPPED_AT_CROSSWALK:
            self.cmd_vel_pub.publish(Twist())
            self.watch_for_motion(image)

        elif self.state == STOPPED_AT_ROUNDABOUT:
            self.cmd_vel_pub.publish(Twist())

        elif self.state == WAITING_TO_CROSS:
            self.cmd_vel_pub.publish(Twist())
            if self.now() >= self.go_time:
                self.cross()

    def watch_for_motion(self, image):
        moving, blob_area, view = self.motion.update(image)
        if view is not None:
            cv2.imshow('motion', view)

        if self.now() - self.stop_time < SETTLE_TIME:
            return  # robot still settling; keep updating the previous frame

        self.get_logger().info(f'largest blob: {blob_area}px  still frames: {self.still_frames}',
                               throttle_duration_sec=0.5)
        if not moving:
            self.still_frames += 1
        elif self.still_frames >= MIN_STILL_FRAMES:
            self.motion_detected()
        else:
            self.still_frames = 0  # moving without a still period first: wait it out

    def at_crosswalk(self, image):
        height = red_detector.find_red_line(image)
        now = self.now()

        if self.passed_red_line(height, now):
            self.get_logger().warn('Drove over the red line without catching it, stopping now')
            return True

        if height is None:
            return False
        self.last_red = (height, now)
        self.get_logger().info(f'Red line {height}px above bottom',
                               throttle_duration_sec=0.5)
        return height <= STOP_HEIGHT

    def passed_red_line(self, height, now):
        """True if a close red line just vanished or was replaced by a farther one."""
        if self.last_red is None:
            return False
        last_height, last_time = self.last_red
        if now - last_time > PASS_WINDOW or last_height > PASS_HEIGHT:
            return False
        return height is None or height > last_height + PASS_JUMP

    def roundabout_armed(self):
        # only after the pedestrian (or straight away if the crosswalk stop is off)
        return STOP_AT_ROUNDABOUT and (self.crosswalk_done or not STOP_AT_CROSSWALK)

    def at_roundabout(self, width):
        if width is None:
            return False  # road lost this frame: don't count it either way
        self.wide_frames = self.wide_frames + 1 if width >= ROUNDABOUT_WIDTH else 0
        self.get_logger().info(f'Road width {width}px  wide frames: {self.wide_frames}',
                               throttle_duration_sec=0.5)
        return self.wide_frames >= ROUNDABOUT_FRAMES

    def stop_at_roundabout(self):
        self.cmd_vel_pub.publish(Twist())
        self.state = STOPPED_AT_ROUNDABOUT
        self.get_logger().info('Road widened: reached roundabout, stopping')

    def follow_line(self, image):
        """Steer toward the road centre. Returns the road width, or None if lost."""
        now = self.get_clock().now()
        dt = 0.0 if self.prev_time is None else (now - self.prev_time).nanoseconds / 1e9
        self.prev_time = now

        centre, width = lane_detector.find_road(image)
        if centre is None:
            return None  # road lost: keep the last command, same as before
        error = image.shape[1] // 2 - centre

        move = Twist()
        move.linear.x = CROSS_SPEED if self.now() < self.boost_until else LINEAR_SPEED
        move.angular.z = self.pid.update(error, dt)
        self.cmd_vel_pub.publish(move)
        return width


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
