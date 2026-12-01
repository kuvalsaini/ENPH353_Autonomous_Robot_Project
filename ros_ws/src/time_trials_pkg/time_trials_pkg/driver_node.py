#!/usr/bin/env python3
"""Time trials driver: follows the road and starts the score tracker timer."""

import subprocess

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge, CvBridgeError
from geometry_msgs.msg import Twist
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String

from time_trials_pkg import lane_detector, red_detector
from time_trials_pkg.clue_tracker import ClueTracker
from time_trials_pkg.motion_detector import MotionDetector
from time_trials_pkg.pid import PID

TEAM = 'AlphaWlf'
PASSWORD = 'multi21'
START_TIMER_MSG = f'{TEAM},{PASSWORD},0,nothing'

READ_CLUES = True      # read clue boards with the CNNs and submit them to the score tracker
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

# roundabout: stop when the road is at least ROUNDABOUT_WIDTH px wide on every row
# of the width band (lane_detector.WIDTH_ROW / WIDTH_BAND_HEIGHT, rows 229-236).
# Only checked after ROUNDABOUT_AFTER_CLUE is submitted.
STOP_AT_ROUNDABOUT = True
ROUNDABOUT_AFTER_CLUE = 3
ROUNDABOUT_WIDTH = 650
ROUNDABOUT_FRAMES = 1    # consecutive wide frames needed (the wide moment is only ~2-4 frames)
# at the roundabout stop: frame differencing (like the pedestrian) to see if the
# truck is close. A moving blob at least TRUCK_CLOSE_AREA px = truck close.
TRUCK_CLOSE_AREA = 1500  # px, moving blob size that counts as the truck being close
TRUCK_CLEAR_TIME = 1.0   # s with no close truck needed before going, once it has been seen close
                         # (if it's never seen close, go right after SETTLE_TIME)
ROUNDABOUT_MAX_WAIT = 15.0  # s, go anyway after this long so it can't wait forever
KEEP_LEFT_TIME = 3.0     # s to steer along the road's left edge after leaving the stop
KEEP_LEFT_OFFSET = 150   # px right of the road's left edge to aim for while keeping left

# states
WAITING = 'WAITING'
FOLLOWING = 'FOLLOWING'
STOPPED_AT_CROSSWALK = 'STOPPED_AT_CROSSWALK'  # watching for pedestrian motion
WAITING_TO_CROSS = 'WAITING_TO_CROSS'          # motion seen, waiting CROSS_DELAY
STOPPED_AT_ROUNDABOUT = 'STOPPED_AT_ROUNDABOUT'
KEEPING_LEFT = 'KEEPING_LEFT'                  # leaving the roundabout stop, biased left


class DriverNode(Node):
    def __init__(self):
        super().__init__('driver_node')

        self.bridge = CvBridge()
        self.clues = self.load_clue_reader() if READ_CLUES else None
        self.pid = PID(kp=0.006, ki=0.0, kd=0.0, output_limit=1.4)

        self.cmd_vel_pub = self.create_publisher(Twist, '/cmd_vel', 1)
        self.score_pub = self.create_publisher(String, '/score_tracker', 10)
        self.image_sub = self.create_subscription(
            Image, '/camera/image_raw', self.image_callback, 1)

        self.state = WAITING
        self.prev_time = None

        self.motion = MotionDetector()
        self.truck_motion = MotionDetector(min_blob_area=TRUCK_CLOSE_AREA)
        self.truck_clear_since = None  # when the truck was last seen close (None = not clear yet)
        self.truck_seen = False  # truck seen close since stopping at the roundabout
        self.crosswalk_done = False  # only stop at the crosswalk once
        self.stop_time = None
        self.still_frames = 0
        self.go_time = None
        self.boost_until = 0.0  # drive at CROSS_SPEED until this time
        self.last_red = None    # (height, time) of the last red line seen
        self.wide_frames = 0    # consecutive frames with the width band at least ROUNDABOUT_WIDTH
        self.roundabout_done = False  # only stop at the roundabout once
        self.roundabout_stop_time = None
        self.keep_left_until = None
        self.roundabout_clue_seen = False  # ROUNDABOUT_AFTER_CLUE has been submitted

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

    def load_clue_reader(self):
        """Load the clue CNNs (takes a few seconds). Returns None if that fails,
        so the robot still drives without clue reading."""
        try:
            from time_trials_pkg.clue_reader import Reader
            self.get_logger().info('Loading clue reader models...')
            reader = Reader()
            reader.read(np.zeros((400, 600, 3), np.uint8))  # warm-up: the first read is slow
            tracker = ClueTracker(reader)
            self.get_logger().info('Clue reader ready')
            return tracker
        except Exception as e:  # e.g. TensorFlow not installed, models missing
            self.get_logger().error(f'Clue reading disabled: {e}')
            return None

    def read_clues(self, image):
        try:
            submissions = self.clues.update(image, self.now())
        except Exception as e:  # never let a bad read crash the driver mid-run
            self.get_logger().error(f'Clue read failed: {e}', throttle_duration_sec=2.0)
            return
        for location, text in submissions:
            self.score_pub.publish(String(data=f'{TEAM},{PASSWORD},{location},{text}'))
            self.get_logger().info(f'Submitted clue {location}: {text}')
            if location == ROUNDABOUT_AFTER_CLUE and not self.roundabout_clue_seen:
                self.roundabout_clue_seen = True
                self.get_logger().info('Now watching for the roundabout')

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

        if self.clues is not None and self.state != WAITING:
            self.read_clues(image)

        if self.state == FOLLOWING:
            if (STOP_AT_CROSSWALK and not self.crosswalk_done
                    and self.at_crosswalk(image)):
                self.stop_at_crosswalk()
            else:
                self.follow_line(image)
                if self.roundabout_armed() and self.at_roundabout(image):
                    self.stop_at_roundabout()

        elif self.state == STOPPED_AT_CROSSWALK:
            self.cmd_vel_pub.publish(Twist())
            self.watch_for_motion(image)

        elif self.state == STOPPED_AT_ROUNDABOUT:
            self.cmd_vel_pub.publish(Twist())
            self.watch_for_truck(image)

        elif self.state == KEEPING_LEFT:
            if self.now() >= self.keep_left_until:
                self.state = FOLLOWING
                self.get_logger().info('Done keeping left, back to normal following')
                self.follow_line(image)
            else:
                self.follow_line(image, keep_left=True)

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
        return STOP_AT_ROUNDABOUT and self.roundabout_clue_seen and not self.roundabout_done

    def at_roundabout(self, image):
        width = lane_detector.min_road_width(image)
        self.wide_frames = self.wide_frames + 1 if width >= ROUNDABOUT_WIDTH else 0
        self.get_logger().info(f'Width band {width}px  wide frames: {self.wide_frames}',
                               throttle_duration_sec=0.5)
        return self.wide_frames >= ROUNDABOUT_FRAMES

    def stop_at_roundabout(self):
        self.cmd_vel_pub.publish(Twist())
        self.state = STOPPED_AT_ROUNDABOUT
        self.roundabout_done = True
        self.roundabout_stop_time = self.now()
        self.truck_motion.reset()
        self.truck_clear_since = None
        self.truck_seen = False
        self.get_logger().info('Road widened: reached roundabout, stopping')

    def watch_for_truck(self, image):
        moving, blob_area, view = self.truck_motion.update(image)
        if view is not None:
            cv2.imshow('motion', view)

        now = self.now()
        waited = now - self.roundabout_stop_time
        if waited < SETTLE_TIME:
            return  # robot still settling; keep updating the previous frame

        if moving:
            self.truck_seen = True
            self.truck_clear_since = None  # truck close: start the clear timer over
        elif not self.truck_seen:
            self.get_logger().info(f'No truck in sight (largest blob {blob_area}px), going')
            self.start_keep_left()
            return
        elif self.truck_clear_since is None:
            self.truck_clear_since = now
        clear_for = 0.0 if self.truck_clear_since is None else now - self.truck_clear_since
        self.get_logger().info(f'Truck check: largest blob {blob_area}px  clear for {clear_for:.1f}s',
                               throttle_duration_sec=0.5)

        if clear_for >= TRUCK_CLEAR_TIME:
            self.get_logger().info('Truck is far away, going')
            self.start_keep_left()
        elif waited >= ROUNDABOUT_MAX_WAIT:
            self.get_logger().warn(f'Waited {ROUNDABOUT_MAX_WAIT:.0f}s at the roundabout, going anyway')
            self.start_keep_left()

    def start_keep_left(self):
        self.state = KEEPING_LEFT
        self.keep_left_until = self.now() + KEEP_LEFT_TIME
        self.prev_time = None  # don't let the stop look like one huge PID step
        self.pid.reset()
        try:
            cv2.destroyWindow('motion')
        except cv2.error:
            pass
        self.get_logger().info(f'Leaving roundabout stop, keeping left for {KEEP_LEFT_TIME:.1f}s')

    def follow_line(self, image, keep_left=False):
        """Steer toward the road centre (or, with keep_left, toward a point
        KEEP_LEFT_OFFSET px in from the road's left edge). Returns the road
        width, or None if lost."""
        now = self.get_clock().now()
        dt = 0.0 if self.prev_time is None else (now - self.prev_time).nanoseconds / 1e9
        self.prev_time = now

        centre, width = lane_detector.find_road(image)
        if centre is None:
            return None  # road lost: keep the last command, same as before
        target = centre
        if keep_left:
            target = lane_detector.find_left_edge(image) + KEEP_LEFT_OFFSET
        error = image.shape[1] // 2 - target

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
