#!/usr/bin/env python3
"""Time trials driver: follows the road and starts the score tracker timer."""

import math
import subprocess

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge, CvBridgeError
from geometry_msgs.msg import Twist
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String

from time_trials_pkg import (grass_camera, grass_detector, grass_follower, lane_detector,
                             bridge_detector, line_detector, yoda_detector)
from time_trials_pkg.clue_tracker import ClueTracker
from time_trials_pkg.motion_detector import MotionDetector
from time_trials_pkg.pid import PID

TEAM = 'AlphaWlf'
PASSWORD = 'multi21'
START_TIMER_MSG = f'{TEAM},{PASSWORD},0,nothing'

READ_CLUES = True      # read clue boards with the CNNs and submit them to the score tracker
SIDE_CAMERA_CLUES = True  # also read clue boards from the side cameras: the right one on the
                          # road, then the left one in the grass section (only one is on at a time)
SHOW_SIDE_CAMERA = True   # show the side camera that's on in its own window
# which camera reads each clue board (location number -> 'front' / 'right' / 'left').
# A camera ignores boards assigned to another camera. Boards not listed here can be
# read by any camera. (The left camera is only on in the grass section.)
CLUE_CAMERAS = {1: 'front', 2: 'right', 3: 'front', 4: 'right', 5: 'left', 6: 'front'}
START_STATE = 'GRASS'  # 'FOLLOWING' = full run from the normal start (with sim reset),
                       # 'GRASS' = teleport to GRASS_SPAWN and start in grass mode,
                       # 'PURPLE2' = teleport to PURPLE_2_SPAWN, stopped at the second purple
                       # line waiting for Yoda (then the preset path).
                       # 'BRIDGE' = teleport to BRIDGE_SPAWN, start in grass mode already
                       # watching for the bridge (no need to read clue 5 first).
                       # Override per run with: --ros-args -p start_state:=FOLLOWING
GRASS_SPAWN = (-0.83, -0.47, 3.1416)  # x, y, yaw: just past the purple line, facing along the grass lane
BRIDGE_SPAWN = None  # x, y, yaw: just before the bridge, facing onto it (measured from a real pose)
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
# purple line: same detector and trigger values as the red line (line_detector.PURPLE).
# Only watched for after the roundabout turn (while keeping left); stop when reached.
STOP_AT_PURPLE_LINE = True
PURPLE_STOP_HEIGHT = 57   # stop when the purple line is this many px above the image bottom
                          # (smaller = closer; 183 ~31 cm, 120 ~20 cm, 60 ~15 cm, 0 ~12 cm)

# off-road (grass): after stopping at the purple line, follow the two pale lines.
# Detection settings live in grass_detector.py (tune with the grass_tuner script).
ENTER_GRASS_AFTER_PURPLE = True
USE_GRASS_CAMERA = True    # in GRASS mode, use the 130 deg grass camera instead of the main one
GRASS_CAMERA_TIMEOUT = 1.0  # s without grass camera frames before falling back to the main camera
GRASS_CAMERA_STARTUP = 3.0  # s to wait for the first grass camera frame (bridge starting up)
GRASS_AFTER_PURPLE_DELAY = 0.5  # s stopped at the purple line before starting GRASS mode
# bridge: in GRASS mode, once the front camera sees water on both sides, switch to BRIDGE
# mode: steer to the centroid of the grass (the bridge strip) instead of the two lines.
# Back to GRASS once the water is gone. Detection / centroid settings in bridge_detector.py
FOLLOW_BRIDGE = True
BRIDGE_FRAMES = 2          # consecutive front camera frames with water on both sides to start
BRIDGE_EXIT_FRAMES = 10    # consecutive frames with a side out of water to end (~0.7 s)
BRIDGE_EXIT_SIDE_PX = 500  # a side "has no water" below this many water px (bridge_detector)
BRIDGE_AFTER_CLUE = 5      # only look for water once this clue has been submitted
BRIDGE_KP = 0.006          # rad/s per px between the grass centroid and the image centre
BRIDGE_SPEED = 0.5       # m/s on the bridge (separate from GRASS_SPEED)
AFTER_BRIDGE_KP = 0.0075     # grass line following after the bridge (instead of grass_kp)
AFTER_BRIDGE_SPEED = 0.65    # m/s, grass line following after the bridge (instead of grass_speed)
GRASS_KP = 0.0075       # defaults for the grass_kp / grass_kd / grass_speed ROS parameters
GRASS_KD = 0.0
GRASS_SPEED = 0.75
GRASS_MODE = grass_follower.CENTER  # or LEFT_LINE / RIGHT_LINE to take a branch
GRASS_HALF_LANE_PX = 120  # offset from a single visible line to the lane centre (check the
                          # "Grass lane width" log: this should be about half of it)
GRASS_EMA_ALPHA = 0.5     # smoothing of line positions (1 = none)
GRASS_LOST_ROTATE_AFTER = 1.0  # s of keeping the last steer before rotating to search
GRASS_LOST_SPEED_FACTOR = 0.5  # speed fraction while the lines are lost
GRASS_SEARCH_TURN = 0.4        # rad/s, in-place rotation toward the last seen line

# second purple line (end of the grass lines): stop, wait for Baby Yoda to come past and
# leave again, then go. Watched for on the main camera, with the same trigger as the first.
# Yoda colour settings live in yoda_detector.py (tune with the yoda_tuner script).
STOP_AT_PURPLE_2 = True
WAIT_FOR_YODA = True      # False: just stay stopped at the second purple line (Yoda part not
                          # used yet). True: wait for Yoda, then play PRESET_PATH
PURPLE_2_STOP_HEIGHT = PURPLE_STOP_HEIGHT
PURPLE_2_ARM_FRAMES = 15  # frames in GRASS with no purple in view before watching for the
                          # second line (so the first one, still in view at the start, is ignored)
YODA_CONFIRM_FRAMES = 3   # consecutive frames Yoda must be seen in for it to count as arrived
YODA_GONE_FRAMES = 5      # then consecutive frames without Yoda for it to count as gone
YODA_GO_DELAY = 0.0       # s to wait after Yoda has gone before going
YODA_MAX_WAIT = 30.0      # s, go anyway after this long so it can't wait forever

# off-road preset path, played after Yoda. Recorded by driving it by hand with teleop from
# PURPLE_2_SPAWN; each step is one held teleop command. Grass lines are looked for (on the
# grass camera) from step PATH_LINES_FROM_STEP on; once both are seen, it goes back to GRASS
# mode. If the path ends without them, it goes back to GRASS mode anyway (which searches).
PURPLE_2_SPAWN = (3.70, -0.45, 0.0)  # x, y, yaw for start_state:=PURPLE2 (where the path was recorded from)
PRESET_PATH = [  # (linear m/s, angular rad/s, seconds)
    (0.0, 1.0, 0.52),   # odom: +0.00 m, +28 deg
    (0.5, 0.0, 6.39),   # odom: +3.19 m, +1 deg
    (0.0, 1.0, 0.48),   # odom: +0.00 m, +27 deg
    (0.5, 0.0, 2.56),   # odom: +1.27 m, +1 deg
    (0.0, 1.0, 0.78),   # odom: +0.01 m, +44 deg
    (0.5, 0.0, 4.71),   # odom: +2.35 m, +0 deg
    (0.0, -1.0, 0.29),  # odom: +0.01 m, -15 deg
    (0.5, 0.0, 2.90),   # odom: +1.44 m, -1 deg
    (0.0, 1.0, 1.18),   # odom: +0.01 m, +66 deg
]
PATH_LINES_FROM_STEP = 9  # 1-based step to start looking for the grass lines (9 = the final turn;
                          # earlier steps pass other grass lanes that must not count)
PATH_LINES_FRAMES = 3     # consecutive frames with both grass lines before switching to GRASS
PATH_RATE = 50            # Hz, how often the path player updates the command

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
ROUNDABOUT_STRAIGHT_FRAMES = 5  # frames of normal (centre) following after the truck check,
                                # before the left bias starts
KEEP_LEFT_TIME = 2.0     # s, the most it will keep left after leaving the stop
KEEP_LEFT_MIN_TIME = 0.5  # s, keep left at least this long before checking if it's lined up
KEEP_LEFT_DONE_EDGE = 10  # px, road's left edge this far into the image = lined up with the left branch
KEEP_LEFT_MAX_TURN = 0.7  # rad/s, turn limit while keeping left (sharper cuts onto the grass)
KEEP_LEFT_OFFSET = 190   # px right of the road's left edge to aim for during the left turn
KEEP_LEFT_AFTER_FRACTION = 0.43  # after the turn (rest of the run): aim this fraction of the
                                 # road's width in from its left edge (0.5 = centre)

# states
WAITING = 'WAITING'
FOLLOWING = 'FOLLOWING'
STOPPED_AT_CROSSWALK = 'STOPPED_AT_CROSSWALK'  # watching for pedestrian motion
WAITING_TO_CROSS = 'WAITING_TO_CROSS'          # motion seen, waiting CROSS_DELAY
STOPPED_AT_ROUNDABOUT = 'STOPPED_AT_ROUNDABOUT'
STOPPED_AT_PURPLE = 'STOPPED_AT_PURPLE'
GRASS = 'GRASS'                                # off-road: follow the two pale lines
STOPPED_AT_PURPLE_2 = 'STOPPED_AT_PURPLE_2'    # end of the grass lines: waiting for Yoda
OFFROAD = 'OFFROAD'                            # after Yoda: playing PRESET_PATH
PURPLE_2_START = 'PURPLE2'                     # start_state only: start at the second purple line
BRIDGE_START = 'BRIDGE'                        # start_state only: start just before the bridge
BRIDGE = 'BRIDGE'                              # on the bridge: follow the grass centroid
LEAVING_STOP = 'LEAVING_STOP'                  # truck clear: a few frames of normal following
KEEPING_LEFT = 'KEEPING_LEFT'                  # then the left turn


def clue_locations_for(camera):
    """Clue locations (1-8) the given camera may read, from CLUE_CAMERAS."""
    return {loc for loc in range(1, 9) if CLUE_CAMERAS.get(loc, camera) == camera}


class DriverNode(Node):
    def __init__(self):
        super().__init__('driver_node')

        self.bridge = CvBridge()
        self.clues = self.load_clue_reader() if READ_CLUES else None
        # one tracker per side camera, sharing the CNNs and the readings so far
        self.side_clues = {}
        if self.clues is not None and SIDE_CAMERA_CLUES:
            self.side_clues = {side: ClueTracker(self.clues.reader, share_with=self.clues,
                                                 allowed=clue_locations_for(side))
                               for side in ('right', 'left')}
        self.pid = PID(kp=0.006, ki=0.0, kd=0.0, output_limit=1.4)

        # ROS parameters, e.g. ros2 run ... --ros-args -p start_state:=GRASS -p grass_kp:=0.005
        self.start_state = self.declare_parameter('start_state', START_STATE).value.upper()
        self.grass_speed = self.declare_parameter('grass_speed', GRASS_SPEED).value
        self.grass_pid = PID(kp=self.declare_parameter('grass_kp', GRASS_KP).value, ki=0.0,
                             kd=self.declare_parameter('grass_kd', GRASS_KD).value,
                             output_limit=1.4)
        self.grass = grass_follower.GrassFollower(GRASS_HALF_LANE_PX, GRASS_EMA_ALPHA, GRASS_MODE)
        self.grass_prev_time = None
        self.grass_detector = grass_detector.GrassDetector()  # remembers lines between frames
        self.grass_last_turn = 0.0
        self.grass_lost_since = None
        self.purple_stop_time = None
        # grass camera: its bridge is only started at the purple line (start_grass_camera), and
        # Gazebo only renders it once we subscribe in enter_grass, so it's off until grass mode
        self.grass_bridge = None
        self.grass_sub = None
        self.grass_enter_time = None
        self.grass_cam_last = None  # time of the last grass camera frame

        self.cmd_vel_pub = self.create_publisher(Twist, '/cmd_vel', 1)
        self.score_pub = self.create_publisher(String, '/score_tracker', 10)
        self.image_sub = self.create_subscription(
            Image, '/camera/image_raw', self.image_callback, 1)
        # side cameras: bridged lazily, so the one we're not subscribed to isn't rendered.
        # Right camera on the road; enter_grass switches to the left one.
        self.side_camera = None  # 'right' / 'left': the side camera that's on
        self.side_sub = None
        self.use_side_camera('right')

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
        self.red_line = line_detector.LineWatcher(
            line_detector.RED, STOP_HEIGHT, PASS_HEIGHT, PASS_JUMP, PASS_WINDOW)
        self.purple_line = line_detector.LineWatcher(
            line_detector.PURPLE, PURPLE_STOP_HEIGHT, PASS_HEIGHT, PASS_JUMP, PASS_WINDOW)
        self.purple_reached = False
        self.purple_2_line = None   # LineWatcher for the second purple line, made in enter_grass
        self.purple_2_clear = 0     # GRASS frames in a row with no purple in view (arming count)
        self.yoda = yoda_detector.YodaDetector()
        self.yoda_frames = 0        # consecutive frames with Yoda in view
        self.yoda_gone_frames = 0   # consecutive frames without Yoda, once it has arrived
        self.yoda_arrived = False   # Yoda has been seen at the second purple line
        self.yoda_go_time = None    # when to leave the second purple line (None = Yoda not gone yet)
        self.purple_2_done = False  # past the second purple line: don't stop there again
        self.path_timer = None      # drives PRESET_PATH while OFFROAD
        self.path_start = None
        self.path_step = 0          # index of the PRESET_PATH step being played
        self.path_line_frames = 0   # consecutive frames with both grass lines seen
        self.path_detector = None
        self.water_frames = 0   # consecutive frames with water on both sides (bridge)
        self.bridge_clue_seen = False  # BRIDGE_AFTER_CLUE has been submitted
        self.bridge_done = False       # only do BRIDGE mode once
        self.bridge_exit_frames = 0    # consecutive BRIDGE frames without water on both sides
        self.bridge_pid = PID(kp=BRIDGE_KP, ki=0.0, kd=0.0, output_limit=1.4)
        self.bridge_prev_time = None
        self.wide_frames = 0    # consecutive frames with the width band at least ROUNDABOUT_WIDTH
        self.roundabout_done = False  # only stop at the roundabout once
        self.roundabout_stop_time = None
        self.keep_left_start = None
        self.straight_frames = 0
        self.keep_left_after = False  # after the roundabout turn: aim left of centre
        self.keep_left_until = None
        self.roundabout_clue_seen = False  # ROUNDABOUT_AFTER_CLUE has been submitted

        # startup: hold still -> reset (or teleport to the grass) -> hold still START_DELAY -> drive
        self.hold_timer = self.create_timer(0.05, self.hold_still)
        self.start_timer = None
        if self.start_state == BRIDGE_START and BRIDGE_SPAWN is None:
            self.get_logger().error('start_state BRIDGE needs BRIDGE_SPAWN set; using GRASS')
            self.start_state = GRASS
        if self.start_state in (GRASS, PURPLE_2_START, BRIDGE_START):
            self.reset_timer = self.create_timer(PRE_RESET_DELAY, self.teleport_then_wait)
        elif RESET_ON_START:
            self.reset_timer = self.create_timer(PRE_RESET_DELAY, self.reset_then_wait)
        else:
            self.start_timer = self.create_timer(START_DELAY, self.start_run)

    def hold_still(self):
        self.cmd_vel_pub.publish(Twist())

    def teleport_then_wait(self):
        self.reset_timer.cancel()
        self.cmd_vel_pub.publish(Twist())
        if self.start_state == PURPLE_2_START:
            self.teleport(PURPLE_2_SPAWN, 'the second purple line')
        elif self.start_state == BRIDGE_START:
            self.teleport(BRIDGE_SPAWN, 'the bridge')
        else:
            self.teleport(GRASS_SPAWN, 'the grass section')
        self.cmd_vel_pub.publish(Twist())
        self.start_timer = self.create_timer(START_DELAY, self.start_run)

    def teleport(self, pose, where):
        """Teleport the robot to pose (x, y, yaw) with Gazebo's set_pose service."""
        x, y, yaw = pose
        req = (f'name: "my_robot", position: {{x: {x}, y: {y}, z: 0.05}}, '
               f'orientation: {{x: 0, y: 0, z: {math.sin(yaw / 2):.4f}, w: {math.cos(yaw / 2):.4f}}}')
        try:
            subprocess.run(['gz', 'service', '-s', '/world/fast_world/set_pose',
                            '--reqtype', 'gz.msgs.Pose', '--reptype', 'gz.msgs.Boolean',
                            '--timeout', '3000', '--req', req],
                           check=True, timeout=5, capture_output=True)
            self.get_logger().info(f'Teleported to {where} at {pose}')
        except (OSError, subprocess.SubprocessError) as e:
            self.get_logger().warn(f'Could not teleport to {where}: {e}')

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
            tracker = ClueTracker(reader, allowed=clue_locations_for('front'))
            self.get_logger().info('Clue reader ready')
            return tracker
        except Exception as e:  # e.g. TensorFlow not installed, models missing
            self.get_logger().error(f'Clue reading disabled: {e}')
            return None

    def read_clues(self, image, tracker=None):
        tracker = tracker or self.clues
        try:
            submissions = tracker.update(image, self.now())
        except Exception as e:  # never let a bad read crash the driver mid-run
            self.get_logger().error(f'Clue read failed: {e}', throttle_duration_sec=2.0)
            return
        self.submit_clues(submissions)

    def submit_clues(self, submissions):
        for location, text in submissions:
            self.score_pub.publish(String(data=f'{TEAM},{PASSWORD},{location},{text}'))
            self.get_logger().info(f'Submitted clue {location}: {text}')
            if location == ROUNDABOUT_AFTER_CLUE and not self.roundabout_clue_seen:
                self.roundabout_clue_seen = True
                self.get_logger().info('Now watching for the roundabout')
            if location == BRIDGE_AFTER_CLUE and not self.bridge_clue_seen:
                self.bridge_clue_seen = True
                self.get_logger().info('Now watching for the bridge (water)')

    def start_run(self):
        self.start_timer.cancel()
        self.hold_timer.cancel()
        self.score_pub.publish(String(data=START_TIMER_MSG))
        if self.start_state == GRASS:
            self.get_logger().info('Timer started, starting in GRASS mode')
            self.enter_grass()
        elif self.start_state == BRIDGE_START:
            self.get_logger().info('Timer started, starting in GRASS mode at the bridge')
            self.bridge_clue_seen = True  # clue 5 is behind us: watch for the water right away
            self.enter_grass()
        elif self.start_state == PURPLE_2_START:
            self.get_logger().info('Timer started, starting at the second purple line')
            self.use_side_camera('left')  # as if we'd come through the grass section
            self.stop_at_purple_2()
        else:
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

    def use_side_camera(self, side):
        """Turn on the 'right' or 'left' side camera and turn the other one off."""
        if side == self.side_camera or (not self.side_clues and not SHOW_SIDE_CAMERA):
            return
        old = self.side_camera
        if old is not None:
            self.destroy_subscription(self.side_sub)  # lazy bridge stops it rendering
            if old in self.side_clues:
                self.submit_clues(self.side_clues[old].flush())  # don't lose a board in view
            try:
                cv2.destroyWindow(f'{old}-image')
            except cv2.error:
                pass  # window was never opened
        self.side_camera = side
        self.side_sub = self.create_subscription(
            Image, f'/{side}_camera/image_raw',
            lambda msg: self.side_image_callback(msg, side), 1)
        self.get_logger().info(f'Side camera: {side} on' + (f', {old} off' if old else ''))

    def side_image_callback(self, msg, side):
        """Side cameras: only used to read clue boards."""
        if side != self.side_camera:
            return  # frame queued before this camera was turned off
        try:
            image = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
        except CvBridgeError as e:
            self.get_logger().error(str(e))
            return

        if SHOW_SIDE_CAMERA:
            cv2.imshow(f'{side}-image', image)
            cv2.waitKey(1)

        if side in self.side_clues and self.state != WAITING:
            self.read_clues(image, self.side_clues[side])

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
            if (STOP_AT_PURPLE_LINE and self.keep_left_after
                    and not self.purple_reached and self.state == FOLLOWING):
                self.check_purple_line(image)

        elif self.state == STOPPED_AT_CROSSWALK:
            self.cmd_vel_pub.publish(Twist())
            self.watch_for_motion(image)

        elif self.state == STOPPED_AT_PURPLE:
            self.cmd_vel_pub.publish(Twist())
            if ENTER_GRASS_AFTER_PURPLE and self.now() - self.purple_stop_time >= GRASS_AFTER_PURPLE_DELAY:
                self.enter_grass()

        elif self.state == GRASS:
            if (FOLLOW_BRIDGE and self.bridge_clue_seen and not self.bridge_done
                    and self.at_bridge(image)):
                self.enter_bridge(image)
            elif (STOP_AT_PURPLE_2 and not self.purple_2_done
                    and self.check_purple_2_line(image)):
                pass  # stopped: now waiting for Yoda
            elif not USE_GRASS_CAMERA or self.grass_camera_stale():
                self.grass_step(image)  # main camera (no grass camera, or its frames stopped)

        elif self.state == BRIDGE:
            self.bridge_step(image)

        elif self.state == STOPPED_AT_PURPLE_2:
            self.cmd_vel_pub.publish(Twist())
            if WAIT_FOR_YODA:
                self.watch_for_yoda(image)

        elif self.state == OFFROAD:
            # path_tick drives; here only look for the grass lines if the grass camera isn't working
            if not USE_GRASS_CAMERA or self.grass_camera_stale():
                self.look_for_grass_lines(image)

        elif self.state == STOPPED_AT_ROUNDABOUT:
            self.cmd_vel_pub.publish(Twist())
            self.watch_for_truck(image)

        elif self.state == LEAVING_STOP:
            self.follow_line(image)
            self.straight_frames += 1
            if self.straight_frames >= ROUNDABOUT_STRAIGHT_FRAMES:
                self.start_keep_left()

        elif self.state == KEEPING_LEFT:
            now = self.now()
            edge = lane_detector.find_left_edge(image)
            lined_up = (now - self.keep_left_start >= KEEP_LEFT_MIN_TIME
                        and edge is not None and edge >= KEEP_LEFT_DONE_EDGE)
            if lined_up or now >= self.keep_left_until:
                self.state = FOLLOWING
                self.keep_left_after = True
                reason = (f'lined up (left edge at {edge}px)' if lined_up
                          else f'{KEEP_LEFT_TIME:.1f}s limit')
                self.get_logger().info(f'Left turn done ({reason}), now keeping left '
                                       f'({KEEP_LEFT_AFTER_FRACTION:.0%} of the road from its left edge)')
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
        return self.reached_line(self.red_line, image)

    def check_purple_line(self, image):
        if self.reached_line(self.purple_line, image):
            self.purple_reached = True
            self.cmd_vel_pub.publish(Twist())
            self.state = STOPPED_AT_PURPLE
            self.purple_stop_time = self.now()
            self.get_logger().info('Purple line reached, stopping')
            self.start_grass_camera()  # bridge starts up while we're stopped

    # ---------- off-road (grass) ----------

    def at_bridge(self, image):
        """True once the front camera has seen water on both sides for BRIDGE_FRAMES frames."""
        both, left, right = bridge_detector.water_on_both_sides(image)
        self.water_frames = self.water_frames + 1 if both else 0
        if left or right:
            self.get_logger().info(f'water px left {left} right {right}',
                                   throttle_duration_sec=1.0)
        return self.water_frames >= BRIDGE_FRAMES

    def enter_bridge(self, image):
        self.state = BRIDGE  # grass_step only runs in GRASS, so the grass camera stops steering
        self.bridge_done = True
        self.bridge_exit_frames = 0
        self.bridge_pid.reset()
        self.bridge_prev_time = None
        self.get_logger().info('Bridge reached (water on both sides): following the grass centroid')
        self.bridge_step(image)

    def bridge_step(self, image):
        """BRIDGE mode (front camera): steer to the grass centroid; back to GRASS once
        the left or right side has had no water for BRIDGE_EXIT_FRAMES frames."""
        _, left, right = bridge_detector.water_on_both_sides(image)
        side_dry = min(left, right) < BRIDGE_EXIT_SIDE_PX  # no water on the left or the right
        self.bridge_exit_frames = self.bridge_exit_frames + 1 if side_dry else 0
        if self.bridge_exit_frames >= BRIDGE_EXIT_FRAMES:
            self.get_logger().info(f'Off the bridge (water L {left} R {right}), back to GRASS mode')
            try:
                cv2.destroyWindow('bridge')
            except cv2.error:
                pass
            self.grass_pid.kp = AFTER_BRIDGE_KP
            self.grass_speed = AFTER_BRIDGE_SPEED
            self.get_logger().info(f'After the bridge: grass kp {AFTER_BRIDGE_KP}, '
                                   f'speed {AFTER_BRIDGE_SPEED}')
            self.enter_grass(rearm_purple_2=False)  # second purple line may already be in view
            return

        cx, px, mask = bridge_detector.grass_centroid(image)
        cv2.imshow('bridge', cv2.resize(bridge_detector.draw_debug(image, cx, mask), None,
                                        fx=0.6, fy=0.6))
        now = self.now()
        dt = 0.0 if self.bridge_prev_time is None else now - self.bridge_prev_time
        self.bridge_prev_time = now
        move = Twist()
        move.linear.x = BRIDGE_SPEED
        if cx is not None:
            error = image.shape[1] // 2 - cx  # + = grass left of centre = turn left
            move.angular.z = self.bridge_pid.update(error, dt)
        else:  # no grass in the band: go straight, slowly
            move.linear.x *= GRASS_LOST_SPEED_FACTOR
            self.bridge_pid.reset()
            self.bridge_prev_time = None
        self.get_logger().info(f'Bridge: centroid {cx if cx is None else round(cx)} '
                               f'({px} grass px), water L {left} R {right}',
                               throttle_duration_sec=0.5)
        self.cmd_vel_pub.publish(move)

    def start_grass_camera(self):
        """Start the grass camera's bridge (once). Nothing is rendered until enter_grass subscribes."""
        if USE_GRASS_CAMERA and self.grass_bridge is None:
            self.grass_bridge = grass_camera.start_bridge()

    def enter_grass(self, rearm_purple_2=True):
        """@param rearm_purple_2 restart the second purple line's arming (wait for the first
               line to leave the view). False when coming back from BRIDGE: it's already armed."""
        self.state = GRASS
        self.use_side_camera('left')  # grass section: right camera off, left camera on
        self.grass_detector = grass_detector.GrassDetector()  # start with a full search
        self.grass_pid.reset()
        self.grass_prev_time = None
        self.grass_lost_since = None
        self.grass_enter_time = self.now()
        if rearm_purple_2 or self.purple_2_line is None:
            self.purple_2_line = line_detector.LineWatcher(
                line_detector.PURPLE, PURPLE_2_STOP_HEIGHT, PASS_HEIGHT, PASS_JUMP, PASS_WINDOW)
            self.purple_2_clear = 0
        self.subscribe_grass_camera()
        self.get_logger().info(f'Entering GRASS mode ({GRASS_MODE}, speed {self.grass_speed}, '
                               f'{"grass" if USE_GRASS_CAMERA else "main"} camera)')

    def subscribe_grass_camera(self):
        """Start the grass camera (once): its bridge, then our subscription, which makes
        Gazebo render it. Restarts the startup timeout for grass_camera_stale."""
        if self.grass_cam_last is None:
            self.grass_enter_time = self.now()
        if USE_GRASS_CAMERA and self.grass_sub is None:
            self.start_grass_camera()  # already running if we came through the purple line
            self.grass_sub = self.create_subscription(
                Image, grass_camera.TOPIC, self.grass_image_callback, 1)

    def grass_image_callback(self, msg):
        try:
            image = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
        except CvBridgeError as e:
            self.get_logger().error(str(e))
            return
        self.grass_cam_last = self.now()
        if self.state == GRASS:
            self.grass_step(image)
        elif self.state == OFFROAD:
            self.look_for_grass_lines(image)

    def grass_camera_stale(self):
        """True if the grass camera hasn't sent a frame for GRASS_CAMERA_TIMEOUT s."""
        if self.grass_cam_last is None:  # no frame yet: give the bridge time to start up
            stale = self.now() - self.grass_enter_time > GRASS_CAMERA_STARTUP
        else:
            stale = self.now() - self.grass_cam_last > GRASS_CAMERA_TIMEOUT
        if stale:
            self.get_logger().warn('No grass camera frames, using the main camera '
                                   '(restart the sim if the robot was spawned before the camera '
                                   'was added)', throttle_duration_sec=5.0)
        return stale

    def grass_step(self, image):
        det = self.grass_detector.detect(image)
        target, width = self.grass.update(det['left'], det['right'])
        if self.grass.turning:
            self.get_logger().info(f'Grass turn {self.grass.turning}: {self.grass.turning} line left '
                                   f'the image, steering off where it left', throttle_duration_sec=0.5)
        cv2.imshow('grass', cv2.resize(grass_detector.draw_debug(image, det, target), None,
                                       fx=0.6, fy=0.6))

        now = self.now()
        dt = 0.0 if self.grass_prev_time is None else now - self.grass_prev_time
        self.grass_prev_time = now
        move = Twist()

        if target is not None:
            self.grass_lost_since = None
            error = image.shape[1] // 2 - target  # + = target left of centre = turn left
            move.linear.x = self.grass_speed
            move.angular.z = self.grass_pid.update(error, dt)
            self.grass_last_turn = move.angular.z
            self.get_logger().info(f'Grass blob filter {det["min_area"]}px', throttle_duration_sec=1.0)
            if width is not None:
                self.get_logger().info(f'Grass lane width {width:.0f}px '
                                       f'(GRASS_HALF_LANE_PX = {GRASS_HALF_LANE_PX})',
                                       throttle_duration_sec=1.0)
        else:
            if self.grass_lost_since is None:
                self.grass_lost_since = now
                self.get_logger().info('Grass lines lost')
            if now - self.grass_lost_since < GRASS_LOST_ROTATE_AFTER:
                move.linear.x = self.grass_speed * GRASS_LOST_SPEED_FACTOR  # keep last steer, slower
                move.angular.z = self.grass_last_turn
            else:  # rotate slowly toward where a line was last seen
                side = self.grass.last_side or ('left' if self.grass_last_turn >= 0 else 'right')
                move.angular.z = GRASS_SEARCH_TURN if side == 'left' else -GRASS_SEARCH_TURN
                self.get_logger().info(f'Searching for grass lines ({side})',
                                       throttle_duration_sec=1.0)
            self.grass_pid.reset()
            self.grass_prev_time = None
        self.cmd_vel_pub.publish(move)

    # ---------- second purple line + Baby Yoda ----------
    def check_purple_2_line(self, image):
        """In GRASS: watch for the second purple line and stop there. Only armed once
        no purple has been seen for PURPLE_2_ARM_FRAMES frames, since the first line
        is still in view when GRASS starts. Returns True if it just stopped."""
        if self.purple_2_clear < PURPLE_2_ARM_FRAMES:
            seen = line_detector.find_line(image, line_detector.PURPLE) is not None
            self.purple_2_clear = 0 if seen else self.purple_2_clear + 1
            if self.purple_2_clear == PURPLE_2_ARM_FRAMES:
                self.get_logger().info('First purple line out of view, watching for the second')
            return False
        if not self.reached_line(self.purple_2_line, image):
            return False
        self.stop_at_purple_2()
        return True

    def stop_at_purple_2(self):
        self.cmd_vel_pub.publish(Twist())
        # a board still in view while stopped never "leaves", so submit the best readings now
        for tracker in [self.clues, *self.side_clues.values()]:
            if tracker is not None:
                self.submit_clues(tracker.flush())
        self.state = STOPPED_AT_PURPLE_2
        self.purple_2_done = True
        self.stop_time = self.now()
        self.yoda_frames = 0
        self.yoda_gone_frames = 0
        self.yoda_arrived = False
        self.yoda_go_time = None
        self.subscribe_grass_camera()  # needed for the preset path (already on if we came via GRASS)
        self.get_logger().info('At the second purple line, stopping'
                               + (' and looking for Yoda' if WAIT_FOR_YODA else ''))

    def watch_for_yoda(self, image):
        found, coat_area, skin_area, view = self.yoda.detect(image)
        cv2.imshow('yoda', cv2.resize(view, None, fx=0.6, fy=0.6))

        now = self.now()
        waited = now - self.stop_time
        if waited < SETTLE_TIME:
            return  # robot still rocking from the stop

        self.yoda_frames = self.yoda_frames + 1 if found else 0
        self.yoda_gone_frames = 0 if found else self.yoda_gone_frames + 1
        self.get_logger().info(f'Yoda check ({"arrived" if self.yoda_arrived else "waiting"}): '
                               f'coat {coat_area}px  skin {skin_area}px  '
                               f'seen {self.yoda_frames}  gone {self.yoda_gone_frames} frames',
                               throttle_duration_sec=0.5)
        if not self.yoda_arrived and self.yoda_frames >= YODA_CONFIRM_FRAMES:
            self.yoda_arrived = True
            self.get_logger().info('Yoda arrived at the purple line, waiting for it to leave')
        elif (self.yoda_arrived and self.yoda_go_time is None
                and self.yoda_gone_frames >= YODA_GONE_FRAMES):
            self.yoda_go_time = now + YODA_GO_DELAY
            self.get_logger().info(f'Yoda has left, going in {YODA_GO_DELAY:.1f}s')

        if self.yoda_go_time is not None and now >= self.yoda_go_time:
            self.start_offroad()
        elif waited >= YODA_MAX_WAIT:
            what = 'Yoda still here' if self.yoda_arrived else 'No Yoda'
            self.get_logger().warn(f'{what} after {YODA_MAX_WAIT:.0f}s, going anyway')
            self.start_offroad()

    # ---------- off-road preset path ----------
    def start_offroad(self):
        self.state = OFFROAD
        try:
            cv2.destroyWindow('yoda')
        except cv2.error:
            pass
        self.path_start = self.now()
        self.path_step = -1
        self.path_line_frames = 0
        self.path_detector = grass_detector.GrassDetector()  # fresh: full search, no old lines
        total = sum(secs for _, _, secs in PRESET_PATH)
        self.get_logger().info(f'Playing the preset path ({len(PRESET_PATH)} steps, {total:.1f}s), '
                               f'grass lines from step {PATH_LINES_FROM_STEP}')
        self.path_timer = self.create_timer(1 / PATH_RATE, self.path_tick)
        self.path_tick()

    def path_tick(self):
        """Timer while OFFROAD: send the PRESET_PATH command for the time since it started."""
        if self.state != OFFROAD:
            return
        t = self.now() - self.path_start
        step_end = 0.0
        for i, (lin, ang, secs) in enumerate(PRESET_PATH):
            step_end += secs
            if t < step_end:
                break
        else:
            self.get_logger().info('Preset path done without seeing the grass lines, '
                                   'back to grass following (it will search for them)')
            self.leave_offroad()
            return
        if i != self.path_step:
            self.path_step = i
            self.get_logger().info(f'Path step {i + 1}/{len(PRESET_PATH)}: linear {lin:+.2f}  '
                                   f'angular {ang:+.2f}  for {secs:.2f}s')
        move = Twist()
        move.linear.x = lin
        move.angular.z = ang
        self.cmd_vel_pub.publish(move)

    def look_for_grass_lines(self, image):
        """While OFFROAD: from PATH_LINES_FROM_STEP on, go back to GRASS once both grass
        lines have been seen PATH_LINES_FRAMES frames in a row."""
        if self.path_step + 1 < PATH_LINES_FROM_STEP:
            return
        det = self.path_detector.detect(image)
        both = det['left'] is not None and det['right'] is not None
        self.path_line_frames = self.path_line_frames + 1 if both else 0
        cv2.imshow('grass', cv2.resize(grass_detector.draw_debug(image, det), None,
                                       fx=0.6, fy=0.6))
        if self.path_line_frames >= PATH_LINES_FRAMES:
            self.get_logger().info(f'Grass lines found on path step {self.path_step + 1}, '
                                   f'back to grass following')
            self.leave_offroad()

    def leave_offroad(self):
        if self.path_timer is not None:
            self.destroy_timer(self.path_timer)
            self.path_timer = None
        self.enter_grass()

    def reached_line(self, watcher, image):
        """Update a LineWatcher and log what it sees. True once the line is reached."""
        reached, height, passed = watcher.update(image, self.now())
        name = watcher.color.name
        if passed:
            self.get_logger().warn(f'Drove over the {name} line without catching it')
        elif height is not None:
            self.get_logger().info(f'{name.capitalize()} line {height}px above bottom',
                                   throttle_duration_sec=0.5)
        return reached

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
            self.leave_roundabout_stop()
            return
        elif self.truck_clear_since is None:
            self.truck_clear_since = now
        clear_for = 0.0 if self.truck_clear_since is None else now - self.truck_clear_since
        self.get_logger().info(f'Truck check: largest blob {blob_area}px  clear for {clear_for:.1f}s',
                               throttle_duration_sec=0.5)

        if clear_for >= TRUCK_CLEAR_TIME:
            self.get_logger().info('Truck is far away, going')
            self.leave_roundabout_stop()
        elif waited >= ROUNDABOUT_MAX_WAIT:
            self.get_logger().warn(f'Waited {ROUNDABOUT_MAX_WAIT:.0f}s at the roundabout, going anyway')
            self.leave_roundabout_stop()

    def leave_roundabout_stop(self):
        self.state = LEAVING_STOP
        self.straight_frames = 0
        self.prev_time = None  # don't let the stop look like one huge PID step
        self.pid.reset()
        try:
            cv2.destroyWindow('motion')
        except cv2.error:
            pass
        self.get_logger().info(f'Leaving roundabout stop: {ROUNDABOUT_STRAIGHT_FRAMES} frames '
                               f'of normal following, then keeping left')

    def start_keep_left(self):
        self.state = KEEPING_LEFT
        self.keep_left_start = self.now()
        self.keep_left_until = self.keep_left_start + KEEP_LEFT_TIME
        self.get_logger().info('Keeping left')

    def follow_line(self, image, keep_left=False):
        """Steer toward the road centre. With keep_left (the roundabout turn),
        aim KEEP_LEFT_OFFSET px in from the road's left edge instead; after the
        turn (self.keep_left_after), aim KEEP_LEFT_AFTER_FRACTION of the road's
        width in from its left edge. Returns the road width, or None if lost."""
        now = self.get_clock().now()
        dt = 0.0 if self.prev_time is None else (now - self.prev_time).nanoseconds / 1e9
        self.prev_time = now

        centre, width = lane_detector.find_road(image)
        if centre is None:
            return None  # road lost: keep the last command, same as before
        target = centre
        if keep_left:
            target = lane_detector.find_left_edge(image) + KEEP_LEFT_OFFSET
        elif self.keep_left_after:
            target = lane_detector.find_left_edge(image) + int(KEEP_LEFT_AFTER_FRACTION * width)
        error = image.shape[1] // 2 - target

        move = Twist()
        move.linear.x = CROSS_SPEED if self.now() < self.boost_until else LINEAR_SPEED
        move.angular.z = self.pid.update(error, dt)
        if keep_left:
            move.angular.z = max(-KEEP_LEFT_MAX_TURN, min(KEEP_LEFT_MAX_TURN, move.angular.z))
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
        grass_camera.stop_bridge(node.grass_bridge)
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
