#!/usr/bin/env python3
"""Time trials driver: follows the road and starts the score tracker timer."""

import math
import os
import subprocess
import sys
import time

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge, CvBridgeError
from gz.msgs10.int32_pb2 import Int32
from gz.transport13 import Node as GzNode
from geometry_msgs.msg import Twist
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import Image
from std_msgs.msg import String

from time_trials_pkg import (grass_camera, grass_detector, grass_follower, lane_detector,
                             bridge_detector, line_detector, tunnel_detector)
from time_trials_pkg.clue_tracker import ClueTracker
from time_trials_pkg.motion_detector import MotionDetector
from time_trials_pkg.pid import PID

TEAM = 'AlphaWlf'
PASSWORD = 'multi21'
START_TIMER_MSG = f'{TEAM},{PASSWORD},0,NA'   # the first message of a run (starts the timer)
STOP_TIMER_MSG = f'{TEAM},{PASSWORD},-1,NA'   # the last one: sent right after the last clue (or at
                                              # the end of the run / on Ctrl+C if it never comes)
LAST_CLUE = 8   # once this clue is submitted, stop the timer; no messages are sent after that

READ_CLUES = True      # read clue boards with the CNNs and submit them to the score tracker
SIDE_CAMERA_CLUES = True  # also read clue boards from the side cameras: the right one on the
                          # road, then the left one in the grass section (only one is on at a time)
SHOW_SIDE_CAMERA = True   # show the side camera that's on in its own window
# which camera reads each clue board (location number -> 'front' / 'right' / 'left').
# A camera ignores boards assigned to another camera. Boards not listed here can be
# read by any camera. Side cameras: right on the road, except left from clue 2 being submitted
# until the robot drives into the roundabout (for clue 3); left from the grass section onwards.
CLUE_CAMERAS = {1: 'front', 2: 'right', 3: 'left', 4: 'right', 5: 'left', 6: 'front',
                7: 'left', 8: 'front'}
START_STATE = 'FOLLOWING'  # 'FOLLOWING' = full run from the normal start (with sim reset),
                       # 'GRASS' = teleport to GRASS_SPAWN and start in grass mode,
                       # 'PURPLE1' = teleport to PURPLE_1_SPAWN and start as if just stopped
                       # at the first purple line (then into the grass section).
                       # 'PURPLE2' = teleport to PURPLE_2_SPAWN (already squared up and crept up
                       # at the second purple line) and go straight into the preset path.
                       # 'PURPLE3' = teleport to PURPLE_3_SPAWN (where the preset path ends, at
                       # the third purple line / tunnel entrance) and start tunnel following.
                       # 'CHECKPOINT' = carry on from the last checkpoint reached (CHECKPOINT_FILE):
                       # 1 -> PURPLE1, 2 -> PURPLE2, 3 -> PURPLE3, none -> FOLLOWING.
                       # 'BRIDGE' = teleport to BRIDGE_SPAWN, start in grass mode already
                       # watching for the bridge (no need to read clue 5 first).
                       # Override per run with: --ros-args -p start_state:=FOLLOWING
GRASS_SPAWN = (-0.83, -0.47, 3.1416)  # x, y, yaw: just past the purple line, facing along the grass lane
BRIDGE_SPAWN = None  # x, y, yaw: just before the bridge, facing onto it (measured from a real pose)
PURPLE_1_SPAWN = (-0.475, 0.229, -1.5726)  # x, y, yaw: "purple line 1" -- stopped at the first
                                           # purple line (measured from a real pose); start_state PURPLE1
PURPLE_2_SPAWN = (3.722, -0.607, 0.0188)  # x, y, yaw: "purple line 2" -- squared up and crept up at
                                          # the second purple line (measured from a real pose after
                                          # STOP_AFTER_ALIGN); start_state PURPLE2
# checkpoints, one per pink line: 1 = first purple line reached (after the roundabout, before the
# grass); 2 = lined up at the second purple line (squared up + crept up, before the preset path);
# 3 = tunnel actually seen in TUNNEL mode (brick on both sides). The last one reached is saved to
# CHECKPOINT_FILE so start_state CHECKPOINT can carry on from it; a FOLLOWING start clears it.
CHECKPOINT_FILE = os.path.expanduser('~/ENPH353_Autonomous_Robot_Project/checkpoint.txt')
CHECKPOINT_STARTS = {1: 'PURPLE1', 2: 'PURPLE2', 3: 'PURPLE3'}
RESPAWN_ON_R = True  # pressing R in Gazebo during a run restarts the driver from the last checkpoint
                     # (position and state); the score timer keeps running. Gazebo's own reset plugin
                     # still sends the robot to the start first; the restarted driver then teleports it.
PURPLE_3_SPAWN = (4.060, 2.235, -3.0595)  # x, y, yaw: "purple line 3" -- where the preset path stops
                                          # after step 13, at the tunnel entrance (measured from a real
                                          # pose after PATH_STOP_AFTER_STEP = 13); start_state PURPLE3
RESET_ON_START = True  # teleport robot + NPCs back to spawn when the node starts
RESET_TRUCK = False    # True: reset like pressing R in Gazebo (every moving model, truck included).
                       # False: only the models in RESET_POSES go back; the truck keeps driving
RESET_POSES = {        # model: (x, y, z, yaw), their spawn poses (launch file / world .sdf)
    'my_robot': (-5.5, -2.5, 0.1, 1.57),
    'pedestrian_npc': (-4.0, 0.0, 0.3, 0.0),
    'baby_yoda_npc': (4.0, -0.5, 0.1, 0.0),
}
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
ENTER_GRASS_AFTER_PURPLE = True  # False = TESTING: stay stopped at the first purple line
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

# second purple line (end of the grass lines): stop, square up to it, wait PURPLE_2_WAIT s, then
# play PRESET_PATH. Watched for on the main camera, with the same trigger as the first line.
STOP_AT_PURPLE_2 = True
PURPLE_2_STOP_HEIGHT = PURPLE_STOP_HEIGHT
PURPLE_2_PASS_HEIGHT = 240  # 'drove over it' safety net: the line vanishing after being this close
                            # counts as reached (wider than PASS_HEIGHT: on the bend the line can
                            # drop out of view a bit further away; squaring up then finds it)
PURPLE_2_AFTER_BRIDGE_ROW_FRACTION = 0.02  # after the bridge, until the stop: a row counts as the
                                           # second purple line with this fraction of its width
                                           # purple (normally line_detector.MIN_ROW_FRACTION = 0.1),
                                           # since that line is seen at an angle on the bend
PURPLE_2_ARM_FRAMES = 15  # frames in GRASS with no purple in view before watching for the
                          # second line (so the first one, still in view at the start, is ignored)
PURPLE_2_WAIT = 2.0       # s stopped (after squaring up) before the path
STOP_AFTER_ALIGN = False  # for testing: after squaring up at the second purple line, stay stopped
                          # (don't play the preset path). False = normal run
# squaring up: turn on the spot until the line looks level in the main camera, i.e. the robot is
# square across it, so the preset path always starts the same way. Spins clockwise to find it.
ALIGN_TOLERANCE = 1.0     # deg, line this close to level counts as square
ALIGN_KP = 0.03           # rad/s per degree of line angle
ALIGN_MIN_TURN = 0.15     # rad/s, slowest turn (so small corrections still move it)
ALIGN_MAX_TURN = 0.5      # rad/s, fastest turn
ALIGN_FRAMES = 3          # consecutive level frames needed
ALIGN_MAX_TIME = 6.0      # s after first seeing the line, carry on anyway after this long
ALIGN_SEARCH_TURN = 0.5   # rad/s, spin clockwise on the spot while the line isn't in view
ALIGN_SEARCH_MAX = 1.0    # full turns to spin looking for the line before carrying on
ALIGN_MIN_AREA = 300      # px, smallest purple blob that counts as the line
ALIGN_FLIP = False        # set True if it turns the wrong way (away from level)
# after squaring up: creep forward (staying square) until the line is PURPLE_2_STOP_HEIGHT px
# above the image bottom, so the path always starts the same distance from it
APPROACH_SPEED = 0.15     # m/s
APPROACH_MAX_TIME = 6.0   # s, stop creeping after this long
APPROACH_LOST_FRAMES = 5  # frames without the line before giving up on creeping

# off-road preset path, played after squaring up at the second purple line. Recorded by driving
# it by hand with teleop from there; each step is one held teleop command.
# From step PATH_LINES_FROM_STEP on (the final straight, after the last turn) the grass camera
# looks for the grass lines; once both are seen PATH_LINES_FRAMES frames in a row it switches to
# GRASS mode. If the path ends without them, it starts GRASS mode anyway (which searches).
PRESET_PATH = [  # (linear m/s, angular rad/s, seconds)
    (0.0, 1.0, 1.57),   # 1  odom: +0.00 m, +89 deg
    (0.0, 0.0, 0.64),   # 2  odom: +0.00 m, +1 deg
    (0.5, 0.0, 11.19),  # 3  odom: +5.59 m, -0 deg
    (0.0, 0.0, 0.37),   # 4  odom: +0.01 m, +0 deg
    (0.0, -1.0, 0.84),  # 5  odom: +0.00 m, -48 deg
    (0.0, 0.0, 0.29),   # 6  odom: +0.00 m, -0 deg
    (0.5, 0.0, 2.63),   # 7  odom: +1.31 m, -0 deg
    (0.0, 1.0, 0.91),   # 8  odom: +0.00 m, +51 deg
    (0.5, 0.0, 1.97),   # 9  odom: +0.98 m, +1 deg
    (0.0, 1.0, 1.46),   # 10 odom: +0.00 m, +83 deg
    (0.0, 0.0, 0.90),   # 11 odom: +0.00 m, +0 deg
    (0.0, 1.0, 0.157),  # 12 odom: +0.00 m, +9 deg (was 0.22 s, +12 deg)
    (0.5, 0.0, 0.2),    # 13 creep forward a tiny bit: 0.1 m odom, ~4 cm actual (was a 0.42 s pause)
    (0.5, 0.0, 1.16),   # 14 odom: +0.57 m, -0 deg
    (0.0, -1.0, 0.19),  # 15 odom: +0.01 m, -10 deg   <- last turn
    (0.0, 0.0, 0.32),   # 16 odom: +0.00 m, -1 deg
    (0.5, 0.0, 7.36),   # 17 odom: +3.67 m, +0 deg
]
PATH_LINES_FROM_STEP = 16  # 1-based step to start looking for the grass lines (16 = after the last turn)
PATH_LINES_FRAMES = 5     # consecutive frames with both grass lines before switching to GRASS
PATH_RATE = 50            # Hz, how often the path player updates the command
PATH_STOP_AFTER_STEP = None  # for testing: stop for good after this step (1-based); None = off
                             # (13 = the last step a normal run plays before TUNNEL mode)
PATH_TUNNEL_AFTER_STEP = 13  # after this step (1-based), stop the path and go straight into TUNNEL
                             # mode (the path ends at the tunnel entrance); None = off
PATH_GRASS_AFTER_STEP = 14   # after this step (1-based), stop the path and go back to grass line
                             # following with the MOUNTAIN_GRASS settings; None = play the rest
MOUNTAIN_GRASS_KP = 0.0075   # grass line following after the preset path (instead of grass_kp)
MOUNTAIN_GRASS_SPEED = 0.65  # m/s, grass line following after the preset path
# tunnel (mountain grass, after the preset path): the grass lines aren't visible inside it, so
# once the front camera sees brick on both sides, switch to TUNNEL mode: steer to the midpoint
# between the two brick walls. Back to grass line following once the brick is gone.
# Detection / wall-edge settings in tunnel_detector.py
FOLLOW_TUNNEL = True
TUNNEL_FRAMES = 2          # consecutive front camera frames with brick on both sides to start
# exit: once the robot has been at/in the tunnel (total brick px above TUNNEL_EXIT_ARM_PX), leave
# when the total drops below TUNNEL_EXIT_PX -- about what the front camera sees at the exit, with
# only the edges of the arch left at the sides and the grass lines ahead (~52k px measured there)
TUNNEL_EXIT_ARM_PX = 70000  # total brick px (both halves) to arm the exit (entrance: ~76-81k)
TUNNEL_EXIT_PX = 30000      # total brick px below this = at the exit (exit frame: ~52k)
TUNNEL_EXIT_FRAMES = 5      # consecutive frames below TUNNEL_EXIT_PX to end
TUNNEL_KP = 0.006          # rad/s per px between the wall midpoint and the image centre
TUNNEL_SPEED = 0.5         # m/s in the tunnel
TUNNEL_HALF_WIDTH = 170    # px, wall to centre when only one wall is seen (until a gap is measured)
# after the tunnel: 'LINES' = two-line grass following (grass camera) with POST_TUNNEL_LINE_KP /
# _SPEED; 'CENTROID' = grass centroid on the front camera (like the bridge) with POST_TUNNEL_KP /
# _SPEED / _BAND (grass colour in bridge_detector.py, band rows from the top of the image)
POST_TUNNEL_MODE = 'LINES'
STOP_AFTER_TUNNEL = True    # once out of the tunnel, stop for good as soon as the front camera sees
                            # no tunnel brick at all (TUNNEL_GONE_PX) for TUNNEL_GONE_FRAMES frames
TUNNEL_GONE_PX = 0          # total brick px at or below this = tunnel completely out of view
TUNNEL_GONE_FRAMES = 2      # consecutive frames needed
# then (instead of stopping there) drive MOUNTAIN_PATH to the top of the mountain and stop. Recorded
# by hand with path_recorder from that spot (02:10 recording, teleop speed 0.8, after-tunnel line
# following at POST_TUNNEL_LINE_SPEED 0.9): start pose (2.821, 2.309, 3.0758), end (1.347, 1.165).
# Same format and timing (sim seconds) as PRESET_PATH. Every pause between movements set to 0.15 s;
# everything else is as recorded. Odom distances in the comments read 2.5x long.
MOUNTAIN_PATH_AFTER_TUNNEL = True   # False: stop at the tunnel exit and hand over (drive by hand)
MOUNTAIN_START_DELAY = 0.5  # s (sim) stopped before the mountain path (the recording started from rest)
MOUNTAIN_PATH = [  # (linear m/s, angular rad/s, seconds)
    (0.797, 0.0, 0.98),  # 1  odom: +0.77 m, +0 deg
    (0.0, 0.0, 0.15),    # 2  odom: +0.02 m, +0 deg  (pause, recorded 0.39s)
    (0.0, 1.0, 0.25),    # 3  odom: +0.00 m, +13 deg
    (0.0, 0.0, 0.15),    # 4  odom: +0.00 m, +1 deg  (pause, recorded 0.32s)
    (0.797, 0.0, 2.91),  # 5  odom: +2.31 m, -0 deg
    (0.0, 0.0, 0.15),    # 6  odom: +0.01 m, +0 deg  (pause, recorded 0.22s)
    (0.0, -1.0, 0.22),   # 7  odom: +0.00 m, -11 deg
    (0.0, 0.0, 0.15),    # 8  odom: +0.00 m, -1 deg  (pause, recorded 0.41s)
    (0.797, 0.0, 2.24),  # 9  odom: +1.78 m, +0 deg
    (0.0, 0.0, 0.15),    # 10 odom: +0.00 m, -0 deg  (pause, recorded 0.48s)
    (0.0, 1.0, 0.64),    # 11 odom: +0.00 m, +35 deg
    (0.0, 0.0, 0.15),    # 12 odom: +0.00 m, +1 deg  (pause, recorded 7.30s)
    (0.797, 0.0, 1.75),  # 13 odom: +1.38 m, +0 deg
    (0.0, 0.0, 0.15),    # 14 odom: +0.02 m, +0 deg  (pause, recorded 0.35s)
    (0.0, 1.0, 0.84),    # 15 odom: +0.00 m, +48 deg
    (0.0, 0.0, 0.15),    # 16 odom: +0.00 m, +1 deg  (pause, recorded 8.42s)
    (0.797, 0.0, 2.00),  # 17 odom: +1.59 m, +0 deg
    (0.0, 0.0, 0.15),    # 18 odom: +0.01 m, -0 deg  (pause, recorded 0.24s)
    (0.0, 1.0, 0.19),    # 19 odom: +0.00 m, +10 deg
    (0.0, 0.0, 0.15),    # 20 odom: +0.00 m, +1 deg  (pause, recorded 0.28s)
    (0.797, 0.0, 1.74),  # 21 odom: +1.37 m, -0 deg
    (0.0, 0.0, 0.15),    # 22 odom: +0.01 m, +0 deg  (pause, recorded 0.22s)
    (0.0, -1.0, 0.13),   # 23 odom: +0.00 m, -7 deg
    (0.0, 0.0, 0.15),    # 24 odom: +0.00 m, -0 deg  (pause, recorded 0.57s)
    (0.797, 0.0, 0.69),  # 25 odom: +0.55 m, +0 deg
    (0.0, 0.0, 0.15),    # 26 odom: +0.01 m, -0 deg  (pause, recorded 0.27s)
    (0.0, 1.0, 0.14),    # 27 odom: +0.00 m, +7 deg
    (0.0, 0.0, 0.15),    # 28 odom: +0.00 m, +1 deg  (pause, recorded 0.27s)
    (0.797, 0.0, 2.07),  # 29 odom: +1.64 m, -0 deg
    (0.0, 0.0, 0.15),    # 30 odom: +0.02 m, -0 deg  (pause, recorded 10.75s)
    (0.797, 0.0, 0.46),  # 31 odom: +0.35 m, -0 deg
    (0.0, 0.0, 0.15),    # 32 odom: +0.01 m, -0 deg  (pause, recorded 0.27s)
    (0.0, 1.0, 1.00),    # 33 odom: +0.00 m, +57 deg
    (0.0, 0.0, 0.15),    # 34 odom: +0.00 m, +1 deg  (pause, recorded 0.26s)
    (0.797, 0.0, 1.31),  # 35 odom: +1.03 m, +0 deg
    (0.0, 0.0, 0.15),    # 36 odom: +0.01 m, +0 deg  (pause, recorded 0.29s)
    (0.0, 1.0, 0.36),    # 37 odom: +0.00 m, +20 deg
    (0.0, 0.0, 0.15),    # 38 odom: +0.00 m, +0 deg  (pause, recorded 4.95s)
    (0.0, 1.0, 0.20),    # 39 odom: +0.00 m, +10 deg
    (0.0, 0.0, 0.15),    # 40 odom: +0.00 m, +1 deg  (pause, recorded 0.42s)
    (0.797, 0.0, 3.89),  # 41 odom: +3.09 m, -0 deg
    (0.0, 0.0, 0.15),    # 42 odom: +0.00 m, -0 deg  (pause, recorded 7.55s)
    (0.0, 1.0, 0.66),    # 43 odom: +0.00 m, +37 deg
    (0.0, 0.0, 0.15),    # 44 odom: +0.00 m, +1 deg  (pause, recorded 0.35s)
    (0.797, 0.0, 1.03),  # 45 odom: +0.81 m, -0 deg
    (0.0, 0.0, 0.15),    # 46 odom: +0.01 m, +0 deg  (pause, recorded 0.28s)
    (0.0, 1.0, 0.77),    # 47 odom: +0.00 m, +43 deg
    (0.0, 0.0, 0.15),    # 48 odom: +0.00 m, +1 deg  (pause, recorded 0.35s)
    (0.797, 0.0, 1.92),  # 49 odom: +1.52 m, +0 deg
    (0.0, 0.0, 0.15),    # 50 odom: +0.01 m, -0 deg  (pause, recorded 5.77s)
    (0.0, 1.0, 0.20),    # 51 odom: +0.00 m, +10 deg
    (0.0, 0.0, 0.15),    # 52 odom: +0.00 m, +1 deg  (pause, recorded 0.36s)
    (0.797, 0.0, 2.33),  # 53 odom: +1.85 m, -0 deg
    (0.0, 0.0, 0.15),    # 54 odom: +0.01 m, -0 deg  (pause, recorded 0.48s)
    (0.0, 1.0, 0.78),    # 55 odom: +0.00 m, +44 deg
    (0.0, 0.0, 0.15),    # 56 odom: +0.00 m, +1 deg  (pause, recorded 0.30s)
    (0.797, 0.0, 1.06),  # 57 odom: +0.84 m, +0 deg
    (0.0, 0.0, 0.15),    # 58 odom: +0.01 m, -0 deg  (pause, recorded 0.27s)
    (0.0, 1.0, 0.90),    # 59 odom: +0.00 m, +50 deg
    (0.0, 0.0, 0.15),    # 60 odom: +0.00 m, +1 deg  (pause, recorded 0.31s)
    (0.797, 0.0, 2.30),  # 61 odom: +1.83 m, -0 deg
    (0.0, 0.0, 0.15),    # 62 odom: +0.01 m, +0 deg  (pause, recorded 0.30s)
    (0.0, 1.0, 6.21),    # 63 odom: +0.00 m, -5 deg
]
POST_TUNNEL_LINE_KP = 0.0075   # grass line following after the tunnel
POST_TUNNEL_LINE_SPEED = 0.9   # m/s (1.2 x 0.75)
POST_TUNNEL_HALF_LANE = 120    # after the tunnel the robot follows the LEFT line only: target = left
                               # line + this many px (the right line is ignored)
# after the tunnel only: shadow thresholds. Each grass camera frame, the median brightness (V) of the
# detection band's coloured pixels (the grey background, S = 0, is skipped) is measured; below
# POST_TUNNEL_SHADOW_ENTER_V for POST_TUNNEL_SHADOW_FRAMES frames -> shadow mode (lower line V_MIN,
# smaller blob filter) for POST_TUNNEL_SHADOW_HOLD frames, then back to normal. (Measured band
# median V: sunny ~148, shadow ~106.)
POST_TUNNEL_SHADOW = True
POST_TUNNEL_SHADOW_ENTER_V = 112   # well below sunny grass (a dark sunny patch read 119)
POST_TUNNEL_SHADOW_FRAMES = 5      # consecutive frames below ENTER_V before switching to shadow mode
POST_TUNNEL_SHADOW_HOLD = 20       # shadow mode lasts this many grass camera frames, then back to normal
POST_TUNNEL_SHADOW_V_MIN = 112   # line V_MIN in shadow (normal: grass_detector.V_MIN = 140). At 120
                                 # the right line's blob was only ~1900-2300 px, so it flickered
                                 # around the blob size filter; at 112 it's ~2300-2800 px
POST_TUNNEL_SHADOW_MIN_AREA = 1000  # blob size filter in shadow (normal: MIN_CONTOUR_AREA = 1500)
POST_TUNNEL_SHADOW_GRASS_ROW = 161  # detection band centre in shadow mode, rows from the bottom of the grass
                                    # camera image (normal: grass_detector.GRASS_ROW = 121, i.e. 40 px higher)
POST_TUNNEL_STRAIGHT_FRAMES = 3  # after the tunnel only: no line for this many grass camera frames ->
                                 # drive straight (POST_TUNNEL_LINE_SPEED, no turning) until one shows
POST_TUNNEL_KP = 0.006     # CENTROID mode: rad/s per px between the grass centroid and the image centre
POST_TUNNEL_SPEED = 0.5    # CENTROID mode: m/s
POST_TUNNEL_BAND = (240, 300)  # CENTROID mode: rows (top, bottom) used for the centroid
MOUNTAIN_GRASS_FIND_TIME = 2.0  # s to stand still looking for the lines after the path (instead of
                                # creeping forward); then the normal lost/search behaviour
# Yoda on the off-road path: once step YODA_CHECK_AFTER_STEP (the right turn) is done, the robot
# stops and watches the right camera with frame differencing (robot standing still, like the
# crosswalk). It carries on with the path once nothing has moved for YODA_CLEAR_TIME s, or, if
# Yoda was seen moving, once it's off the screen (no motion for YODA_GONE_FRAMES frames) plus
# YODA_AFTER_GONE s.
YODA_CHECK_AFTER_STEP = 5    # 1-based (5 = the right turn after the long straight); None = off.
                             # The right camera is turned on at the start of this step.
YODA_CLEAR_TIME = 1.5        # s (sim) of no motion that means Yoda isn't nearby
YODA_GONE_FRAMES = 5         # frames in a row with no motion = Yoda is off the screen
YODA_AFTER_GONE = 1.5        # s (sim) to wait after Yoda has gone off the screen
YODA_MOTION_MIN_AREA = 100   # px, smallest moving blob that counts as Yoda (far away it moves
                             # only ~200 px; with nothing moving the blobs are 0 px)
YODA_MAX_WAIT = 20.0         # s (sim), carry on anyway after this long
# The step durations are SIM seconds (from /clock), so a slow sim (real time factor < 1) still
# drives the recorded distances and angles, just more slowly. Falls back to the wall clock if
# /clock isn't being published.

# pedestrian crossing (frame differencing while stopped): wait until the pedestrian has been seen
# moving and has then STOPPED (it pauses ~2 s at each end of its walk), so it's on the far side
# rather than about to step out, then go
SETTLE_TIME = 0.4     # s to ignore motion after stopping (robot still rocking)
PED_STOPPED_FRAMES = 4  # frames without motion after it was seen moving = pedestrian has stopped
PED_MAX_WAIT = 12.0   # s, go anyway after this long
CROSS_DELAY = 0.2     # s to wait after the pedestrian has stopped before going
CROSS_SPEED = 1.5     # m/s burst used to get across the crosswalk
CROSS_BOOST_TIME = 2  # s to drive at CROSS_SPEED before back to LINEAR_SPEED

# roundabout: stop when the road is at least ROUNDABOUT_WIDTH px wide on every row
# of the width band (lane_detector.WIDTH_ROW / WIDTH_BAND_HEIGHT, rows 229-236).
# Only checked after ROUNDABOUT_AFTER_CLUE is submitted.
STOP_AT_ROUNDABOUT = True
ROUNDABOUT_AFTER_CLUE = 3
ROUNDABOUT_WIDTH = 600
ROUNDABOUT_ARM_AFTER_CLUE2 = 6.0  # s after clue 2 to start watching anyway, if clue 3 is late
                                  # (clue 3 is often blocked by the truck; roundabout ~8.7 s after clue 2)
ROUNDABOUT_FRAMES = 1    # consecutive wide frames needed (the wide moment is only ~2-4 frames)
# at the roundabout stop: frame differencing (like the pedestrian) on the main camera, waiting
# for the truck to be moving on the LEFT side of the image, then going (at ROUNDABOUT_SPEED).
TRUCK_MIN_AREA = 300        # px, smallest moving blob that counts as the truck
TRUCK_LEFT_FRAMES = 2       # consecutive frames with the truck on the left needed before going
ROUNDABOUT_MAX_WAIT = 15.0  # s, go anyway after this long (about one lap of the truck)
ROUNDABOUT_SPEED = LINEAR_SPEED + 0.05  # m/s (commanded) from leaving the stop to the first purple line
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
STOPPED_AT_PURPLE_2 = 'STOPPED_AT_PURPLE_2'    # end of the grass lines: squaring up, then waiting
OFFROAD = 'OFFROAD'                            # after the second purple line: playing PRESET_PATH
PATH_STOPPED = 'PATH_STOPPED'                  # stopped partway through the path (PATH_STOP_AFTER_STEP)
MOUNTAIN = 'MOUNTAIN'                          # after the tunnel: playing MOUNTAIN_PATH
DONE = 'DONE'                                  # stopped for good after the tunnel (STOP_AFTER_TUNNEL)
BRIDGE_START = 'BRIDGE'                        # start_state only: start just before the bridge
PURPLE_1_START = 'PURPLE1'                     # start_state only: start at the first purple line
PURPLE_2_START = 'PURPLE2'                     # start_state only: start at the second purple line
PURPLE_3_START = 'PURPLE3'                     # start_state only: start at the third purple line (tunnel)
BRIDGE = 'BRIDGE'                              # on the bridge: follow the grass centroid
TUNNEL = 'TUNNEL'                              # in the tunnel: follow the midpoint between the walls
POST_TUNNEL = 'POST_TUNNEL'                    # after the tunnel: follow the grass centroid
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
        self.checkpoint = 0  # last checkpoint reached this run (see CHECKPOINT_FILE)
        self.resume = self.declare_parameter('resume', False).value  # restarted by R: keep the timer
        self.timer_running = False  # we started the score timer and haven't stopped it yet
        self.timer_stopped = False  # stopped it: send nothing more on /score_tracker
        self.run_start = None       # sim time the timer was started (None after a respawn)
        self.respawn_requested = False
        if RESPAWN_ON_R:  # R in Gazebo (same topic the reset plugin and NPC nodes listen to)
            self.gz_node = GzNode()
            self.gz_node.subscribe(Int32, '/keyboard/keypress', self.on_keypress)
            self.create_timer(0.1, self.check_respawn)
        if self.start_state == 'CHECKPOINT':
            saved = self.read_checkpoint()
            self.start_state = CHECKPOINT_STARTS.get(saved, FOLLOWING)
            self.get_logger().info(f'Last checkpoint: {saved or "none"}, starting from '
                                   f'{self.start_state}')
        # starting at a checkpoint counts as having reached it, except 3, which still needs the
        # tunnel to be seen; a FOLLOWING start saves 0 (fresh run: forget the old checkpoint)
        start_checkpoint = {v: k for k, v in CHECKPOINT_STARTS.items()}.get(self.start_state, 0)
        self.checkpoint = 2 if start_checkpoint == 3 else start_checkpoint
        if self.start_state in (FOLLOWING, *CHECKPOINT_STARTS.values()):
            self.save_checkpoint(self.checkpoint)
        self.grass_speed = self.declare_parameter('grass_speed', GRASS_SPEED).value
        self.grass_pid = PID(kp=self.declare_parameter('grass_kp', GRASS_KP).value, ki=0.0,
                             kd=self.declare_parameter('grass_kd', GRASS_KD).value,
                             output_limit=1.4)
        self.grass = grass_follower.GrassFollower(GRASS_HALF_LANE_PX, GRASS_EMA_ALPHA, GRASS_MODE)
        self.grass_prev_time = None
        self.grass_detector = grass_detector.GrassDetector()  # remembers lines between frames
        self.grass_last_turn = 0.0
        self.grass_lost_since = None
        self.grass_find_until = None  # stand still looking for the lines until this time (after the path)
        self.grass_overrides = {}     # grass_detector settings for this stretch (e.g. after the tunnel)
        self.post_tunnel_lines = False  # line following after the tunnel (lost lines -> straight)
        self.no_line_frames = 0         # consecutive grass frames without any line
        self.in_shadow = False          # after the tunnel: using the shadow thresholds
        self.shadow_switch_frames = 0   # consecutive dark frames (to enter shadow mode)
        self.shadow_frames_left = 0     # frames of shadow mode still to go
        self.in_mountain = False      # past the preset path (only then watch for the tunnel)
        self.tunnel_frames = 0        # consecutive frames with brick on both sides
        self.tunnel_done = False      # only do TUNNEL mode once
        self.tunnel_exit_frames = 0
        self.tunnel_exit_armed = False  # total brick has been above TUNNEL_EXIT_ARM_PX
        self.tunnel_exited = False      # left TUNNEL mode at the exit (STOP_AFTER_TUNNEL watches from here)
        self.tunnel_gone_frames = 0     # consecutive frames with no tunnel brick at all
        self.tunnel_half = TUNNEL_HALF_WIDTH
        self.tunnel_pid = PID(kp=TUNNEL_KP, ki=0.0, kd=0.0, output_limit=1.4)
        self.post_tunnel_pid = PID(kp=POST_TUNNEL_KP, ki=0.0, kd=0.0, output_limit=1.4)
        self.post_tunnel_prev_time = None
        self.tunnel_prev_time = None
        self.purple_stop_time = None
        # grass camera: its bridge is only started at the purple line (start_grass_camera), and
        # Gazebo only renders it once we subscribe in enter_grass, so it's off until grass mode
        self.grass_bridge = None
        self.grass_sub = None
        self.grass_enter_time = None
        self.grass_cam_last = None  # time of the last grass camera frame

        self.cmd_vel_pub = self.create_publisher(Twist, '/cmd_vel', 1)
        self.sim_time = None  # latest /clock (sim seconds), only used to play PRESET_PATH
        self.create_subscription(Clock, '/clock', self.on_clock, 10)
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
        self.truck_motion = MotionDetector(min_blob_area=TRUCK_MIN_AREA)
        self.truck_left_frames = 0  # consecutive frames with the truck moving on the left
        self.road_speed = LINEAR_SPEED  # road following speed (ROUNDABOUT_SPEED around the roundabout)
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
        self.roundabout_clue_seen = False  # watching for the roundabout (clue 3, or time after clue 2)
        self.clue3_camera_phase = 0  # 0: right camera on (road); 1: left on for clue 3; 2: done
        self.clue2_time = None  # when clue 2 was submitted
        self.width_peak = 0     # widest width band reading since the last width log
        self.width_log_time = 0.0

        # startup: hold still -> reset (or teleport to the grass) -> hold still START_DELAY -> drive
        self.hold_timer = self.create_timer(0.05, self.hold_still)
        self.start_timer = None
        if self.start_state == BRIDGE_START and BRIDGE_SPAWN is None:
            self.get_logger().error('start_state BRIDGE needs BRIDGE_SPAWN set; using GRASS')
            self.start_state = GRASS
        if self.start_state in (GRASS, BRIDGE_START, PURPLE_1_START, PURPLE_2_START, PURPLE_3_START):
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
        if self.start_state == BRIDGE_START:
            self.teleport(BRIDGE_SPAWN, 'the bridge')
        elif self.start_state == PURPLE_1_START:
            self.teleport(PURPLE_1_SPAWN, 'the first purple line')
        elif self.start_state == PURPLE_2_START:
            self.teleport(PURPLE_2_SPAWN, 'the second purple line')
        elif self.start_state == PURPLE_3_START:
            self.teleport(PURPLE_3_SPAWN, 'the third purple line')
        else:
            self.teleport(GRASS_SPAWN, 'the grass section')
        self.cmd_vel_pub.publish(Twist())
        self.start_timer = self.create_timer(START_DELAY, self.start_run)

    def teleport(self, pose, where, model='my_robot', z=0.05):
        """Teleport a model (the robot by default) to pose (x, y, yaw) with Gazebo's set_pose service."""
        x, y, yaw = pose
        req = (f'name: "{model}", position: {{x: {x}, y: {y}, z: {z}}}, '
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
        """Put the robot and NPCs back at their spawn points. With RESET_TRUCK, same as pressing
        R in Gazebo (the competition's ResetSimPlugin teleports every moving model back);
        otherwise only the models in RESET_POSES are teleported, so the truck keeps driving."""
        if not RESET_TRUCK:
            for model, (x, y, z, yaw) in RESET_POSES.items():
                self.teleport((x, y, yaw), f'{model} spawn', model=model, z=z)
            self.get_logger().info('Simulation reset (truck left where it is)')
            return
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
            if self.timer_stopped:
                self.get_logger().info(f'Not submitting clue {location}: {text} (timer already stopped)')
                continue
            self.score_pub.publish(String(data=f'{TEAM},{PASSWORD},{location},{text}'))
            self.get_logger().info(f'Submitted clue {location}: {text}')
            if location == LAST_CLUE:
                self.stop_score_timer()  # last clue in: the run's time is final
            if location == 2 and self.clue3_camera_phase == 0:  # left camera for clue 3 (once)
                self.clue3_camera_phase = 1  # set first: the swap below submits flushed readings
                self.get_logger().info('Clue 2 in: left camera on, right off (for clue 3)')
                self.use_side_camera('left')
            if location == ROUNDABOUT_AFTER_CLUE and not self.roundabout_clue_seen:
                self.roundabout_clue_seen = True
                self.get_logger().info('Now watching for the roundabout')
            if location == 2 and self.clue2_time is None:
                self.clue2_time = self.now()
            if location == BRIDGE_AFTER_CLUE and not self.bridge_clue_seen:
                self.bridge_clue_seen = True
                self.get_logger().info('Now watching for the bridge (water)')

    def start_run(self):
        self.start_timer.cancel()
        self.hold_timer.cancel()
        if self.start_state != FOLLOWING:
            self.clue3_camera_phase = 2  # starting past the road: no clue 3 camera swap
        if self.resume:
            self.get_logger().info('Respawned at a checkpoint: score timer left running')
        else:
            self.score_pub.publish(String(data=START_TIMER_MSG))
            self.run_start = self.sim_now()
        self.timer_running = True
        if self.start_state == GRASS:
            self.get_logger().info('Timer started, starting in GRASS mode')
            self.enter_grass()
        elif self.start_state == BRIDGE_START:
            self.get_logger().info('Timer started, starting in GRASS mode at the bridge')
            self.bridge_clue_seen = True  # clue 5 is behind us: watch for the water right away
            self.enter_grass()
        elif self.start_state == PURPLE_1_START:
            self.get_logger().info('Timer started, starting at the first purple line')
            self.crosswalk_done = self.roundabout_done = self.purple_reached = True  # road part done
            self.state = STOPPED_AT_PURPLE  # same as stopping there: grass mode after the delay
            self.purple_stop_time = self.now()
            self.start_grass_camera()
        elif self.start_state == PURPLE_2_START:
            # PURPLE_2_SPAWN is already squared up and at the stop distance: no squaring up,
            # creeping or wait, straight into the preset path (it ignores STOP_AFTER_ALIGN)
            self.get_logger().info('Timer started at the second purple line, starting the preset path')
            self.use_side_camera('left')  # as if we'd come through the grass section
            self.purple_2_done = True     # don't stop at the second purple line again
            self.subscribe_grass_camera()  # the path's grass line check uses it
            self.start_offroad()
        elif self.start_state == PURPLE_3_START:
            # as if the preset path had just finished step 13 (PATH_TUNNEL_AFTER_STEP)
            self.get_logger().info('Timer started at the third purple line, starting tunnel following')
            self.use_side_camera('left')
            self.purple_2_done = True      # past the second purple line: don't stop there
            self.subscribe_grass_camera()  # after-tunnel grass following uses it
            self.in_mountain = True
            self.enter_tunnel()
        else:
            self.get_logger().info('Timer started, following line')
            self.state = FOLLOWING

    def stop_at_crosswalk(self):
        self.cmd_vel_pub.publish(Twist())
        self.state = STOPPED_AT_CROSSWALK
        self.stop_time = self.now()
        self.still_frames = 0
        self.ped_seen = False  # pedestrian seen moving since stopping
        self.motion.reset()
        self.get_logger().info('Reached crosswalk, stopping and watching for motion')

    def motion_detected(self):
        self.state = WAITING_TO_CROSS
        self.go_time = self.now() + CROSS_DELAY
        self.get_logger().info(f'Pedestrian clear, going in {CROSS_DELAY:.1f}s')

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

    def use_side_camera(self, side, force=False):
        """Turn on the 'right' or 'left' side camera and turn the other one off.
        @param force turn it on even if no clue reading / window needs it (Yoda check)"""
        if side == self.side_camera or (not force and not self.side_clues and not SHOW_SIDE_CAMERA):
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

        if side == 'right' and self.state == OFFROAD:
            self.check_for_yoda(image)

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

        if self.state == DONE:
            return  # stopped once already; send nothing more, so teleop can drive (camera keeps showing)
        if self.state == MOUNTAIN:
            return  # mountain_tick (a timer) drives
        if STOP_AFTER_TUNNEL and self.tunnel_exited and self.tunnel_gone(image):
            return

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
            if (FOLLOW_TUNNEL and self.in_mountain and not self.tunnel_done
                    and self.at_tunnel(image)):
                self.enter_tunnel(image)
            elif (FOLLOW_BRIDGE and self.bridge_clue_seen and not self.bridge_done
                    and self.at_bridge(image)):
                self.enter_bridge(image)
            elif (STOP_AT_PURPLE_2 and not self.purple_2_done
                    and self.check_purple_2_line(image)):
                pass  # stopped at the second purple line
            elif not USE_GRASS_CAMERA or self.grass_camera_stale():
                self.grass_step(image)  # main camera (no grass camera, or its frames stopped)

        elif self.state == BRIDGE:
            self.bridge_step(image)

        elif self.state == TUNNEL:
            self.tunnel_step(image)

        elif self.state == POST_TUNNEL:
            self.post_tunnel_step(image)

        elif self.state == STOPPED_AT_PURPLE_2:
            if not self.aligned:
                self.align_step(image)  # square up to the line first
                return
            if not self.approached:
                self.approach_step(image)  # then creep up to the stop distance
                return
            self.reach_checkpoint(2)  # lined up at the second purple line
            self.cmd_vel_pub.publish(Twist())
            if STOP_AFTER_ALIGN:
                self.get_logger().info('Squared up at the second purple line, staying stopped '
                                       '(STOP_AFTER_ALIGN)', throttle_duration_sec=5.0)
            elif self.now() - self.stop_time >= PURPLE_2_WAIT:
                self.start_offroad()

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

        if moving:
            if not self.ped_seen:
                self.get_logger().info(f'Pedestrian moving ({blob_area}px), waiting for it to stop')
            self.ped_seen = True
            self.still_frames = 0
        else:
            self.still_frames += 1
        self.get_logger().info(f'largest blob: {blob_area}px  still frames: {self.still_frames}'
                               f'{"" if self.ped_seen else " (pedestrian not seen moving yet)"}',
                               throttle_duration_sec=0.5)
        if self.ped_seen and self.still_frames >= PED_STOPPED_FRAMES:
            self.get_logger().info('Pedestrian stopped (on the far side)')
            self.motion_detected()
        elif self.now() - self.stop_time >= PED_MAX_WAIT:
            self.get_logger().warn(f'Waited {PED_MAX_WAIT:.0f}s at the crosswalk, going anyway')
            self.motion_detected()

    def at_crosswalk(self, image):
        return self.reached_line(self.red_line, image)

    def check_purple_line(self, image):
        if self.reached_line(self.purple_line, image):
            self.purple_reached = True
            self.cmd_vel_pub.publish(Twist())
            self.road_speed = LINEAR_SPEED  # roundabout speed only lasts until here
            self.state = STOPPED_AT_PURPLE
            self.purple_stop_time = self.now()
            self.get_logger().info('Purple line reached, stopping')
            self.reach_checkpoint(1)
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

    # ---------- tunnel ----------

    def at_tunnel(self, image):
        """True once the front camera has seen brick on both sides for TUNNEL_FRAMES frames."""
        mask = tunnel_detector.brick_mask(image)
        left, right = tunnel_detector.brick_sides(mask)
        both = left >= tunnel_detector.MIN_SIDE_PX and right >= tunnel_detector.MIN_SIDE_PX
        self.tunnel_frames = self.tunnel_frames + 1 if both else 0
        if left or right:
            self.get_logger().info(f'brick px left {left} right {right}', throttle_duration_sec=1.0)
        return self.tunnel_frames >= TUNNEL_FRAMES

    def enter_tunnel(self, image=None):
        """@param image front camera frame to steer on right away (None: the next frame does)"""
        self.state = TUNNEL  # grass_step only runs in GRASS, so the grass camera stops steering
        self.tunnel_done = True
        self.tunnel_exit_frames = 0
        self.tunnel_exit_armed = False
        self.tunnel_pid.reset()
        self.tunnel_prev_time = None
        self.get_logger().info('Tunnel reached: following the walls')
        if image is not None:
            self.tunnel_step(image)

    def tunnel_gone(self, image):
        """After the tunnel exit: stop for good once no tunnel brick is in view at all.
        Returns True if it just stopped."""
        det = tunnel_detector.detect(image)
        total = det['left_px'] + det['right_px']
        self.tunnel_gone_frames = self.tunnel_gone_frames + 1 if total <= TUNNEL_GONE_PX else 0
        if self.tunnel_gone_frames < TUNNEL_GONE_FRAMES:
            self.get_logger().info(f'After the tunnel: {total} brick px in view', throttle_duration_sec=0.5)
            return False
        self.tunnel_exited = False  # don't check again
        self.cmd_vel_pub.publish(Twist())
        if MOUNTAIN_PATH_AFTER_TUNNEL:
            self.get_logger().info('No tunnel in view any more: driving the mountain path')
            self.start_mountain_path()
        else:
            self.state = DONE
            self.get_logger().info('No tunnel in view any more: stopped. Driver sends nothing from here, '
                                   'so you can take over with teleop (front camera still showing)')
            self.stop_score_timer()
        return True

    def stop_score_timer(self):
        """End of the run: send the stop message (once)."""
        if self.timer_running:
            self.score_pub.publish(String(data=STOP_TIMER_MSG))
            self.timer_running = False
            self.timer_stopped = True
            took = '' if self.run_start is None else f': whole run took {self.sim_now() - self.run_start:.1f}s (sim time)'
            self.get_logger().info(f'=== Score timer stopped{took} ===')

    def start_mountain_path(self):
        self.state = MOUNTAIN
        self.mountain_start = self.sim_now() + MOUNTAIN_START_DELAY
        self.mountain_step = -1
        total = sum(secs for _, _, secs in MOUNTAIN_PATH)
        self.get_logger().info(f'Playing the mountain path ({len(MOUNTAIN_PATH)} steps, {total:.1f}s)')
        self.mountain_timer = self.create_timer(1 / PATH_RATE, self.mountain_tick)
        self.mountain_tick()

    def mountain_tick(self):
        """Timer while MOUNTAIN: send the MOUNTAIN_PATH command for the (sim) time since it started."""
        if self.state != MOUNTAIN:
            return
        t = self.sim_now() - self.mountain_start
        if t < 0:  # MOUNTAIN_START_DELAY: come to rest first
            self.cmd_vel_pub.publish(Twist())
            return
        step_end = 0.0
        for i, (lin, ang, secs) in enumerate(MOUNTAIN_PATH):
            step_end += secs
            if t < step_end:
                break
        else:
            self.destroy_timer(self.mountain_timer)
            self.state = DONE
            self.cmd_vel_pub.publish(Twist())
            self.get_logger().info('Mountain path done: at the top, stopping for good')
            self.stop_score_timer()
            return
        if i != self.mountain_step:
            self.mountain_step = i
            self.get_logger().info(f'Mountain step {i + 1}/{len(MOUNTAIN_PATH)}: linear {lin:+.2f}  '
                                   f'angular {ang:+.2f}  for {secs:.2f}s')
        move = Twist()
        move.linear.x = lin
        move.angular.z = ang
        self.cmd_vel_pub.publish(move)

    # ---------- checkpoints ----------
    def reach_checkpoint(self, number):
        """Note a checkpoint (once, only moving forward) and save it for start_state CHECKPOINT."""
        if number <= self.checkpoint:
            return
        self.checkpoint = number
        self.save_checkpoint(number)
        self.get_logger().info(f'=== Checkpoint {number} reached ===')

    def on_keypress(self, msg):
        """Gazebo key press (runs on a gz transport thread: just set a flag)."""
        if msg.data in (82, 114):  # 'R' / 'r'
            self.respawn_requested = True

    def check_respawn(self):
        """Timer: on R during a run, restart this node from the last checkpoint. A restart (rather
        than resetting dozens of flags, timers and detectors in place) resets all the state."""
        if not self.respawn_requested:
            return
        self.respawn_requested = False
        if self.state == WAITING:
            return  # still starting up (or our own reset): ignore
        saved = self.read_checkpoint()
        self.get_logger().info(f'R pressed: respawning at checkpoint {saved or "none (the start)"}')
        self.cmd_vel_pub.publish(Twist())
        grass_camera.stop_bridge(self.grass_bridge)
        self.grass_bridge = None
        cv2.destroyAllWindows()
        args = [sys.executable] + sys.argv + ['--ros-args', '-p', 'start_state:=CHECKPOINT',
                                              '-p', 'resume:=true']
        self.destroy_node()
        rclpy.try_shutdown()
        os.execv(sys.executable, args)  # same process (ros2 launch keeps tracking it), fresh state

    def save_checkpoint(self, number):
        try:
            with open(CHECKPOINT_FILE, 'w') as f:
                f.write(f'{number}\n')
        except OSError as e:
            self.get_logger().warn(f'Could not save checkpoint {number}: {e}')

    def read_checkpoint(self):
        try:
            with open(CHECKPOINT_FILE) as f:
                return int(f.read().strip() or 0)
        except (OSError, ValueError):
            return 0

    def tunnel_step(self, image):
        """TUNNEL mode (front camera): steer to the midpoint between the brick walls; back to
        GRASS at the exit: total brick px below TUNNEL_EXIT_PX for TUNNEL_EXIT_FRAMES frames,
        once it has been above TUNNEL_EXIT_ARM_PX (so not while still approaching)."""
        det = tunnel_detector.detect(image)
        if det['in_tunnel']:
            self.reach_checkpoint(3)  # tunnel actually in view (brick on both sides)
        total = det['left_px'] + det['right_px']
        if total >= TUNNEL_EXIT_ARM_PX and not self.tunnel_exit_armed:
            self.tunnel_exit_armed = True
            self.get_logger().info(f'In the tunnel ({total} brick px), watching for the exit')
        at_exit = self.tunnel_exit_armed and total < TUNNEL_EXIT_PX
        self.tunnel_exit_frames = self.tunnel_exit_frames + 1 if at_exit else 0
        if self.tunnel_exit_frames >= TUNNEL_EXIT_FRAMES:
            self.tunnel_exited = True
            self.get_logger().info(f'Out of the tunnel ({total} brick px: L {det["left_px"]} R '
                                   f'{det["right_px"]}), {POST_TUNNEL_MODE.lower()} following')
            try:
                cv2.destroyWindow('tunnel')
            except cv2.error:
                pass
            if POST_TUNNEL_MODE == 'LINES':  # two-line grass following on the grass camera
                self.grass_pid.kp = POST_TUNNEL_LINE_KP
                self.grass_speed = POST_TUNNEL_LINE_SPEED
                self.grass_overrides = {}  # same line thresholds as the rest of the grass following
                self.post_tunnel_lines = True
                self.no_line_frames = 0
                self.in_shadow = False
                self.shadow_switch_frames = 0
                self.shadow_frames_left = 0
                # left line only: left line + POST_TUNNEL_HALF_LANE
                self.grass = grass_follower.GrassFollower(POST_TUNNEL_HALF_LANE, GRASS_EMA_ALPHA,
                                                          grass_follower.LEFT_ONLY)
                self.grass_last_turn = 0.0
                self.enter_grass()
                return
            self.state = POST_TUNNEL  # front camera; the grass camera only steers in GRASS
            self.post_tunnel_pid.reset()
            self.post_tunnel_prev_time = None
            self.post_tunnel_step(image)
            return

        left, right = det['left'], det['right']
        if left is not None and right is not None:
            target = (left + right) / 2
            self.tunnel_half = (right - left) / 2
        elif left is not None:
            target = left + self.tunnel_half
        elif right is not None:
            target = right - self.tunnel_half
        else:
            target = None
        cv2.imshow('tunnel', cv2.resize(tunnel_detector.draw_debug(image, det, target), None,
                                        fx=0.6, fy=0.6))
        now = self.now()
        dt = 0.0 if self.tunnel_prev_time is None else now - self.tunnel_prev_time
        self.tunnel_prev_time = now
        move = Twist()
        move.linear.x = TUNNEL_SPEED
        if target is not None:
            error = image.shape[1] // 2 - target  # + = opening left of centre = turn left
            move.angular.z = self.tunnel_pid.update(error, dt)
        else:  # no walls found: go straight, slowly
            move.linear.x *= GRASS_LOST_SPEED_FACTOR
            self.tunnel_pid.reset()
            self.tunnel_prev_time = None
        self.get_logger().info(f'Tunnel: walls {left} {right} target '
                               f'{target if target is None else round(target)} '
                               f'(brick L {det["left_px"]} R {det["right_px"]}, total {total}'
                               f'{"" if self.tunnel_exit_armed else ", exit not armed yet"})',
                               throttle_duration_sec=0.5)
        self.cmd_vel_pub.publish(move)

    def check_shadow(self, image):
        """After the tunnel: shadow mode starts when the median V of the detection band's coloured
        pixels is below POST_TUNNEL_SHADOW_ENTER_V for POST_TUNNEL_SHADOW_FRAMES frames, and lasts
        POST_TUNNEL_SHADOW_HOLD frames, then back to normal. @return True if in shadow mode"""
        if self.in_shadow:
            self.shadow_frames_left -= 1
            if self.shadow_frames_left > 0:
                return True
            self.in_shadow = False
            self.shadow_switch_frames = 0
            self.get_logger().info(f'Shadow mode done ({POST_TUNNEL_SHADOW_HOLD} frames): normal line '
                                   f'V_MIN {grass_detector.V_MIN}')
            return False
        c = grass_detector.settings(**self.grass_overrides)
        top, bottom = grass_detector.band_limits(image.shape[0], c['GRASS_ROW'], c['GRASS_BAND_HEIGHT'])
        hsv = cv2.cvtColor(image[top:bottom], cv2.COLOR_BGR2HSV)
        v = hsv[..., 2][hsv[..., 1] >= 25]  # measure the grass only: skip the grey background (S = 0)
        if v.size == 0:
            return False
        median_v = float(np.median(v))
        self.shadow_switch_frames = self.shadow_switch_frames + 1 if median_v < POST_TUNNEL_SHADOW_ENTER_V else 0
        if self.shadow_switch_frames >= POST_TUNNEL_SHADOW_FRAMES:
            self.in_shadow = True
            self.shadow_frames_left = POST_TUNNEL_SHADOW_HOLD
            self.get_logger().info(f'Shadow (band V {median_v:.0f} for {POST_TUNNEL_SHADOW_FRAMES} '
                                   f'frames): line V_MIN {POST_TUNNEL_SHADOW_V_MIN} for '
                                   f'{POST_TUNNEL_SHADOW_HOLD} frames')
        return self.in_shadow

    def post_tunnel_step(self, image):
        """POST_TUNNEL mode (front camera): steer to the centroid of the grass in POST_TUNNEL_BAND."""
        top, bottom = POST_TUNNEL_BAND
        cx, px, mask = bridge_detector.grass_centroid(image, top, bottom)
        cv2.imshow('post-tunnel', cv2.resize(bridge_detector.draw_debug(image, cx, mask, top, bottom),
                                             None, fx=0.6, fy=0.6))
        now = self.now()
        dt = 0.0 if self.post_tunnel_prev_time is None else now - self.post_tunnel_prev_time
        self.post_tunnel_prev_time = now
        move = Twist()
        move.linear.x = POST_TUNNEL_SPEED
        if cx is not None:
            error = image.shape[1] // 2 - cx  # + = grass left of centre = turn left
            move.angular.z = self.post_tunnel_pid.update(error, dt)
        else:  # no grass in the band: go straight, slowly
            move.linear.x *= GRASS_LOST_SPEED_FACTOR
            self.post_tunnel_pid.reset()
            self.post_tunnel_prev_time = None
        self.get_logger().info(f'After the tunnel: grass centroid '
                               f'{cx if cx is None else round(cx)} ({px} grass px)',
                               throttle_duration_sec=0.5)
        self.cmd_vel_pub.publish(move)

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
            if self.purple_2_line is not None:  # second purple line is at an angle on the bend
                self.purple_2_line.min_row_fraction = PURPLE_2_AFTER_BRIDGE_ROW_FRACTION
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
        self.clue3_camera_phase = 2  # past the road: no more clue 3 camera swaps
        self.use_side_camera('left')  # grass section: right camera off, left camera on
        self.grass_detector = grass_detector.GrassDetector()  # start with a full search
        self.grass_pid.reset()
        self.grass_prev_time = None
        self.grass_lost_since = None
        self.grass_enter_time = self.now()
        if rearm_purple_2 or self.purple_2_line is None:
            self.purple_2_line = line_detector.LineWatcher(
                line_detector.PURPLE, PURPLE_2_STOP_HEIGHT, PURPLE_2_PASS_HEIGHT, PASS_JUMP, PASS_WINDOW)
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
        overrides = self.grass_overrides
        if self.post_tunnel_lines and POST_TUNNEL_SHADOW and self.check_shadow(image):
            overrides = dict(overrides, v_min=POST_TUNNEL_SHADOW_V_MIN,
                             min_contour_area=POST_TUNNEL_SHADOW_MIN_AREA,
                             grass_row=POST_TUNNEL_SHADOW_GRASS_ROW)
        det = self.grass_detector.detect(image, **overrides)
        target, width = self.grass.update(det['left'], det['right'])
        if self.grass.turning:
            self.get_logger().info(f'Grass turn {self.grass.turning}: {self.grass.turning} line left '
                                   f'the image, steering off where it left', throttle_duration_sec=0.5)
        shown = dict(det, right=None) if self.grass.mode == grass_follower.LEFT_ONLY else det  # only what steers
        cv2.imshow('grass', cv2.resize(grass_detector.draw_debug(image, shown, target), None,
                                       fx=0.6, fy=0.6))

        now = self.now()
        dt = 0.0 if self.grass_prev_time is None else now - self.grass_prev_time
        self.grass_prev_time = now
        move = Twist()

        self.no_line_frames = 0 if target is not None else self.no_line_frames + 1

        if target is not None:
            self.grass_lost_since = None
            self.grass_find_until = None  # found: drive normally from now on
            error = image.shape[1] // 2 - target  # + = target left of centre = turn left
            move.linear.x = self.grass_speed
            move.angular.z = self.grass_pid.update(error, dt)
            self.grass_last_turn = move.angular.z
            self.get_logger().info(f'Grass blob filter {det["min_area"]}px', throttle_duration_sec=1.0)
            if width is not None:
                self.get_logger().info(f'Grass lane width {width:.0f}px '
                                       f'(GRASS_HALF_LANE_PX = {GRASS_HALF_LANE_PX})',
                                       throttle_duration_sec=1.0)
        elif self.post_tunnel_lines and self.no_line_frames >= POST_TUNNEL_STRAIGHT_FRAMES:
            # after the tunnel: lines lost -> just keep driving straight until they come back
            move.linear.x = self.grass_speed
            self.get_logger().info(f'No lines for {self.no_line_frames} frames: driving straight',
                                   throttle_duration_sec=0.5)
            self.grass_pid.reset()
            self.grass_prev_time = None
        elif self.grass_find_until is not None and now < self.grass_find_until:
            # just came off the preset path: stand still until the lines are found
            self.get_logger().info('Looking for the grass lines (standing still)',
                                   throttle_duration_sec=0.5)
            self.grass_pid.reset()
            self.grass_prev_time = None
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

    # ---------- second purple line ----------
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
        self.aligned = False
        self.approached = False
        self.align_start = self.now()
        self.align_ok_frames = 0
        self.align_seen_time = None  # when the line was first seen (None = still searching)
        self.align_spun = 0.0        # rad spun clockwise while searching
        self.align_last = self.now()
        self.subscribe_grass_camera()  # needed for the preset path (already on if we came via GRASS)
        self.get_logger().info(f'At the second purple line, stopping, squaring up to it, '
                               f'then path in {PURPLE_2_WAIT:.0f}s')

    def align_step(self, image):
        """At the second purple line: turn on the spot until the line looks level."""
        now = self.now()
        angle, points = line_detector.find_line_angle(image, line_detector.PURPLE, ALIGN_MIN_AREA)
        view = image.copy()
        if points is not None:
            cv2.line(view, points[0], points[1], (0, 255, 255), 2)
            cv2.putText(view, f'{angle:+.1f} deg', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (0, 255, 255), 2)
        cv2.imshow('purple-align', cv2.resize(view, None, fx=0.6, fy=0.6))

        dt, self.align_last = now - self.align_last, now
        move = Twist()
        if angle is None:
            self.align_ok_frames = 0
            move.angular.z = -ALIGN_SEARCH_TURN  # clockwise until the line comes into view
            self.align_spun += ALIGN_SEARCH_TURN * dt
            self.get_logger().info(f'Squaring up: no purple line in view, spinning clockwise '
                                   f'({math.degrees(self.align_spun):.0f} deg so far)',
                                   throttle_duration_sec=0.5)
        else:
            if self.align_seen_time is None:
                self.align_seen_time = now
                self.get_logger().info(f'Purple line found after spinning '
                                       f'{math.degrees(self.align_spun):.0f} deg, squaring up')
            if abs(angle) <= ALIGN_TOLERANCE:
                self.align_ok_frames += 1
            else:
                self.align_ok_frames = 0
                # + angle = turned left of square = turn right (negative), unless flipped
                turn = ALIGN_KP * angle * (1 if ALIGN_FLIP else -1)
                move.angular.z = math.copysign(min(max(abs(turn), ALIGN_MIN_TURN), ALIGN_MAX_TURN), turn)
        self.cmd_vel_pub.publish(move)
        if angle is not None:
            self.get_logger().info(f'Squaring up: purple line at {angle:+.1f} deg, '
                                   f'turning {move.angular.z:+.2f} rad/s', throttle_duration_sec=0.5)

        if self.align_seen_time is None:
            timed_out = self.align_spun > ALIGN_SEARCH_MAX * 2 * math.pi
        else:
            timed_out = now - self.align_seen_time > ALIGN_MAX_TIME
        if self.align_ok_frames >= ALIGN_FRAMES or timed_out:
            self.cmd_vel_pub.publish(Twist())
            self.aligned = True
            self.stop_time = now  # the wait starts from here
            try:
                cv2.destroyWindow('purple-align')
            except cv2.error:
                pass
            if timed_out:
                self.get_logger().warn('Could not square up (' + (
                    f'no purple line in {ALIGN_SEARCH_MAX:g} full turn(s)' if self.align_seen_time is None
                    else f'not level after {ALIGN_MAX_TIME:.0f}s, line at {angle}') + '), carrying on')
                self.approached = True  # nothing to creep up to
            else:
                self.get_logger().info(f'Square to the purple line ({angle:+.1f} deg)')
                self.approach_start = now
                self.approach_lost = 0

    def approach_step(self, image):
        """After squaring up: creep forward, staying square, until the line is at the stop height."""
        now = self.now()
        height = line_detector.find_line(image, line_detector.PURPLE, self.purple_2_line.min_row_fraction)
        angle, _ = line_detector.find_line_angle(image, line_detector.PURPLE, ALIGN_MIN_AREA)
        move = Twist()
        done = None  # reason the approach is over
        if height is None or angle is None:
            self.approach_lost += 1
            if self.approach_lost >= APPROACH_LOST_FRAMES:
                done = 'lost the line'
        elif height <= PURPLE_2_STOP_HEIGHT:
            done = f'line {height}px above bottom'
        else:
            self.approach_lost = 0
            move.linear.x = APPROACH_SPEED
            turn = ALIGN_KP * angle * (1 if ALIGN_FLIP else -1)  # keep square while creeping
            move.angular.z = max(-ALIGN_MAX_TURN, min(ALIGN_MAX_TURN, turn))
            self.get_logger().info(f'Creeping up: line {height}px above bottom (stop at '
                                   f'{PURPLE_2_STOP_HEIGHT}), {angle:+.1f} deg',
                                   throttle_duration_sec=0.5)
        if done is None and now - self.approach_start > APPROACH_MAX_TIME:
            done = f'{APPROACH_MAX_TIME:.0f}s limit'
        if done is None:
            self.cmd_vel_pub.publish(move)
            return
        self.cmd_vel_pub.publish(Twist())
        self.approached = True
        self.stop_time = now  # the wait starts from here
        self.get_logger().info(f'At the stop distance ({done})')
        if angle is not None and abs(angle) > 2 * ALIGN_TOLERANCE:
            self.get_logger().info(f'Off square after creeping ({angle:+.1f} deg), squaring up again')
            self.aligned = False  # square up once more (approached stays True)
            self.align_seen_time = now
            self.align_ok_frames = 0
            self.align_last = now

    # ---------- off-road preset path ----------
    def start_offroad(self):
        self.state = OFFROAD
        self.path_start = self.sim_now()
        self.path_step = -1
        self.path_line_frames = 0
        self.path_detector = grass_detector.GrassDetector()  # fresh: full search, no old lines
        self.yoda_checking = False     # stopped after YODA_CHECK_AFTER_STEP, watching for Yoda
        self.yoda_check_done = False
        self.yoda_check_start = None   # sim time the stop started
        self.yoda_last_motion = None   # sim time Yoda was last seen moving (None = not seen)
        self.yoda_side_before = None   # side camera to switch back to after the check
        self.yoda_motion = MotionDetector(min_blob_area=YODA_MOTION_MIN_AREA)
        total = sum(secs for _, _, secs in PRESET_PATH)
        self.get_logger().info(f'Playing the preset path ({len(PRESET_PATH)} steps, {total:.1f}s), '
                               f'grass lines from step {PATH_LINES_FROM_STEP}')
        self.path_timer = self.create_timer(1 / PATH_RATE, self.path_tick)
        self.path_tick()

    def on_clock(self, msg):
        self.sim_time = msg.clock.sec + msg.clock.nanosec / 1e9

    def sim_now(self):
        """Sim time in seconds (from /clock), or the wall clock if /clock hasn't arrived."""
        if self.sim_time is None:
            self.get_logger().warn('No /clock: preset path timed on the wall clock',
                                   throttle_duration_sec=5.0)
            return self.now()
        return self.sim_time

    def path_tick(self):
        """Timer while OFFROAD: send the PRESET_PATH command for the time since it started."""
        if self.state != OFFROAD:
            return
        if self.yoda_checking:  # stopped, watching for Yoda (check_for_yoda decides when to go)
            self.cmd_vel_pub.publish(Twist())
            if self.sim_now() - self.yoda_check_start > YODA_MAX_WAIT:
                self.get_logger().warn(f'Yoda check: still not clear after {YODA_MAX_WAIT:.0f}s, '
                                       'carrying on')
                self.finish_yoda_check()
            return
        t = self.sim_now() - self.path_start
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
        if (YODA_CHECK_AFTER_STEP is not None and not self.yoda_check_done
                and i >= YODA_CHECK_AFTER_STEP):  # the check step is finished: stop and look
            self.start_yoda_check()
            return
        if PATH_STOP_AFTER_STEP is not None and i >= PATH_STOP_AFTER_STEP:  # testing stop: before the hand-overs
            self.cmd_vel_pub.publish(Twist())
            self.destroy_timer(self.path_timer)
            self.path_timer = None
            self.state = PATH_STOPPED  # no state code drives in PATH_STOPPED, so it stays put
            self.get_logger().info(f'Stopping after path step {PATH_STOP_AFTER_STEP}/'
                                   f'{len(PRESET_PATH)} (PATH_STOP_AFTER_STEP)')
            return
        if PATH_TUNNEL_AFTER_STEP is not None and i >= PATH_TUNNEL_AFTER_STEP:
            self.get_logger().info(f'Path step {PATH_TUNNEL_AFTER_STEP}/{len(PRESET_PATH)} done, '
                                   f'at the tunnel: starting tunnel following')
            self.cmd_vel_pub.publish(Twist())
            self.destroy_timer(self.path_timer)
            self.path_timer = None
            self.in_mountain = True
            self.enter_tunnel()  # front camera frames steer from the next one on
            return
        if PATH_GRASS_AFTER_STEP is not None and i >= PATH_GRASS_AFTER_STEP:
            self.get_logger().info(f'Path step {PATH_GRASS_AFTER_STEP}/{len(PRESET_PATH)} done, '
                                   f'back to grass line following (mountain: kp '
                                   f'{MOUNTAIN_GRASS_KP}, speed {MOUNTAIN_GRASS_SPEED})')
            self.grass_pid.kp = MOUNTAIN_GRASS_KP
            self.grass_speed = MOUNTAIN_GRASS_SPEED
            # fresh follower: no line memory / turn hold left over from before the path
            self.grass = grass_follower.GrassFollower(GRASS_HALF_LANE_PX, GRASS_EMA_ALPHA, GRASS_MODE)
            self.cmd_vel_pub.publish(Twist())  # stop: don't coast on step 14's forward command
            self.leave_offroad()
            self.grass_find_until = self.now() + MOUNTAIN_GRASS_FIND_TIME  # stand still until lines
            return
        if i != self.path_step:
            self.path_step = i
            self.get_logger().info(f'Path step {i + 1}/{len(PRESET_PATH)}: linear {lin:+.2f}  '
                                   f'angular {ang:+.2f}  for {secs:.2f}s')
            if i + 1 == YODA_CHECK_AFTER_STEP and self.yoda_side_before is None:
                # right camera on now, so its frames are coming in when the check starts
                self.yoda_side_before = self.side_camera
                self.use_side_camera('right', force=True)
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

    def start_yoda_check(self):
        """Stop where the path is (it's frozen until finish_yoda_check) and watch for Yoda."""
        self.cmd_vel_pub.publish(Twist())
        self.yoda_checking = True
        self.yoda_check_start = self.sim_now()
        self.yoda_last_motion = None
        self.yoda_gone_frames = 0
        self.yoda_gone_since = None  # sim time Yoda went off the screen (None = not gone yet)
        self.yoda_motion.reset()
        self.get_logger().info(f'Path step {YODA_CHECK_AFTER_STEP} done: stopped, checking the '
                               f'right camera for Yoda')

    def check_for_yoda(self, image):
        """Right camera frames while stopped for the Yoda check: go once it's quiet."""
        if not self.yoda_checking:
            return
        moving, area, view = self.yoda_motion.update(image)
        if view is not None:
            cv2.imshow('yoda-motion', view)
        now = self.sim_now()
        if now - self.yoda_check_start < SETTLE_TIME:
            return  # robot still rocking from the stop; keep updating the previous frame
        if moving:
            if self.yoda_last_motion is None:
                self.get_logger().info(f'Yoda moving nearby ({area}px), waiting until it is off the screen')
            elif self.yoda_gone_since is not None:
                self.get_logger().info(f'Yoda back on the screen ({area}px), waiting again')
            self.yoda_last_motion = now
            self.yoda_gone_frames = 0
            self.yoda_gone_since = None
        elif self.yoda_last_motion is not None:
            self.yoda_gone_frames += 1
            if self.yoda_gone_frames == YODA_GONE_FRAMES:
                self.yoda_gone_since = now
                self.get_logger().info(f'Yoda off the screen, going in {YODA_AFTER_GONE:g}s')

        if self.yoda_last_motion is not None:  # Yoda was seen: go once it's gone + YODA_AFTER_GONE
            self.get_logger().info(f'Yoda check: largest moving blob {area}px, '
                                   f'{self.yoda_gone_frames} frames without motion',
                                   throttle_duration_sec=0.5)
            if self.yoda_gone_since is not None and now - self.yoda_gone_since >= YODA_AFTER_GONE:
                self.get_logger().info('Yoda gone, carrying on with the path')
                self.finish_yoda_check()
            return
        quiet = now - (self.yoda_check_start + SETTLE_TIME)
        self.get_logger().info(f'Yoda check: largest moving blob {area}px, quiet for {quiet:.1f}/'
                               f'{YODA_CLEAR_TIME:.1f}s', throttle_duration_sec=0.5)
        if quiet >= YODA_CLEAR_TIME:
            self.get_logger().info('No Yoda nearby, carrying on with the path')
            self.finish_yoda_check()

    def finish_yoda_check(self):
        self.path_start += self.sim_now() - self.yoda_check_start  # resume where the path stopped
        self.yoda_checking = False
        self.yoda_check_done = True
        if self.yoda_side_before is not None:
            self.use_side_camera(self.yoda_side_before)
            self.yoda_side_before = None
        try:
            cv2.destroyWindow('yoda-motion')
        except cv2.error:
            pass

    def leave_offroad(self):
        """End of the preset path, however it ends (PATH_GRASS_AFTER_STEP, grass lines found,
        or the last step done): back to grass following, now watching for the tunnel."""
        self.in_mountain = True
        if self.path_timer is not None:
            self.destroy_timer(self.path_timer)
            self.path_timer = None
        self.grass_last_turn = 0.0  # don't reuse a steer from before the path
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
        if (not self.roundabout_clue_seen and self.clue2_time is not None
                and self.now() - self.clue2_time >= ROUNDABOUT_ARM_AFTER_CLUE2):
            self.roundabout_clue_seen = True
            self.get_logger().info(f'Now watching for the roundabout ({ROUNDABOUT_ARM_AFTER_CLUE2:g}s '
                                   f'after clue 2, clue 3 not in yet)')
        return STOP_AT_ROUNDABOUT and self.roundabout_clue_seen and not self.roundabout_done

    def at_roundabout(self, image):
        width = lane_detector.min_road_width(image)
        self.wide_frames = self.wide_frames + 1 if width >= ROUNDABOUT_WIDTH else 0
        self.width_peak = max(self.width_peak, width)
        if self.now() - self.width_log_time >= 0.5:  # log the widest reading of each half second
            self.get_logger().info(f'Width band max {self.width_peak}px in the last 0.5s '
                                   f'(roundabout at {ROUNDABOUT_WIDTH})')
            self.width_peak = 0
            self.width_log_time = self.now()
        return self.wide_frames >= ROUNDABOUT_FRAMES

    def stop_at_roundabout(self):
        self.cmd_vel_pub.publish(Twist())
        self.state = STOPPED_AT_ROUNDABOUT
        self.roundabout_done = True
        self.roundabout_stop_time = self.now()
        self.truck_motion.reset()
        self.truck_left_frames = 0
        self.get_logger().info('Road widened: reached roundabout, stopping')

    def watch_for_truck(self, image):
        moving, blob_area, view = self.truck_motion.update(image)
        if view is not None:
            cv2.imshow('motion', view)

        now = self.now()
        waited = now - self.roundabout_stop_time
        if waited < SETTLE_TIME:
            return  # robot still settling; keep updating the previous frame

        side = None
        if moving and self.truck_motion.last_blob_x is not None:
            side = 'left' if self.truck_motion.last_blob_x < image.shape[1] // 2 else 'right'
        self.truck_left_frames = self.truck_left_frames + 1 if side == 'left' else 0
        self.get_logger().info(f'Truck check: largest blob {blob_area}px, truck '
                               f'{"on the " + side if side else "not moving in view"}, '
                               f'waiting for it on the left', throttle_duration_sec=0.5)

        if self.truck_left_frames >= TRUCK_LEFT_FRAMES:
            self.get_logger().info('Truck on the left, going')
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
        if self.clue3_camera_phase == 1:  # into the roundabout: right camera back for clue 4
            self.clue3_camera_phase = 2
            self.get_logger().info('Into the roundabout: right camera on, left off (for clue 4)')
            self.use_side_camera('right')
        self.road_speed = ROUNDABOUT_SPEED
        self.get_logger().info(f'Leaving roundabout stop at {ROUNDABOUT_SPEED:.2f} m/s: '
                               f'{ROUNDABOUT_STRAIGHT_FRAMES} frames of normal following, then keeping left')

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
        move.linear.x = CROSS_SPEED if self.now() < self.boost_until else self.road_speed
        move.angular.z = self.pid.update(error, dt)
        if keep_left:
            move.angular.z = max(-KEEP_LEFT_MAX_TURN, min(KEEP_LEFT_MAX_TURN, move.angular.z))
        self.cmd_vel_pub.publish(move)
        return width


def main(args=None):
    # handle Ctrl+C ourselves (like the NPC nodes) so ROS is still up in the cleanup below and the
    # stop / stop-timer messages can still be sent
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    node = DriverNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            node.cmd_vel_pub.publish(Twist())
            if node.timer_running:
                node.stop_score_timer()  # run interrupted: stop the timer so the next start counts
                time.sleep(0.3)  # let the messages go out before the node is destroyed
        except Exception:  # ROS already shut down: can't publish any more
            pass
        grass_camera.stop_bridge(node.grass_bridge)
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
