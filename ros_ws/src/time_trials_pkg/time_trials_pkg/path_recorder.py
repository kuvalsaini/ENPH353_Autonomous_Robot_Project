#!/usr/bin/env python3
"""
Record a path driven by hand, from wherever the robot is now (no teleport, sends nothing).

Every /cmd_vel you send (e.g. from teleop_twist_keyboard) is recorded with the robot's
odometry. On Ctrl+C it prints the drive as a PRESET_PATH-style list of
(linear, angular, seconds) steps and saves it to RECORDED_PATH_FILE, along with the
robot's Gazebo pose at the start and end.

Stop driver_node first: it would keep sending its own commands.
    terminal 1: ros2 run time_trials_pkg path_recorder
    terminal 2: ros2 run teleop_twist_keyboard teleop_twist_keyboard
Recording starts with your first move. Stop with k, then Ctrl+C the recorder.
Odometry distances in the comments are 2.5x too big (the diff drive plugin's wheel radius
is wrong); the commands and times replay exactly what you drove.
"""

import math
import os
import re
import subprocess
import time

import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node
from tf2_msgs.msg import TFMessage

RECORDED_PATH_FILE = os.path.expanduser('~/ENPH353_Autonomous_Robot_Project/recorded_path.txt')
WORLD = 'fast_world'


def gazebo_pose(model='my_robot'):
    """(x, y, yaw) of a model from Gazebo's pose topic, or None if it can't be read."""
    try:
        out = subprocess.run(['gz', 'topic', '-e', '-n', '1', '-t', f'/world/{WORLD}/pose/info'],
                             capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    m = re.search(rf'name: "{model}"\s*id: \d+\s*position \{{([^}}]*)\}}\s*orientation \{{([^}}]*)\}}', out)
    if not m:
        return None

    def val(block, key):
        found = re.search(rf'{key}: ([-0-9.e]+)', block)
        return float(found.group(1)) if found else 0.0
    x, y = val(m.group(1), 'x'), val(m.group(1), 'y')
    qx, qy, qz, qw = (val(m.group(2), k) for k in ('x', 'y', 'z', 'w'))
    return x, y, math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))


class PathRecorder(Node):
    def __init__(self):
        super().__init__('path_recorder')
        self.events = []  # (time, linear, angular, odom pose or None), one per command change
        self.pose = None  # latest (x, y, yaw) from odom -> base_footprint
        self.start_pose = gazebo_pose()
        self.create_subscription(Twist, '/cmd_vel', self.record_cmd, 10)
        self.create_subscription(TFMessage, '/tf', self.record_tf, 10)
        self.get_logger().info(f'Robot at {self.fmt(self.start_pose)}. Drive with '
                               'teleop_twist_keyboard; recording starts with your first move. '
                               'Stop with k, then Ctrl+C here to save.')

    @staticmethod
    def fmt(pose):
        return 'unknown' if pose is None else f'({pose[0]:.3f}, {pose[1]:.3f}, {pose[2]:.4f})'

    def record_tf(self, msg):
        for t in msg.transforms:
            if t.header.frame_id == 'odom':
                q = t.transform.rotation
                yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
                self.pose = (t.transform.translation.x, t.transform.translation.y, yaw)

    def record_cmd(self, msg):
        cmd = (round(msg.linear.x, 3), round(msg.angular.z, 3))
        if not self.events and cmd == (0.0, 0.0):
            return  # you haven't moved yet
        if self.events and self.events[-1][1:3] == cmd:
            return  # same command repeated (key held down)
        if not self.events:
            self.get_logger().info('Recording started')
        self.events.append((time.monotonic(), *cmd, self.pose))
        self.get_logger().info(f'linear {cmd[0]:+.2f}  angular {cmd[1]:+.2f}')

    def steps(self):
        """Recording -> [[linear, angular, seconds, odom distance m, odom turn deg]]."""
        end = (time.monotonic(), 0.0, 0.0, self.pose)
        steps = []
        for (t0, lin, ang, p0), (t1, _, _, p1) in zip(self.events, self.events[1:] + [end]):
            dist = turn = None
            if p0 is not None and p1 is not None:
                dist = math.hypot(p1[0] - p0[0], p1[1] - p0[1]) * (1 if lin >= 0 else -1)
                turn = math.degrees(math.atan2(math.sin(p1[2] - p0[2]), math.cos(p1[2] - p0[2])))
            steps.append([lin, ang, t1 - t0, dist, turn])
        while steps and steps[-1][:2] == [0.0, 0.0]:
            steps.pop()  # the final stop
        return steps

    def save(self):
        if not self.events:
            print('\nNothing recorded.', flush=True)
            return
        end_pose = gazebo_pose()
        lines = [f'# recorded by path_recorder; start pose (x, y, yaw) {self.fmt(self.start_pose)}, '
                 f'end pose {self.fmt(end_pose)}',
                 'RECORDED_PATH = [  # (linear m/s, angular rad/s, seconds)']
        for i, (lin, ang, secs, dist, turn) in enumerate(self.steps(), 1):
            odom = '' if dist is None else f'  # {i:<2} odom: {dist:+.2f} m, {turn:+.0f} deg'
            lines.append(f'    ({lin}, {ang}, {secs:.2f}),{odom}')
        lines.append(']')
        text = '\n'.join(lines)
        with open(RECORDED_PATH_FILE, 'w') as f:
            f.write(text + '\n')
        print('\n' + text + f'\n\nSaved to {RECORDED_PATH_FILE}', flush=True)


def main(args=None):
    rclpy.init(args=args)
    node = PathRecorder()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.save()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
