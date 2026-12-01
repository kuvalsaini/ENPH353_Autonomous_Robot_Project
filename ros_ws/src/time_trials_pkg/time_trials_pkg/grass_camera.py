"""Bridge for the wide-angle grass camera (Gazebo -> ROS).

The camera is defined in my_robot_pkg (grass_camera_link, 130 deg FOV). Its
images only reach ROS through this bridge, configured lazy (config/
grass_camera_bridge.yaml): the bridge only subscribes to Gazebo while a ROS
node is subscribed to the topic, so Gazebo doesn't render the camera the rest
of the time. (lazy has to be set in the config file; -p lazy:=true is ignored.)
"""

import os
import signal
import subprocess

TOPIC = '/grass_camera/image_raw'


def start_bridge():
    """Start the lazy bridge for the grass camera. @return the process (stop with stop_bridge)."""
    from ament_index_python.packages import get_package_share_directory
    config = os.path.join(get_package_share_directory('time_trials_pkg'), 'config',
                          'grass_camera_bridge.yaml')
    return subprocess.Popen(
        ['ros2', 'run', 'ros_gz_bridge', 'parameter_bridge',
         '--ros-args', '-p', f'config_file:={config}', '-r', '__node:=grass_camera_bridge'],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        start_new_session=True)  # own process group, so stop_bridge can end ros2 run and its child


def stop_bridge(process):
    """Stop the bridge started by start_bridge: terminate its whole process group
    (ros2 run + the bridge), then force-kill anything still left after 3 s."""
    if process is None:
        return
    import time
    pgid = process.pid  # start_new_session made it its own process group

    def group_alive():
        try:
            os.killpg(pgid, 0)
            return True
        except ProcessLookupError:
            return False

    try:
        os.killpg(pgid, signal.SIGTERM)  # the bridge ignores SIGINT when run in the background
    except ProcessLookupError:
        return
    end = time.time() + 3
    while group_alive() and time.time() < end:
        process.poll()  # reap ros2 run if it has exited
        time.sleep(0.1)
    if group_alive():
        try:
            os.killpg(pgid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    process.poll()
