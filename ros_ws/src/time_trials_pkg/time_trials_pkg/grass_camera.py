"""Bridge for the wide-angle grass camera (Gazebo -> ROS).

The camera is defined in my_robot_pkg (grass_camera_link, 130 deg FOV). Its
images only reach ROS through this bridge, configured lazy (config/
grass_camera_bridge.yaml): the bridge only subscribes to Gazebo while a ROS
node is subscribed to the topic, so Gazebo doesn't render the camera the rest
of the time. (lazy has to be set in the config file; -p lazy:=true is ignored.)

The bridge is tied to the process that started it: if that process dies in any
way (Ctrl+C, kill -9, terminal closed), the kernel sends the bridge SIGTERM, so
no bridges are left running in the background.
"""

import ctypes
import os
import signal
import subprocess

TOPIC = '/grass_camera/image_raw'
_PR_SET_PDEATHSIG = 1


def _die_with_parent():
    """Runs in the child before exec: own process group, and SIGTERM when the parent dies."""
    os.setsid()
    ctypes.CDLL('libc.so.6', use_errno=True).prctl(_PR_SET_PDEATHSIG, signal.SIGTERM)


def start_bridge():
    """Start the lazy bridge for the grass camera. @return the process (stop with stop_bridge)."""
    from ament_index_python.packages import get_package_prefix, get_package_share_directory
    config = os.path.join(get_package_share_directory('time_trials_pkg'), 'config',
                          'grass_camera_bridge.yaml')
    # run the bridge executable directly (not through `ros2 run`), so the process we
    # start IS the bridge and the die-with-parent signal reaches it
    exe = os.path.join(get_package_prefix('ros_gz_bridge'), 'lib', 'ros_gz_bridge',
                       'parameter_bridge')
    return subprocess.Popen(
        [exe, '--ros-args', '-p', f'config_file:={config}', '-r', '__node:=grass_camera_bridge'],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        preexec_fn=_die_with_parent)


def stop_bridge(process):
    """Stop the bridge started by start_bridge: terminate its process group,
    then force-kill anything still left after 3 s."""
    if process is None:
        return
    import time
    pgid = process.pid  # setsid made it its own process group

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
        process.poll()  # reap it once it has exited
        time.sleep(0.1)
    if group_alive():
        try:
            os.killpg(pgid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    process.poll()
