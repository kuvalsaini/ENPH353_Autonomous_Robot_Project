"""Read clue boards from an image or a ROS2 camera; never sends motor commands."""
import argparse
import time
from pathlib import Path
import cv2
import numpy as np

CATEGORIES = ['SIZE', 'VICTIM', 'CRIME', 'TIME', 'PLACE', 'MOTIVE', 'WEAPON', 'BANDIT']
CHARACTERS = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 '
MAX_CHARS = 12
DEFAULT_PITCH = 50.40625  # character advance, measured from the Colab font


def default_models_dir():
    """models/ installed with time_trials_pkg (share/time_trials_pkg/models)."""
    from ament_index_python.packages import get_package_share_directory
    return Path(get_package_share_directory('time_trials_pkg')) / 'models'


def order_corners(q):
    q = np.asarray(q, dtype=np.float32).reshape(4, 2)
    # Order around centroid, then rotate to top-left. Camera roll is assumed small.
    center = q.mean(axis=0)
    q = q[np.argsort(np.arctan2(q[:, 1]-center[1], q[:, 0]-center[0]))]
    return np.roll(q, -int(np.argmin(q.sum(axis=1))), axis=0)


def find_boards(frame, min_area=1500):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (105, 65, 40), (145, 255, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    boards = []
    if hierarchy is None:
        return boards
    for i, c in enumerate(contours):
        parent = hierarchy[0, i, 3]
        area = cv2.contourArea(c)
        if parent < 0 or area < min_area or cv2.contourArea(contours[parent]) < area*1.05:
            continue
        hull = cv2.convexHull(c)
        quad = cv2.approxPolyDP(hull, .025*cv2.arcLength(hull, True), True)
        if len(quad) != 4 or not cv2.isContourConvex(quad):
            continue
        q = order_corners(quad)
        if min(np.linalg.norm(q - np.roll(q, 1, axis=0), axis=1)) < 20:
            continue
        boards.append((area, q))
    return [q for _, q in sorted(boards, key=lambda x: x[0], reverse=True)]


def rectify_banner(frame, corners):
    # Inner printed banner, NOT the outside blue border.
    dst = np.float32([[0, 0], [599, 0], [599, 399], [0, 399]])
    return cv2.warpPerspective(frame, cv2.getPerspectiveTransform(corners, dst), (600, 400))


def prepare_inputs(banner, pitch):
    gray = cv2.cvtColor(banner, cv2.COLOR_BGR2GRAY)
    # These are the generator's original crops, expressed in banner coordinates.
    category = gray[25:125, 250:600]
    clue = gray[245:350, 25:600]
    cat_input = cv2.resize(category, (96, 32)).astype(np.float32)[None, :, :, None] / 255
    # Start at x=30 on the banner, i.e. x=5 inside the clue crop.
    # Pad missing right-hand slots with estimated background, not black pixels.
    required = round(5 + MAX_CHARS*pitch)
    if required > clue.shape[1]:
        bg = int(np.median(clue))
        clue = cv2.copyMakeBorder(clue, 0, 0, 0, required-clue.shape[1], cv2.BORDER_CONSTANT, value=bg)
    slots = []
    for i in range(MAX_CHARS):
        x1, x2 = round(5+i*pitch), round(5+(i+1)*pitch)
        slots.append(cv2.resize(clue[:, x1:x2], (32, 32)))
    char_input = np.asarray(slots, dtype=np.float32)[..., None] / 255
    return cat_input, char_input


def remove_border_artifacts(character_input):
    cleaned = character_input.copy()
    for i in range(len(cleaned)):
        img = cleaned[i].squeeze()
        background = np.median(img)
        dark_pixels = img < background - 0.08
        if np.max(np.mean(dark_pixels, axis=0)) > 0.90:
            cleaned[i] = background
    return cleaned


class Reader:
    def __init__(self, models=None, pitch=DEFAULT_PITCH):
        from tensorflow import keras
        models = Path(models) if models else default_models_dir()
        self.category = keras.models.load_model(models/'category_cnn_v4.keras', compile=False)
        self.character = keras.models.load_model(models/'character_cnn_v4.keras', compile=False)
        self.pitch = pitch

    def read(self, banner):
        category, chars = prepare_inputs(banner, self.pitch)
        chars = remove_border_artifacts(chars)
        cp = np.asarray(self.category(category, training=False))[0]
        pp = np.asarray(self.character(chars, training=False))
        indices = pp.argmax(axis=1)
        text = ''.join(CHARACTERS[i] for i in indices).rstrip()
        return CATEGORIES[int(cp.argmax())], text, float(cp.max()), float(pp.max(axis=1).min())


def process(frame, reader, min_area):
    display = frame.copy()
    for q in find_boards(frame, min_area)[:2]:
        banner = rectify_banner(frame, q)
        category, clue, cat_conf, char_conf = reader.read(banner)
        message = f'{category}: {clue} | cat={cat_conf:.2f} min-slot={char_conf:.2f}'
        print(message, flush=True)
        cv2.polylines(display, [q.astype(np.int32)], True, (0, 255, 0), 2)
        x, y = q.min(axis=0).astype(int)
        cv2.putText(display, f'{category}: {clue}', (max(0, x), max(20, y-8)), cv2.FONT_HERSHEY_SIMPLEX, .55, (0,255,0), 2)
        cv2.imshow('Rectified banner', cv2.resize(banner, (450, 300)))
    cv2.imshow('Clue reader', display)
    return cv2.waitKey(1) & 255


def live(args, reader):
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image
    from rclpy.executors import ExternalShutdownException
    from cv_bridge import CvBridge

    class CameraNode(Node):
        def __init__(self):
            super().__init__('clue_reader_test')
            self.bridge = CvBridge()
            self.last = 0.0
            qos = qos_profile_sensor_data
            qos.depth = 1
            self.sub = self.create_subscription(Image, args.topic, self.callback, qos)
            self.get_logger().info(f'Listening to {args.topic}; press q in viewer or Ctrl+C to quit')

        def callback(self, msg):
            now = time.monotonic()
            if now-self.last < 1/args.hz:
                return
            self.last = now
            frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            if process(frame, reader, args.min_area) == ord('q'):
                rclpy.try_shutdown()

    rclpy.init()
    node = CameraNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
        cv2.destroyAllWindows()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--image', type=Path)
    mode.add_argument('--topic')
    p.add_argument('--models', type=Path, default=None, help='Defaults to the models installed with time_trials_pkg.')
    p.add_argument('--pitch', type=float, default=DEFAULT_PITCH, help='Character advance; defaults to the measured Colab font pitch. Override to calibrate.')
    p.add_argument('--min-area', type=float, default=1500)
    p.add_argument('--hz', type=float, default=2)
    args = p.parse_args()
    if args.hz <= 0 or (args.pitch is not None and args.pitch <= 0):
        p.error('hz and pitch must be positive')
    pitch = args.pitch
    print(f'Character pitch: {pitch:.2f} pixels')
    reader = Reader(args.models, pitch)
    if args.image:
        frame = cv2.imread(str(args.image))
        if frame is None:
            p.error(f'Cannot open {args.image}')
        if not find_boards(frame, args.min_area):
            print('No complete banner found. Try a closer, unobstructed view.')
        process(frame, reader, args.min_area)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    else:
        live(args, reader)

if __name__ == '__main__':
    main()
