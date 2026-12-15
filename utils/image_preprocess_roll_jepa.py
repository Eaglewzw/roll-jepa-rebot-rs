import cv2
import numpy as np

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
SUPPORTED_CAMERAS = ("agentview", "robot0_eye_in_hand")


def rotate_libero_rgb(rgb, camera_name):
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"Expected HWC RGB image, got {rgb.shape}")
    if camera_name == "agentview":
        return np.ascontiguousarray(rgb[::-1, ::-1])
    if camera_name == "robot0_eye_in_hand":
        return np.ascontiguousarray(rgb)
    raise ValueError(f"Unsupported camera: {camera_name}")


def encode_rgb_png(rgb):
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    success, encoded = cv2.imencode(".png", bgr)
    if not success:
        raise ValueError("PNG encoding failed")
    return encoded.reshape(-1)


def decode_rgb_png(buffer):
    array = np.frombuffer(buffer, dtype=np.uint8)
    bgr = cv2.imdecode(array, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("PNG decoding failed")
    return np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def resize_rgb(rgb, image_size):
    width, height = image_size
    if (rgb.shape[1], rgb.shape[0]) == (width, height):
        return np.ascontiguousarray(rgb)
    shrinking = width <= rgb.shape[1] and height <= rgb.shape[0]
    interpolation = cv2.INTER_AREA if shrinking else cv2.INTER_LINEAR
    return cv2.resize(rgb, (width, height), interpolation=interpolation)


def normalize_rgb(rgb, image_size=(224, 224)):
    rgb = resize_rgb(rgb, image_size)
    image = rgb.astype(np.float32) / 255.0
    image = (image - IMAGENET_MEAN) / IMAGENET_STD
    return np.ascontiguousarray(image.transpose(2, 0, 1))


def prepare_libero_rgb(rgb, camera_name, image_size=(224, 224), rotate=False):
    if rotate:
        rgb = rotate_libero_rgb(rgb, camera_name)
    return normalize_rgb(rgb, image_size)


def prepare_libero_rgb_uint8(rgb, camera_name, image_size=(224, 224), rotate=False):
    if rotate:
        rgb = rotate_libero_rgb(rgb, camera_name)
    rgb = resize_rgb(rgb, image_size)
    return np.ascontiguousarray(rgb.transpose(2, 0, 1))
