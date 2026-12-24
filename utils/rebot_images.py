"""ReBot camera geometry, applied before the unmodified Roll-JEPA input pipeline."""
import cv2
import numpy as np

from utils.image_preprocess_roll_jepa import prepare_libero_rgb_uint8, resize_rgb as resize_content


def letterbox_rect(source_size, image_size):
    """Return centered (x, y, width, height). Both sizes are (width, height)."""
    w, h = source_size
    width, height = image_size
    if min(w, h, width, height) <= 0:
        raise ValueError("Expected positive image sizes")
    scale = min(width / w, height / h)
    w, h = max(1, round(w * scale)), max(1, round(h * scale))
    return (width - w) // 2, (height - h) // 2, w, h


def resize_rgb(rgb, image_size, mode="letterbox"):
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError("Expected uint8 HWC RGB")
    if mode != "letterbox":
        raise ValueError("ReBot requires LetterBox")
    width, height = image_size
    x, y, w, h = letterbox_rect(rgb.shape[1::-1], image_size)
    content = resize_content(rgb, (w, h))
    if (w, h) == (width, height):
        return content
    return cv2.copyMakeBorder(content, y, height-h-y, x, width-w-x,
                              cv2.BORDER_CONSTANT, value=(114, 114, 114))


def prepare_camera(rgb, camera, image_size):
    """Live 4:3 or previously letterboxed HDF5 RGB to the upstream CHW format."""
    return prepare_libero_rgb_uint8(resize_rgb(rgb, image_size), camera, image_size)
