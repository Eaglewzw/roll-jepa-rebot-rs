"""Recover B601 cube poses from one V4 observation. No demonstration actions used."""

import cv2
import numpy as np

if __package__:
    from .scene_appearance import _plane, _projection
else:
    from scene_appearance import _plane, _projection


# Robust fit of table-plane residuals on demo_clean only. Rows multiply
# (x - .32, y - .22, 1) in metres. Each recording session has a separate mount.
CORRECTION = {
    "main": np.array([[-.04496467, .18368919], [-.14864096, .20448124], [-.00155431, .00403999]]),
    "main_late": np.array([[-.20155115, .03028571], [-.09347628, .10812050], [-.01401659, -.01161838]]),
}
HEIGHT = .0325


def block_masks(rgb):
    if rgb.shape != (224, 224, 3) or rgb.dtype != np.uint8:
        raise ValueError("Expected a 224 x 224 RGB LetterBox observation")
    r, g, b = cv2.split(rgb[28:-28].astype(np.int16))
    red = (r - g > 33) & (r - b > 22) & (r > 90)
    green = (g - r > 27) & (b - r > 13) & (g - b > -5) & (g > 75)
    for name, mask in (("src", red), ("tgt", green)):
        mask[:51] = False  # window above the work surface
        _, labels, stats, centres = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
        candidates = np.flatnonzero((stats[:, 4] >= 10) & (stats[:, 4] <= 350))
        candidates = candidates[candidates != 0]
        if not len(candidates):
            raise ValueError(f"No reliable {name} block in first main frame")
        idx = candidates[np.argmax(stats[candidates, 4])]
        yield name, centres[idx] + .5, labels == idx


def estimate_layout(model, camera_name, rgb):
    """Return keyword arguments for reset, using the fixed main camera only."""
    camera = model.camera(camera_name)
    if camera.bodyid[0] != 0:
        raise ValueError("Layout calibration requires the world-fixed main camera")
    import mujoco
    rotation = np.empty(9)
    mujoco.mju_quat2Mat(rotation, camera.quat)
    projection = _projection(camera.pos, rotation, camera.fovy[0], (224, 168))
    inverse = np.linalg.inv(_plane(projection, 2, HEIGHT))
    layout = {}
    for name, uv, mask in block_masks(rgb):
        w = inverse @ [*uv, 1]
        xy = w[:2] / w[2]
        offset = np.r_[xy - [.32, .22], 1.] @ CORRECTION[camera_name]
        position = xy + offset
        if not (-.18 < position[0] < .54 and -.64 < position[1] < 1.22):
            raise ValueError(f"{name} block is outside the calibrated table")
        layout[name + "_pos"] = [*position, HEIGHT]
        # Estimate square orientation modulo pi/2 from the projected silhouette.
        pixels = np.column_stack(np.nonzero(mask))[:, ::-1] + .5
        plane = cv2.perspectiveTransform(pixels[None], inverse)[0]
        rect = cv2.minAreaRect(plane.astype(np.float32))
        layout[name + "_yaw"] = np.deg2rad((rect[2] + 45.) % 90. - 45.)
    if np.linalg.norm(np.subtract(layout["src_pos"], layout["tgt_pos"])) < .05:
        raise ValueError("Estimated cube positions overlap")
    return layout
