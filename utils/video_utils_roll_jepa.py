from pathlib import Path

import imageio
import numpy as np


def save_rollout_video(images, output_path, fps=10):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frames = [np.asarray(frame, dtype=np.uint8) for frame in images]
    if frames:
        imageio.mimsave(output_path, frames, fps=fps)
    return output_path
