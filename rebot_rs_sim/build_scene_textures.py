"""Bake static RGB calibration textures from the training split of the B601 RS videos."""

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATASET = HERE.parent / "data/rebot_b601_rs_single_arm_block_stacking"


def build(dataset: Path, out: Path) -> None:
    episodes = pd.concat(
        pd.read_parquet(p) for p in sorted((dataset / "meta/episodes").glob("*/*.parquet"))
    ).set_index("episode_index")
    out.mkdir(parents=True, exist_ok=True)

    def frame(ep, k=0, cam="main"):
        row = episodes.loc[ep]
        key = f"videos/observation.images.{cam}/"
        chunk, file = int(row[key + "chunk_index"]), int(row[key + "file_index"])
        path = dataset / key / f"chunk-{chunk:03d}/file-{file:03d}.mp4"
        cap = cv2.VideoCapture(str(path))
        try:
            cap.set(cv2.CAP_PROP_POS_FRAMES, round(row[key + "from_timestamp"] * 25) + k)
            ok, bgr = cap.read()
            if not ok or bgr.shape != (480, 640, 3):
                raise ValueError(f"Expected 640x480 at {path}, episode {ep}, frame {k}")
            return bgr
        finally:
            cap.release()

    def save(name, texture):
        if not cv2.imwrite(str(out / name), np.clip(texture, 0, 255).astype(np.uint8)):
            raise OSError(out / name)

    # Fixed cameras. Temporal medians remove movable blocks, but the right arm
    # starts at home in most demos. Sample the uncovered window during reaches.
    for name, ids, reach in [
        ("early", range(20), frame(0, 250)),
        ("late", range(20, 39), frame(21, 200)),
    ]:
        bg = np.median([frame(i) for i in ids], axis=0)
        if name == "early":
            bg[:158, 530:] = reach[:158, 530:]
            bg[158:210, 610:] = bg[158:210, 609:579:-1]
        else:
            bg[:176, 485:] = reach[:176, 485:]
            # Fill the permanently occluded strip at the far right with
            # adjacent grain at the same height. Avoid cables and distractors.
            strip = bg[176:, 549:459:-1].copy()
            # Match the local brightness at the join, fading toward the edge.
            blend = np.linspace(0, 1, 16)[None, :, None]
            strip[:, 18:34] = (1-blend) * strip[:, 18:34] + blend * bg[176:, 449:433:-1]
            strip[:, 34:] = bg[176:, 433:377:-1]
            offset = cv2.blur(bg[176:, 540:550].mean(1), (1, 15))
            low = cv2.blur(strip, (25, 11))
            bg[176:, 550:] = strip - low + offset[:, None] - np.linspace(0, 14, 90)[None, :, None]
        save(f"main_{name}.png", bg)

    # A seamless grain sample from bare wood, with no objects or fingers.
    # In the close-up the grain runs vertically, parallel to world Y.
    patch = frame(0, 114, "wrist")[14:302, 16:240].transpose(1, 0, 2)
    patch = patch.astype(np.float32)
    grain = patch - cv2.GaussianBlur(patch, (0, 0), 30)
    tile = np.hstack([grain, grain[:, ::-1]])
    tile = np.vstack([tile, tile[::-1]])
    save("oak_grain.png", tile * 1.25 + [109, 128, 150])

    # Window reference is a projection onto a vertical plane. Continue the
    # lower rails using the unobstructed centre, excluding both fingertips.
    for ep, name, top in [(0, "window", 327), (38, "window_late", 316)]:
        window = frame(ep, 0, "wrist")
        window[top:, :188] = np.tile(window[top:, 333:239:-1], (1, 2, 1))
        window[top:, 432:] = np.tile(window[top:, 315:211:-1], (1, 2, 1))
        window[395:, :350] = window[243:328, :350]
        window[395:, 432:] = window[243:328, 432:]
        save(name + ".png", window)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--out", type=Path, default=HERE / "textures")
    args = parser.parse_args()
    build(args.dataset, args.out)
