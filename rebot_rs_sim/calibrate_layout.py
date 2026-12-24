"""Estimate each table calibration from training demonstrations only.

Run from the project root. This prints coefficients for block_layout.CORRECTION
and does not modify data, weights or the active calibration.
"""

import argparse
from pathlib import Path

import h5py
import mujoco
import numpy as np
from scipy.optimize import least_squares

from block_layout import HEIGHT, block_masks
from mujoco_sim_env import DEFAULT_XML_PATH
from scene_appearance import _plane, _projection


def samples(model, path):
    with h5py.File(path) as episode:
        q = episode["proprio"][:]
        main = episode["observation/main/rgb"][0]
        camera = "main_late" if episode.attrs["episode_index"] >= 20 else "main"
    opened = q[:, 6] > 130
    close = np.flatnonzero(opened[:-1] & ~opened[1:])[0]
    release = np.flatnonzero(~opened[:-1] & opened[1:] & (np.arange(len(q) - 1) > close + 30))[0]
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    cam = data.cam(camera)
    projection = _projection(cam.xpos, cam.xmat, model.cam(camera).fovy[0], (224, 168))
    inverse = np.linalg.inv(_plane(projection, 2, HEIGHT))
    for key, uv, _ in block_masks(main):
        i, max_z = (close, .07) if key == "src" else (release, .12)
        data.qpos[:6] = np.deg2rad(q[i, :6])
        mujoco.mj_forward(model, data)
        tcp = data.site("tcp").xpos
        if tcp[2] <= max_z:
            xy = inverse @ [*uv, 1]
            yield camera, xy[:2] / xy[2], tcp[:2].copy()


def fit(rows):
    # Cauchy loss limits the effect of off-centre grips, release height and
    # partial occlusions. Regularise toward the pinhole back-projection.
    xy, tcp = map(np.asarray, zip(*rows))
    basis = np.column_stack((xy - [.32, .22], np.ones(len(xy))))

    def residual(x):
        error = xy + basis @ x.reshape(3, 2) - tcp
        return np.r_[error.flatten() / .012, x / [.08, .08, .08, .08, .025, .025]]

    return least_squares(residual, np.zeros(6), loss="cauchy").x.reshape(3, 2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/rebot_b601_rs_red_green/rebot_b601_rs"))
    args = parser.parse_args()
    model = mujoco.MjModel.from_xml_path(str(DEFAULT_XML_PATH))
    rows = {"main": [], "main_late": []}
    paths = sorted(args.data.glob("*/demo_clean/data/episode_*.hdf5"))
    if len(paths) != 49:
        raise ValueError(f"Expected 49 V4 training demonstrations, found {len(paths)}")
    for path in paths:
        for camera, xy, tcp in samples(model, path):
            rows[camera].append((xy, tcp))
    for camera, values in rows.items():
        print(camera, len(values), fit(values))


if __name__ == "__main__":
    main()
