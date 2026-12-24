"""Check the interface to the official loader without initializing a model."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import h5py
import numpy as np
from omegaconf import OmegaConf

from dataloader.libero_dataset import create_jepa_dataset
from utils.rebot_images import letterbox_rect, prepare_camera, resize_rgb

CONFIG = Path(__file__).resolve().parents[1] / "configs/rebot_b601_dual_roll_jepa.yaml"
TASK = "task_00_stack_the_red_block_on_the_green_block"


class LetterboxTests(unittest.TestCase):
    def test_geometry(self):
        rgb = np.random.default_rng(0).integers(0, 256, (480, 640, 3), dtype=np.uint8)
        padded = resize_rgb(rgb, (224, 224))
        np.testing.assert_array_equal(padded[28:196], cv2.resize(rgb, (224, 168), interpolation=cv2.INTER_AREA))
        self.assertTrue(np.all(padded[:28] == 114) and np.all(padded[196:] == 114))
        self.assertEqual(letterbox_rect((3, 4), (9, 8)), (1, 0, 6, 8))
        np.testing.assert_array_equal(prepare_camera(rgb, "main", (224, 224)),
                                      prepare_camera(padded, "main", (224, 224)))

    def test_official_loader_matches_live_and_excludes_val(self):
        with TemporaryDirectory() as directory:
            cfg = OmegaConf.load(CONFIG)
            cfg.dataset.dataset_dirs.rebot_b601_rs = directory
            self.assertEqual(list(cfg.dataset.camera_names), ["main", "wrist"])
            self.assertEqual(cfg.dataset.resize_mode, "letterbox")
            inputs = [np.full((480, 640, 3), color, np.uint8)
                      for color in [(215, 30, 40), (31, 188, 53)]]
            for split in ("demo_clean", "demo_val"):
                path = Path(directory) / TASK / split / "data"
                path.mkdir(parents=True)
                with h5py.File(path / "test.hdf5", "w") as f:
                    f["action"] = f["proprio"] = np.zeros((18, 7), np.float32)
                    for name, rgb in zip(("main", "wrist"), inputs):
                        image = resize_rgb(rgb, (224, 224))
                        f[f"observation/{name}/rgb"] = np.stack([image] * 18)
            ds = create_jepa_dataset(cfg)
            try:
                self.assertEqual(ds.task_names, [TASK])
                self.assertEqual(len(ds), 18)
                sample = ds[0]
                self.assertEqual(sample["task_id"].item(), 0)
                self.assertEqual(tuple(sample["action_sequence"].shape), (16, 7))
                for key in ("pixel_values", "future_pixel_values"):
                    for channel, camera in enumerate(("main", "wrist")):
                        live = prepare_camera(inputs[channel], camera, (224, 224))
                        np.testing.assert_array_equal(sample[key][channel].numpy(), live)
            finally:
                ds.close()
