"""Post-cleanup dataset checks using only the two retained datasets."""
import json
from pathlib import Path
import unittest

import h5py
import numpy as np
from omegaconf import OmegaConf

from dataloader.libero_dataset import create_jepa_dataset

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/rebot_b601_rs_red_green"
ORIGINAL = ROOT / "data/rebot_b601_rs_single_arm_block_stacking"
TASK = "task_00_stack_the_red_block_on_the_green_block"


@unittest.skipUnless((DATA / "task_mapping.json").is_file() and ORIGINAL.is_dir(),
                     "Both local ReBot datasets are needed")
class RecordedDataTests(unittest.TestCase):
    def test_episodes_with_official_loader(self):
        import pandas as pd

        cfg = OmegaConf.load(ROOT / "configs/rebot_b601_dual_roll_jepa.yaml")
        self.assertEqual(cfg.dataset.data_mode, "clean")
        cfg.dataset.dataset_dirs.rebot_b601_rs = str(ROOT / cfg.dataset.dataset_dirs.rebot_b601_rs)
        meta = json.loads((DATA / "task_mapping.json").read_text())
        self.assertEqual(len(meta["tasks"]), 1)
        self.assertEqual(meta["tasks"][0]["task_slug"], TASK)
        self.assertEqual(meta["tasks"][0]["task_id"], 0)
        parquet = pd.read_parquet(ORIGINAL / "data")
        seen = set()
        training = {"action": [], "proprio": []}
        for mode, count, steps in (("clean", 49, 29107), ("val", 11, 6078)):
            cfg.dataset.data_mode = mode
            ds = create_jepa_dataset(cfg)
            try:
                self.assertEqual(ds.task_names, [TASK])
                self.assertEqual(len(ds), steps)
                self.assertEqual(len(ds.episodes), count)
                cursor = 0
                for path, task_id, n in ds.episodes:
                    with h5py.File(path, "r") as f:
                        ep = int(f.attrs["episode_index"])
                        self.assertNotIn(ep, seen)
                        seen.add(ep)
                        self.assertEqual(f.attrs["task_index"], task_id)
                        self.assertEqual(f.attrs["task_slug"], TASK)
                        self.assertEqual(f.attrs["resize_mode"], "letterbox")
                        self.assertEqual(f.attrs["split"], "demo_" + mode)
                        raw = parquet.loc[parquet.episode_index == ep].sort_values("frame_index")
                        self.assertEqual(len(raw), n)
                        for key, col in (("action", "action"), ("proprio", "observation.state")):
                            values = f[key][:]
                            self.assertTrue(np.isfinite(values).all())
                            np.testing.assert_array_equal(values, np.stack(raw[col]))
                            if mode == "clean":
                                training[key].append(values)
                        for i in (0, n // 2, n - 1):
                            sample = ds[cursor+i]
                            self.assertEqual(sample["task_id"].item(), 0)
                            for field, t in (("pixel_values", i), ("future_pixel_values", min(i+16, n-1))):
                                for j, cam in enumerate(("main", "wrist")):
                                    image = f[f"observation/{cam}/rgb"][t]
                                    self.assertEqual(image.shape, (224, 224, 3))
                                    self.assertTrue((image[:28] == 114).all() and (image[196:] == 114).all())
                                    np.testing.assert_array_equal(sample[field][j].numpy(), image.transpose(2, 0, 1))
                    cursor += n
            finally:
                ds.close()
        self.assertEqual(seen, set(range(60)))
        stats = json.loads((ROOT / cfg.dataset.norm_stats_path).read_text())["libero"]
        for key, chunks in training.items():
            values = np.concatenate(chunks)
            np.testing.assert_array_equal(stats[key]["min"], values.min(axis=0))
            np.testing.assert_array_equal(stats[key]["max"], values.max(axis=0))
