from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from utils.run_paths import new_run, training_dir


class RunPathTests(unittest.TestCase):
    def test_same_name_never_overwrites(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "train"
            first = new_run(root, "train")
            self.assertEqual(first, root / "train")
            (first / "existing").touch()
            self.assertEqual(new_run(root, "train"), root / "train2")
            self.assertTrue((first / "existing").exists())
            for bad in ("", "..", "/absolute", "../other"):
                with self.assertRaises(ValueError):
                    new_run(root, bad)

    def test_checkpoint_layouts(self):
        run = Path("runs/train/red_green")
        self.assertEqual(training_dir(run / "weights/epoch_3.pt"), run)
        self.assertEqual(training_dir(run / "checkpoint_epoch_3.pt"), run)
