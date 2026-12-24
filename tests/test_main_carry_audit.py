"""Independent checks for moving blocks and hidden faces in the main view."""
import unittest

import numpy as np

from scripts import audit_main_carry as audit


class MainCarryAuditTests(unittest.TestCase):
    def test_moving_face_drops_color_in_two_separate_grasps(self):
        key = "observation/main/rgb"
        grip = np.zeros((10, 7))
        grip[:, 6] = [240, 90, 90, 90, 240, 90, 90, 90, 240, 90]
        raw = np.full((10, 224, 224, 3), 114, dtype=np.uint8)
        fixed = raw.copy()
        for t in (1, 2, 3, 5, 7):
            x = 140 - 2*t
            raw[t, 66:74, x:x+8] = [45, 185, 225]
            fixed[t, 66:74, x:x+8] = [197, 54, 72]
        old = fixed.copy()
        old[[2, 3, 7]] = raw[[2, 3, 7]]

        def inspect(output):
            info = {"episode": 0, "source": "light_blue", "prior_tag": "v2", "issues": []}
            audit.scan({key: raw, "proprio": grip}, {key: output}, {key: old}, info, (140, 70))
            return info

        baseline = inspect(old)
        self.assertEqual(baseline["main_carry"]["flagged"], [[2, 3], [7, 7]])
        self.assertTrue(baseline["issues"])
        result = inspect(fixed)
        self.assertEqual(result["main_carry"]["v2_flagged"], [[2, 3], [7, 7]])
        self.assertEqual(result["main_carry"]["small_or_occluded"], [[6, 6]])
        self.assertEqual(result["issues"], [])

    def test_dark_blue_base_and_thin_edges_are_distinct(self):
        raw = np.full((3, 13, 13, 3), [25, 65, 129], dtype=np.uint8)
        painted = np.full_like(raw, [39, 103, 100])
        painted[0, 3:8, 4:8] = raw[0, 3:8, 4:8]
        painted[1, 0] = raw[1, 0]
        np.testing.assert_array_equal(audit.blue_shadow(raw, painted), [20, 0, 0])
