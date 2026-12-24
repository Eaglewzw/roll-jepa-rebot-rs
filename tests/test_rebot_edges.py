"""Regression checks for subpixel coverage on a synthetic slanted block."""
import unittest

import numpy as np

from scripts.rebot_edges import refine_boundaries, refine_shadows


class EdgeTests(unittest.TestCase):
    def test_coverage_on_slanted_edge(self):
        # The camera integrates a yellow block and a gray background.
        # The segmentation initially rounds every mixed pixel to green.
        y, x = np.indices((32, 48), dtype=np.float32)
        coverage = np.clip(y - 12 + x / 6, 0, 1)[None, ..., None]
        yellow = np.array([250, 250, 161])
        green = np.array([72, 182, 152])
        gray = 167
        original = np.rint(gray + (yellow-gray) * coverage).astype(np.uint8)
        reference = np.rint(gray + (green-gray) * coverage).astype(np.uint8)
        painted = np.where(coverage > 0, green, gray).astype(np.uint8)
        before = painted.copy()
        original_copy = original.copy()
        refine_boundaries(original, painted)
        np.testing.assert_array_equal(original, original_copy)
        np.testing.assert_array_equal(painted[coverage[..., 0] == 0],
                                      before[coverage[..., 0] == 0])
        np.testing.assert_array_equal(painted[:, 18:], before[:, 18:])
        error = lambda v: np.abs(v.astype(float) - reference).sum()
        self.assertLess(error(painted), 0.30 * error(before))

    def test_unchanged_frames_and_thin_features(self):
        rng = np.random.default_rng(1)
        original = rng.integers(0, 256, (3, 168, 224, 3), dtype=np.uint8)
        target = original.copy()
        target[1, 80, 0:15] = [60, 150, 124]
        unchanged = np.all(target == original, axis=-1)
        refine_boundaries(original, target)
        np.testing.assert_array_equal(target[unchanged], original[unchanged])
        self.assertFalse(np.array_equal(target[1], original[1]))

    def test_no_speckles_on_wood_next_to_shaded_side(self):
        source = np.full((1, 32, 48, 3), (107, 91, 74), np.uint8)
        source[:, :, 18:] = (143, 131, 66)
        target = source.copy()
        target[:, :, 18:] = (11, 108, 96)
        target[0, 6:21:2, 13] = (41, 88, 80)
        target[0, 12, 29] = (39, 118, 120)
        refine_shadows(source, target)
        np.testing.assert_array_equal(target[:, :, :14], source[:, :, :14])
        np.testing.assert_allclose(target[0, 12, 29], [11, 108, 96], atol=3)

    def test_other_colors_are_preserved(self):
        for color in [(21, 110, 171), (130, 54, 57), (53, 121, 95)]:
            source = np.full((2, 50, 50, 3), color, np.uint8)
            painted = source.copy()
            painted[1, 8:46, 2:26] = (15, 105, 98)
            expected = painted.copy()
            refine_shadows(source, painted)
            np.testing.assert_array_equal(painted, expected)


class OcclusionTests(unittest.TestCase):
    def test_wrist_window_does_not_hide_entering_block(self):
        from scripts.generate_red_green import _coherent_wrist_faces

        # Dark window bars above, a bright yellow block entering below.
        v = np.full((224, 224), 138, np.uint8)
        v[:80, ::2] = 36
        v[:80, 1::2] = 252
        h = np.zeros_like(v)
        chroma = np.zeros_like(v)
        for y in (12, 194):
            patch = np.s_[y:y+22, 45:60]
            h[patch], v[patch], chroma[patch] = 25, 220, 103
        label = np.zeros_like(v)
        _coherent_wrist_faces(label, h, chroma, v, chroma, ("yellow", "dark_blue"))
        self.assertFalse(label[:80].any())
        self.assertTrue(np.all(label[194:216, 45:60] == 2))

        # Full-width window bars distinguish bright foliage from a block.
        v[96:112, :] = 40
        label.fill(0)
        _coherent_wrist_faces(label, h, chroma, v, chroma, ("yellow", "dark_blue"))
        self.assertFalse(label.any())

    def test_cyan_base_visible_before_and_after_release(self):
        from scripts.generate_red_green import _separate_blue_pair

        grip = np.full(90, 230.0)
        grip[10:72] = 90
        frames = []
        for i in range(len(grip)):
            hsv = np.zeros((100, 100, 3), np.uint8)
            mask = np.zeros(hsv.shape[:2], np.uint8)
            mask[25:55, 30:60] = 5
            hsv[25:55, 30:60] = 103, 185, 189
            if i >= 42:
                mask[51:57, 35:56] = 4
                hsv[51:57, 35:56] = 97, 171, 248
            frames.append((hsv, mask, (mask > 0).astype(np.uint8)*255))
        out = list(_separate_blue_pair(frames, False, ("dark_blue", "light_blue"), grip))
        for _, mask, _ in out[42:78]:
            self.assertEqual(mask[52, 44], 4)
            self.assertEqual(mask[44, 44], 5)
