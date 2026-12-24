"""Unit tests for the local high-resolution pass, without LeRobot data."""

import unittest

import cv2
import numpy as np

from scripts.refine_red_green_v4 import (
    PRIOR, VERSION, crop, receiver, refine, regions, small_face, stabilize,
)
from utils.rebot_images import resize_rgb


def color(h, s, v):
    return cv2.cvtColor(np.array([[[h, s, v]]], dtype=np.uint8), cv2.COLOR_HSV2RGB)[0, 0]


class RefinementTests(unittest.TestCase):
    def test_camera_geometry_and_untouched_background(self):
        raw = np.full((480, 640, 3), 158, np.uint8)
        patch = crop(104, 91, 2, 2)
        raw[patch] = color(34, 96, 207)
        raw[40:60, 40:60] = color(34, 96, 207)
        prior = resize_rgb(raw, (224, 224))
        saved = prior.copy()
        result = refine(raw, prior, "yellow", regions(19)["main"][227])
        self.assertGreater(int(result[91, 104, 0]) - int(result[91, 104, 1]), 50)
        np.testing.assert_array_equal(prior, saved)
        np.testing.assert_array_equal(result[:85], prior[:85])
        np.testing.assert_array_equal(result[98:], prior[98:])
        np.testing.assert_array_equal(result[:, :95], prior[:, :95])
        np.testing.assert_array_equal(result[:, 115:], prior[:, 115:])

    def test_glare_and_occluding_finger(self):
        face = np.full((28, 32, 3), color(38, 25, 227), np.uint8)
        face[12:21] = color(110, 120, 54)
        face[21:] = color(39, 133, 176)
        selected = small_face(face, "yellow")
        self.assertTrue(selected[:12].all())
        self.assertFalse(selected[12:21].any())
        self.assertFalse(selected[21:].any())

    def test_small_visible_strips_against_window(self):
        for source, profile, center in (("yellow", "cool", (39, 96, 200)),
                                        ("green", "fragment", (92, 52, 177))):
            with self.subTest(source=source):
                face = np.full((18, 24, 3), color(103, 39, 247), np.uint8)
                face[6:12, 10:13] = color(*center)
                face[12:, 10:13] = color(113, 92, 40)
                selected = small_face(face, source, profile)
                self.assertTrue(selected[6:12, 10:13].all())
                self.assertEqual(int(selected.sum()), 18)

    def test_support_is_limited_to_original_footprint(self):
        start = np.full((60, 60, 3), 145, np.uint8)
        start[20:45, 16:44] = color(97, 169, 235)
        current = start.copy()
        current[:28, 19:41] = color(107, 199, 233)
        current[28:40, 21:39] = color(103, 185, 155)
        current[29:41, 2:8] = color(100, 180, 172)
        support = receiver(current, start)
        self.assertTrue(support[29:39, 22:38].all())
        self.assertFalse(support[:28, 19:41].any())
        self.assertFalse(support[:, :8].any())

    def test_stability_never_crosses_an_occlusion_or_changes_unrelated_v3(self):
        raw = np.full((21, 4, 224, 3), (45, 130, 164), np.uint8)
        raw[11, 1, 4] = (16, 19, 22)
        v3 = raw.copy()
        v3[::2, 2, 5] = (194, 63, 77)
        changes = v3.copy()
        changes[:11, 1, 4] = (155, 61, 74)
        changes[6, 1, 4] = raw[6, 1, 4]
        output = stabilize(raw, v3, changes)
        np.testing.assert_array_equal(output[11:], v3[11:])
        np.testing.assert_array_equal(output[:, 2, :], v3[:, 2, :])
        self.assertGreater(int(output[6, 1, 4, 0]), 125)

    def test_original_red_green_episodes_have_no_repair_tracks(self):
        self.assertNotEqual(PRIOR, VERSION)
        for episode in (30, 31):
            self.assertEqual(regions(episode), {"main": {}, "wrist": {}})


if __name__ == "__main__":
    unittest.main()
