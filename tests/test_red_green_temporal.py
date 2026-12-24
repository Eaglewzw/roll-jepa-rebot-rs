"""Regression cases for temporal color stability, independent of local data."""
import unittest

import numpy as np

from scripts.generate_red_green import (
    _anchor_main_receiver,
    _bridge_main_faces,
    _coherent_wrist_faces,
    _complete_main_blues,
    _entering_wrist_faces,
    _recover_main_grasp,
    _red_receiver,
    _stable_color_edits,
    _track_blue_approach,
)


class TemporalRecolorTests(unittest.TestCase):
    def test_wrist_entry_fills_only_missing_green_before_pickup(self):
        masks = []
        gripper = np.array([285, 285, 90, 90])
        for _ in gripper:
            hsv = np.zeros((224, 224, 3), np.uint8)
            lab = np.zeros((224, 224), np.uint8)
            hsv[212:, 102:116] = (76, 126, 150)
            hsv[50:62, 102:116] = (76, 126, 150)
            lab[216:220, 108:111] = 3
            masks.append((hsv, lab, np.zeros_like(lab)))
        result = list(_entering_wrist_faces(masks, ("green", "dark_blue"), gripper))
        for t, (_, lab, _) in enumerate(result):
            self.assertFalse(lab[:100].any())
            self.assertEqual(int((lab == 3).sum()), 168 if t < 2 else 12)

    def test_wrist_yellow_on_table_is_distinct_from_foliage(self):
        masks = []
        gripper = np.array([285, 285, 90, 90])
        for _ in gripper:
            hsv = np.full((224, 224, 3), (15, 51, 139), np.uint8)
            lab = np.zeros((224, 224), np.uint8)
            hsv[:74] = (90, 12, 220)
            hsv[43:62, 90:108] = hsv[99:118, 90:108] = (24, 115, 223)
            masks.append((hsv, lab, lab.copy()))
        _, lab, _ = next(_entering_wrist_faces(masks, ("yellow", "red"), gripper))
        self.assertFalse(lab[:74].any())
        self.assertTrue((lab[99:118, 90:108] == 2).all())

    def test_shadowed_receiver_without_seed_stays_in_its_footprint(self):
        masks = []
        for t in range(3):
            hsv = np.zeros((100, 100, 3), np.uint8)
            lab = np.zeros(hsv.shape[:2], np.uint8)
            if t == 0:
                lab[77:90, 60:70] = 5
                hsv[77:90, 60:70] = (104, 190, 206)
            if t == 1:
                hsv[82:88, 61:68] = (109, 156, 108)
                hsv[82:88, 35:42] = (109, 156, 108)
            masks.append((hsv, lab, np.zeros_like(lab)))
        tracked = list(_complete_main_blues(masks, ("yellow", "dark_blue")))
        _, lab, alpha = tracked[1]
        self.assertTrue((lab[82:88, 61:68] == 5).all())
        self.assertTrue((alpha[82:88, 61:68] == 255).all())
        self.assertFalse(lab[:, :50].any())
        self.assertFalse(tracked[2][1].any())

    def test_bright_patch_and_rail_touch_but_only_patch_changes(self):
        frames = np.full((30, 100, 224, 3), 174, np.uint8)
        grip = np.full(len(frames), 230)
        grip[7:26] = 94
        masks = []
        for t, frame in enumerate(frames):
            hsv = np.full_like(frame, (0, 0, 174))
            lab = np.zeros(frame.shape[:2], np.uint8)
            if t >= 8:
                for y, x, w, tone, value in (
                    (32, 60, 42, (98, 80, 204), (140, 187, 204)),
                    (42, 92, 8, (97, 108, 254), (146, 229, 254)),
                    (42, 100, 5, (102, 68, 32), (24, 29, 32)),
                ):
                    hsv[y:y+10, x:x+w] = tone
                    frame[y:y+10, x:x+w] = value
            masks.append((hsv, lab, lab.copy()))
        _, lab, _ = list(_recover_main_grasp(masks, frames, "light_blue", grip))[15]
        self.assertTrue((lab[42:52, 92:100] == 4).all())
        self.assertFalse(lab[:41].any())

    def test_lifted_face_above_desk_does_not_recolor_window_rail(self):
        frames = np.full((40, 120, 224, 3), 178, np.uint8)
        grip = np.full(len(frames), 240)
        grip[9:30] = 80
        masks = []
        face = np.s_[41:51, 106:116]
        rail = np.s_[31:37, 185:198]
        for t, frame in enumerate(frames):
            hsv = np.full_like(frame, (0, 0, 178))
            lab = np.zeros(frame.shape[:2], np.uint8)
            if 12 <= t < 19:
                frame[face] = (55, 185, 232)
                hsv[face] = (98, 195, 232)
                frame[rail] = (103, 172, 199)
                hsv[rail] = (98, 123, 199)
                for y, x in [(41, 102), (31, 181)]:
                    frame[y:y+10, x:x+4] = (22, 26, 30)
                    hsv[y:y+10, x:x+4] = (105, 68, 30)
            masks.append((hsv, lab, lab.copy()))
        tracked = _recover_main_grasp(masks, frames, "light_blue", grip)
        for t, (_, lab, alpha) in enumerate(tracked):
            self.assertFalse(lab[rail].any())
            if 12 <= t < 19:
                self.assertTrue((lab[face] == 4).all())
                self.assertTrue((alpha[face] == 255).all())
            else:
                self.assertFalse(lab.any())

    def test_corrects_dropouts_and_spikes_without_averaging_source(self):
        # A lit surface and a wood pixel have opposing one-frame errors.
        # Deliberate variations of the camera signal must survive the fix.
        raw = np.full((21, 4, 7, 3), (126, 154, 161), np.uint8)
        raw[::2, :, :, 0] += 6
        expected = raw.copy()
        expected[:, 2, 1] += np.array([71, 0, 0], dtype=np.uint8)
        painted = expected.copy()
        painted[10, 2, 1] = raw[10, 2, 1]
        painted[10, 3, 6] = (192, 60, 80)
        saved = raw.copy()
        _stable_color_edits(raw, painted)
        np.testing.assert_array_equal(raw, saved)
        np.testing.assert_array_equal(painted, expected)

    def test_occlusion_interrupts_correction_without_ghosts(self):
        raw = np.full((21, 3, 3, 3), (181, 162, 139), np.uint8)
        raw[4:16, 1, 1] = (42, 161, 202)
        raw[11, 1, 1] = (14, 17, 20)  # gripper crosses the held face
        painted = raw.copy()
        painted[4:16, 1, 1] = (204, 64, 81)
        painted[11, 1, 1] = raw[11, 1, 1]
        painted[9, 1, 1] = raw[9, 1, 1]
        _stable_color_edits(raw, painted)
        np.testing.assert_array_equal(painted[:4], raw[:4])
        np.testing.assert_array_equal(painted[16:], raw[16:])
        np.testing.assert_array_equal(painted[11], raw[11])
        self.assertGreater(int(painted[9, 1, 1, 0]), 160)

    def test_flips_are_stable_in_both_time_directions(self):
        raw = np.full((31, 4, 7, 3), 113, np.uint8)
        painted = raw.copy()
        painted[::2, 1, 4] = (180, 55, 64)
        painted[1::2, 1, 4] = (45, 155, 123)
        rev = painted[::-1].copy()
        _stable_color_edits(raw, painted)
        _stable_color_edits(raw[::-1], rev)
        np.testing.assert_array_equal(painted, rev[::-1])
        self.assertLess(np.max(np.abs(np.diff(painted.astype(int), axis=0))), 24)
        np.testing.assert_array_equal(painted[:, :, :4], raw[:, :, :4])

    def test_blue_objects_keep_their_identity_under_partial_shade(self):
        masks = []
        anchor = np.zeros((45, 50), bool)
        anchor[12:34, 5:19] = True
        for t in range(12):
            hsv = np.zeros((*anchor.shape, 3), np.uint8)
            lab = np.zeros(anchor.shape, np.uint8)
            lab[anchor] = 5
            hsv[anchor] = (103, 184, 192)
            base = np.s_[2:12, 25+t:37+t]
            lab[base] = 4
            hsv[base] = (101 if 5 <= t <= 7 else 97, 169, 147)
            masks.append((hsv, lab, np.zeros_like(lab)))
        _track_blue_approach(masks, anchor, 5)
        for _, lab, _ in masks:
            self.assertTrue((lab[anchor] == 5).all())
            self.assertEqual(int(np.count_nonzero(lab == 4)), 120)

    def test_warm_grain_is_not_a_red_support(self):
        rgb = np.full((80, 80, 3), 135, np.uint8)
        label = np.zeros((80, 80), np.uint8)
        label[20:40, 25:45] = 3
        rgb[20:40, 10:24] = (158, 117, 91)
        rgb[41:47, 27:41] = (165, 42, 59)
        _red_receiver(rgb, label, ("green", "red"), False)
        self.assertTrue((label[20:40, 10:24] == 0).all())
        self.assertTrue((label[41:47, 27:41] == 1).all())

    def test_local_face_match_follows_motion_and_stops_at_occlusion(self):
        frames = np.full((10, 224, 224, 3), 160, np.uint8)
        masks = []
        for t, frame in enumerate(frames):
            hsv = np.zeros_like(frame)
            lab = np.zeros(frame.shape[:2], np.uint8)
            alpha = np.zeros_like(lab)
            face = np.s_[107:115, 70+t:77+t]
            if t != 6:
                frame[face] = (45, 166, 114)
                hsv[face] = (77, 186, 166)
                if t == 2:
                    lab[face], alpha[face] = 3, 255
            masks.append((hsv, lab, alpha))
        tracked = list(_bridge_main_faces(masks, frames, "green"))
        for t, (_, lab, alpha) in enumerate(tracked):
            if t < 6:
                self.assertEqual(int(np.count_nonzero(lab == 3)), 56)
                self.assertTrue((alpha[lab == 3] == 255).all())
            else:
                self.assertFalse(lab.any())

    def test_window_bars_exclude_yellow_foliage_from_recovery(self):
        h = np.full((224, 224), 27, np.uint8)
        s = np.zeros_like(h)
        v = np.full_like(h, 160)
        v[:94, :66] = 45
        v[:94, 200:] = 250
        chroma = np.zeros_like(h)
        patch = np.s_[30:57, 115:143]
        v[patch], s[patch], chroma[patch] = 228, 112, 100
        label = np.zeros_like(h)
        _coherent_wrist_faces(label, h, s, v, chroma, ("red", "yellow"))
        self.assertFalse(label.any())
        v[:94, :66] = 160
        _coherent_wrist_faces(label, h, s, v, chroma, ("red", "yellow"))
        self.assertTrue((label[patch] == 2).all())

    def test_blue_shadow_after_release_survives_final_gripper_reset(self):
        gripper = np.full(80, 220)
        gripper[13:62] = 80
        gripper[73:] = 80
        masks = []
        for t in range(len(gripper)):
            lab = np.zeros((50, 50), np.uint8)
            hsv = np.zeros((50, 50, 3), np.uint8)
            if t < 12:
                lab[18:32, 20:30] = 4
            else:
                lab[12:26, 20:30] = 1
                hsv[26:32, 20:30] = (105, 138, 114)
                hsv[26:32, 2:8] = (105, 138, 114)  # unrelated blue
            masks.append((hsv, lab, np.zeros_like(lab)))
        result = list(_anchor_main_receiver(masks, ("red", "light_blue"), gripper))
        self.assertEqual(result[50][1][28, 25], 0)
        self.assertEqual(result[77][1][28, 25], 4)
        self.assertEqual(result[77][2][28, 25], 255)
        self.assertEqual(result[77][1][28, 5], 0)
