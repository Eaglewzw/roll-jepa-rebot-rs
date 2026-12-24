"""Headless regression tests. No robot, policy checkpoint or data required."""
import unittest
import importlib.util

import numpy as np


@unittest.skipUnless(importlib.util.find_spec("mujoco"), "MuJoCo is optional")
class SimulationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from rebot_rs_sim.mujoco_sim_env import ReBotRSMuJoCoEnv

        class NoGL(ReBotRSMuJoCoEnv):
            def _create_renderer(self):
                return None

            def render_cameras(self):
                return {}

        cls.env = NoGL(camera_profile="native")

    @classmethod
    def tearDownClass(cls):
        cls.env.close()

    def test_letterbox_floor_mask(self):
        from rebot_rs_sim.block_layout import estimate_layout

        frame = np.full((224, 224, 3), 114, np.uint8)
        frame[32:46, 10:24] = [20, 190, 150]
        frame[95:103, 146:154] = [210, 38, 58]
        with self.assertRaisesRegex(ValueError, "tgt"):
            estimate_layout(self.env.model, "main_late", frame)
        frame[127:135, 90:98] = [24, 177, 142]
        layout = estimate_layout(self.env.model, "main_late", frame)
        self.assertTrue(.39 < layout["src_pos"][0] < .47)
        self.assertGreater(layout["tgt_pos"][1], layout["src_pos"][1])
        layout["src_yaw"] = .5
        _, _, info = self.env.reset(**layout, settle_steps=0)
        np.testing.assert_allclose(info["src_pos_m"], layout["src_pos"])
        np.testing.assert_allclose(self.env.data.body("src_block").xquat,
                                   [np.cos(.25), 0., 0., np.sin(.25)])

    def test_control_tick_and_static_pose(self):
        _, q, start = self.env.reset()
        t = self.env.data.time
        for _ in range(10):
            _, _, end = self.env.step(q, render=False)
        self.assertAlmostEqual(self.env.data.time - t, .4)
        np.testing.assert_allclose(end["tcp_pos_m"], start["tcp_pos_m"], atol=1e-5)
        self.assertFalse(end["jaw_contact"])

    def test_loaded_wrist_rotation(self):
        # The previous derivative gain caused alternating saturation near this pose.
        q = np.array([-18., 91., 66., -30., -28., -33., 109.])
        self.env.reset(init_q_deg=q)
        for _ in range(14):
            q[5] += .5
            _, state, _ = self.env.step(q, render=False)
        self.assertLess(abs(state[5] - q[5]), .5)
        self.assertLess(abs(self.env.data.joint("joint6").qvel[0]), .5)

    def test_airborne_cube_is_not_supported(self):
        _, _, info = self.env.reset(src_pos=[.27, .288, .075], settle_steps=0)
        self.assertTrue(info["stacked_success"])  # legacy proximity metric
        self.assertFalse(info["released_stack"])
        _, _, info = self.env.reset(src_pos=[.27, .288, .0675])
        self.assertTrue(info["released_stack"])


if __name__ == "__main__":
    unittest.main()
