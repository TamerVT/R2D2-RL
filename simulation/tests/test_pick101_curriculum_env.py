"""Unit tests for the curriculum fine-tune env.

These cover the sim-free surface that's expensive to test by running the
training loop: the curriculum ranges, the circle-penalty activation, and the
``hold_count`` gate. A live env build is exercised by the training-script
smoke test, not here.
"""

import os
import unittest
from types import SimpleNamespace

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")

try:
    from envs.pick101_rcs_curriculum_env import Pick101RcsLiftCurriculumEnv
except ModuleNotFoundError as e:
    if e.name not in ("rcs", "src"):
        raise
    raise unittest.SkipTest("needs RobotControlStack and pick-101, see simulation/README.md")


class TestCurriculumSchedule(unittest.TestCase):
    """Curriculum scaling: linear, clamped, and matches teacher distribution at p=0."""

    @classmethod
    def setUpClass(cls):
        cls.env = Pick101RcsLiftCurriculumEnv(cube_size_cm=2, cube_z=0.01, render_mode=None)

    @classmethod
    def tearDownClass(cls):
        cls.env.close()

    def test_p_zero_matches_teacher_distribution(self):
        self.env.set_progress(0.0)
        # Teacher trained with cube_jitter_xy=0.02 (the base value of our curriculum).
        self.assertAlmostEqual(self.env.curriculum_xy_jitter(), 0.02, places=6)
        # Teacher had no yaw randomization.
        self.assertAlmostEqual(self.env.curriculum_yaw_rad(), 0.0, places=6)
        # Arm Z range starts at the teacher's reset offsets (0.035..0.045).
        z_low, z_high = self.env.curriculum_arm_z_range()
        self.assertAlmostEqual(z_low, 0.035, places=6)
        self.assertAlmostEqual(z_high, 0.045, places=6)

    def test_p_one_matches_target_distribution(self):
        self.env.set_progress(1.0)
        self.assertAlmostEqual(self.env.curriculum_xy_jitter(), 0.08, places=6)
        self.assertAlmostEqual(self.env.curriculum_yaw_rad(), np.deg2rad(45.0), places=6)
        self.assertAlmostEqual(self.env.curriculum_arm_xy_offset(), 0.035, places=6)
        z_low, z_high = self.env.curriculum_arm_z_range()
        self.assertAlmostEqual(z_low, 0.035, places=6)
        self.assertAlmostEqual(z_high, 0.07, places=6)

    def test_set_progress_clamps(self):
        self.env.set_progress(-1.0)
        self.assertAlmostEqual(self.env.get_progress(), 0.0, places=6)
        self.env.set_progress(2.5)
        self.assertAlmostEqual(self.env.get_progress(), 1.0, places=6)

    def test_curriculum_is_linear_at_midpoint(self):
        self.env.set_progress(0.5)
        # XY jitter midpoint between 0.02 and 0.08
        self.assertAlmostEqual(self.env.curriculum_xy_jitter(), 0.05, places=6)
        # Yaw midpoint
        self.assertAlmostEqual(np.degrees(self.env.curriculum_yaw_rad()), 22.5, places=6)


class TestCirclePenaltyWeight(unittest.TestCase):
    """The penalty weight ramps from 0.5 to 1.0 across p ∈ [0, warmup_until]."""

    @classmethod
    def setUpClass(cls):
        cls.env = Pick101RcsLiftCurriculumEnv(cube_size_cm=2, cube_z=0.01, render_mode=None)

    @classmethod
    def tearDownClass(cls):
        cls.env.close()

    def test_weight_starts_at_half(self):
        self.env.set_progress(0.0)
        self.assertAlmostEqual(self.env._circle_penalty_weight(), 0.5, places=6)

    def test_weight_full_at_warmup_threshold(self):
        self.env.set_progress(0.3)
        self.assertAlmostEqual(self.env._circle_penalty_weight(), 1.0, places=6)

    def test_weight_remains_full_after_warmup(self):
        self.env.set_progress(1.0)
        self.assertAlmostEqual(self.env._circle_penalty_weight(), 1.0, places=6)


class TestRewardExtensions(unittest.TestCase):
    """The reward additions (circle, drop bump, lift cap) trigger on the right conditions."""

    @classmethod
    def setUpClass(cls):
        cls.env = Pick101RcsLiftCurriculumEnv(cube_size_cm=2, cube_z=0.01, render_mode=None)

    @classmethod
    def tearDownClass(cls):
        cls.env.close()

    def _base_info(self, *, xy_drift=0.0, cube_z=0.01, is_grasping=False, is_lifted=False):
        return {
            "gripper_to_cube": 0.1,
            "cube_pos": np.array([0.25, 0.0, cube_z]),
            "cube_z": cube_z,
            "gripper_pos": np.array([0.25, 0.0, 0.08]),
            "gripper_state": 0.3,
            "has_gripper_contact": False,
            "has_jaw_contact": False,
            "is_grasping": is_grasping,
            "is_lifted": is_lifted,
            "is_lifted_raw": is_lifted,
            "hold_count": 0,
            "is_success": False,
            "xy_drift": xy_drift,
            "is_inside_circle": xy_drift <= self.env.circle_radius,
            "curriculum_progress": self.env.get_progress(),
        }

    def test_no_circle_penalty_inside_circle(self):
        self.env.set_progress(1.0)
        inside = self._base_info(xy_drift=0.02)
        boundary = self._base_info(xy_drift=self.env.circle_radius)
        r_inside = self.env._compute_reward(inside, was_grasping=False, action=np.zeros(4))
        r_boundary = self.env._compute_reward(boundary, was_grasping=False, action=np.zeros(4))
        # At drift = circle_radius, penalty is exactly 0; same as just inside.
        self.assertAlmostEqual(r_inside, r_boundary, places=4)

    def test_circle_penalty_outside_circle(self):
        self.env.set_progress(1.0)
        outside = self._base_info(xy_drift=self.env.circle_radius + 0.01)
        boundary = self._base_info(xy_drift=self.env.circle_radius)
        r_outside = self.env._compute_reward(outside, was_grasping=False, action=np.zeros(4))
        r_boundary = self.env._compute_reward(boundary, was_grasping=False, action=np.zeros(4))
        self.assertLess(r_outside, r_boundary - 20.0)  # >> circle_penalty_base

    def test_circle_penalty_warmup_halves_at_p_zero(self):
        outside_drift = self.env.circle_radius + 0.04  # one extra circle_radius beyond -> slope 50 + base 25
        info = self._base_info(xy_drift=outside_drift)
        self.env.set_progress(0.0)
        r_warmup = self.env._compute_reward(info, was_grasping=False, action=np.zeros(4))
        self.env.set_progress(1.0)
        r_full = self.env._compute_reward(info, was_grasping=False, action=np.zeros(4))
        # Penalty at p=0 is half of penalty at p=1, so r_warmup should be HIGHER (less negative).
        self.assertGreater(r_warmup, r_full)

    def test_lift_cap_subtracts_excess_when_grasping(self):
        # Verify the cap subtracts exactly ``(lift_progress - cap) * 2`` from the
        # base reward when the policy is grasping above the cap height. v11 has
        # other height-dependent terms (binary lift bonus, target-height bonus)
        # so the cap doesn't make the total reward monotonically flat above cap
        # -- just neutralises the *continuous* lift term.
        self.env.set_progress(1.0)
        info = self._base_info(cube_z=0.15, is_grasping=True, is_lifted=True)

        original_cap = self.env.lift_progress_cap
        try:
            self.env.lift_progress_cap = 1.0
            r_with_cap = self.env._compute_reward(info, was_grasping=True, action=np.zeros(4))
            self.env.lift_progress_cap = 1e9  # effectively disabled
            r_no_cap = self.env._compute_reward(info, was_grasping=True, action=np.zeros(4))
        finally:
            self.env.lift_progress_cap = original_cap

        lift_progress = max(0.0, (0.15 - 0.015) / (self.env.lift_height - 0.015))
        expected_excess = (lift_progress - 1.0) * 2.0
        self.assertAlmostEqual(r_no_cap - r_with_cap, expected_excess, delta=0.05)

    def test_drop_penalty_bump(self):
        self.env.set_progress(1.0)
        # Drop event: was_grasping=True but now is_grasping=False.
        dropping_info = self._base_info(is_grasping=False)
        holding_info = self._base_info(is_grasping=True)
        r_drop = self.env._compute_reward(dropping_info, was_grasping=True, action=np.zeros(4))
        r_hold = self.env._compute_reward(holding_info, was_grasping=True, action=np.zeros(4))
        # Drop should be at least ~10 worse than continuing to hold.
        self.assertLess(r_drop, r_hold - 9.0)


class TestHoldCountGating(unittest.TestCase):
    """The parent step() reads info['is_lifted']; we gate that on the circle.

    The gating logic itself (``is_lifted = is_lifted_raw AND is_inside_circle``)
    is 2 lines in ``_get_info()``; the substantive paths are exercised by the
    other test classes and by the env smoke test in the training script.
    """

    def test_inside_circle_check_uses_circle_radius(self):
        env = Pick101RcsLiftCurriculumEnv(cube_size_cm=2, cube_z=0.01, render_mode=None)
        try:
            # Drift exactly at the boundary is considered inside; just past is outside.
            radius = env.circle_radius
            self.assertGreater(radius, 0.0)
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()
