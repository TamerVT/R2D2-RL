"""Curriculum fine-tune env for the 1.2 M state SAC teacher.

Extends :class:`Pick101RcsLiftEnv` with a progressive randomization curriculum
(cube XY jitter, cube yaw, arm initial pose) and a circle-drift penalty. The
observation and action spaces are unchanged from the teacher so a trained SAC
checkpoint can be resumed with :meth:`stable_baselines3.SAC.load`.

Yaw randomization here is *domain randomization* only -- the cube is 4-fold
symmetric so the policy cannot observe yaw; randomizing it during training
makes the policy yaw-agnostic. See the approved plan
``by-searching-up-the-gleaming-bonbon.md`` for the rationale.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import gymnasium as gym
import mujoco
import numpy as np

PROJECT3_ROOT = Path(__file__).resolve().parents[2]
PICK101_ROOT = PROJECT3_ROOT / "external" / "pick-101"
if str(PICK101_ROOT) not in sys.path:
    sys.path.insert(0, str(PICK101_ROOT))

from src.envs.rewards import REWARD_FUNCTIONS  # noqa: E402

from envs.pick101_rcs_lift_env import Pick101RcsLiftEnv, _map_gripper_action  # noqa: E402

N_ARM_JOINTS = 5


class Pick101RcsLiftCurriculumEnv(Pick101RcsLiftEnv):
    """``Pick101RcsLiftEnv`` with a progressive init/yaw curriculum + circle penalty."""

    def __init__(
        self,
        *,
        # Curriculum widths (linear in progress p in [0, 1]):
        base_xy_jitter: float = 0.02,
        max_xy_jitter: float = 0.08,
        base_yaw_deg: float = 0.0,
        max_yaw_deg: float = 45.0,
        base_arm_xy_offset: float = 0.005,
        max_arm_xy_offset: float = 0.035,
        base_arm_z_low: float = 0.035,
        base_arm_z_high: float = 0.045,
        max_arm_z_extra: float = 0.025,
        # Circle penalty params:
        circle_radius: float = 0.04,
        circle_penalty_base: float = 25.0,
        circle_penalty_slope: float = 50.0,
        # Penalty ramp -- start at 50% weight, full weight at p>=warmup_until.
        circle_penalty_warmup_until: float = 0.3,
        # Reward extension params:
        drop_penalty_extra: float = 8.0,  # adds on top of v11's -2 -> total -10
        lift_progress_cap: float = 1.0,
        # Forwarded to base env (all base-env kwargs except cube_jitter_xy).
        **base_kwargs: Any,
    ) -> None:
        # The base env's per-reset cube_jitter_xy is overridden by our curriculum;
        # force it to 0 to avoid double jitter.
        base_kwargs["cube_jitter_xy"] = 0.0
        super().__init__(**base_kwargs)

        self.base_xy_jitter = float(base_xy_jitter)
        self.max_xy_jitter = float(max_xy_jitter)
        self.base_yaw_deg = float(base_yaw_deg)
        self.max_yaw_deg = float(max_yaw_deg)
        self.base_arm_xy_offset = float(base_arm_xy_offset)
        self.max_arm_xy_offset = float(max_arm_xy_offset)
        self.base_arm_z_low = float(base_arm_z_low)
        self.base_arm_z_high = float(base_arm_z_high)
        self.max_arm_z_extra = float(max_arm_z_extra)

        self.circle_radius = float(circle_radius)
        self.circle_penalty_base = float(circle_penalty_base)
        self.circle_penalty_slope = float(circle_penalty_slope)
        self.circle_penalty_warmup_until = float(circle_penalty_warmup_until)

        self.drop_penalty_extra = float(drop_penalty_extra)
        self.lift_progress_cap = float(lift_progress_cap)

        self._progress: float = 0.0
        self._cube_xy_reset: np.ndarray = np.zeros(2, dtype=np.float64)

    # ------------------------------------------------------------- curriculum

    def set_progress(self, p: float) -> None:
        """Clamp and store the curriculum progress scalar."""
        self._progress = float(min(1.0, max(0.0, p)))

    def get_progress(self) -> float:
        return float(self._progress)

    def _lerp(self, lo: float, hi: float) -> float:
        return lo + (hi - lo) * self._progress

    def curriculum_xy_jitter(self) -> float:
        return self._lerp(self.base_xy_jitter, self.max_xy_jitter)

    def curriculum_yaw_rad(self) -> float:
        return np.deg2rad(self._lerp(self.base_yaw_deg, self.max_yaw_deg))

    def curriculum_arm_xy_offset(self) -> float:
        return self._lerp(self.base_arm_xy_offset, self.max_arm_xy_offset)

    def curriculum_arm_z_range(self) -> tuple[float, float]:
        z_low = self.base_arm_z_low
        z_high = self.base_arm_z_high + self.max_arm_z_extra * self._progress
        return z_low, z_high

    def _circle_penalty_weight(self) -> float:
        warmup = max(self.circle_penalty_warmup_until, 1e-3)
        if self._progress < warmup:
            return 0.5 + 0.5 * self._progress / warmup
        return 1.0

    # ----------------------------------------------------------------- reset

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        # Bypass Pick101RcsLiftEnv.reset entirely; replicate its work with
        # curriculum-scaled randomization. Calling gym.Env.reset sets up np_random.
        gym.Env.reset(self, seed=seed)
        self._rcs_env.reset(seed=seed)
        self.sim = self._rcs_env.get_wrapper_attr("sim")
        self.model = self.sim.model
        self.data = self.sim.data
        self.ik.model = self.model
        self.ik.data = self.data

        # Cube XY: curriculum-scaled jitter around the configured cube_xy.
        cube_xy = self.cube_xy.copy()
        jitter = self.curriculum_xy_jitter()
        if jitter > 0:
            cube_xy = cube_xy + self.np_random.uniform(-jitter, jitter, size=2)

        # Cube yaw: curriculum-scaled, uniform in [-yaw_max, +yaw_max].
        yaw_max = self.curriculum_yaw_rad()
        cube_yaw = float(self.np_random.uniform(-yaw_max, yaw_max)) if yaw_max > 0 else 0.0
        # MuJoCo quaternion order is wxyz.
        half = 0.5 * cube_yaw
        cube_quat_wxyz = np.array([np.cos(half), 0.0, 0.0, np.sin(half)], dtype=np.float64)

        self.data.qpos[self._cube_qpos_addr : self._cube_qpos_addr + 3] = [
            cube_xy[0],
            cube_xy[1],
            self.cube_z,
        ]
        self.data.qpos[self._cube_qpos_addr + 3 : self._cube_qpos_addr + 7] = cube_quat_wxyz

        # Top-down stage-3 arm reset (same as Pick101RcsLiftEnv).
        gripper_open_ctrl = _map_gripper_action(self.model, 0.3)
        self.data.qpos[:6] = [0.0, 0.0, 0.0, np.pi / 2, np.pi / 2, gripper_open_ctrl]
        self.data.qvel[:6] = 0.0
        self.data.ctrl[:6] = self.data.qpos[:6]
        mujoco.mj_forward(self.model, self.data)

        for _ in range(max(self.settle_steps, 0)):
            mujoco.mj_step(self.model, self.data)

        # IK to a curriculum-scaled "above cube" target.
        actual_cube_pos = self._cube_pos()
        arm_xy_offset = self.curriculum_arm_xy_offset()
        z_low, z_high = self.curriculum_arm_z_range()
        if arm_xy_offset > 0:
            dx = float(self.np_random.uniform(-arm_xy_offset, arm_xy_offset))
            dy = float(self.np_random.uniform(-arm_xy_offset, arm_xy_offset))
        else:
            dx, dy = 0.0, 0.0
        above_pos = actual_cube_pos.copy()
        above_pos[0] = actual_cube_pos[0] + dx
        above_pos[1] = actual_cube_pos[1] - 0.015 + dy
        above_pos[2] = actual_cube_pos[2] + float(self.np_random.uniform(z_low, z_high))

        locked_joints = [3, 4] if self.lock_wrist else []
        for _ in range(100):
            ctrl = self.ik.step_toward_target(
                above_pos,
                gripper_action=0.3,
                gain=0.5,
                locked_joints=locked_joints,
            )
            self.data.ctrl[:] = ctrl
            mujoco.mj_step(self.model, self.data)

        mujoco.mj_forward(self.model, self.data)

        self._target_ee_pos = self.ik.get_ee_position().copy()
        self._step_count = 0
        self._hold_count = 0
        self._was_grasping = False
        self._prev_action = np.zeros(4, dtype=np.float32)
        self._cube_xy_reset = self._cube_pos()[:2].copy()
        return self._get_obs(), self._get_info()

    # --------------------------------------------------------------- info

    def _get_info(self) -> dict[str, Any]:
        info = super()._get_info()
        cube_xy = self._cube_pos()[:2]
        xy_drift = float(np.linalg.norm(cube_xy - self._cube_xy_reset))
        info["xy_drift"] = xy_drift
        info["is_inside_circle"] = bool(xy_drift <= self.circle_radius)
        # Preserve the raw lift signal for diagnostics; gate the consumed signal
        # on the circle so the parent's step() hold_count logic only accumulates
        # when the cube has both been lifted and stayed within the circle.
        info["is_lifted_raw"] = bool(info["is_lifted"])
        info["is_lifted"] = bool(info["is_lifted_raw"] and info["is_inside_circle"])
        info["curriculum_progress"] = float(self._progress)
        return info

    # --------------------------------------------------------------- reward

    def _compute_reward(
        self,
        info: dict[str, Any],
        was_grasping: bool = False,
        action: np.ndarray | None = None,
    ) -> float:
        # Start from pick-101's v11 (the teacher was trained on this).
        base_reward = float(REWARD_FUNCTIONS["v11"](self, info, was_grasping=was_grasping, action=action))

        # Lift cap: v11 adds `lift_progress * 2.0` when grasping, unbounded above 1.0.
        # If lift_progress > cap, refund the excess so throwing the cube higher
        # doesn't keep accruing reward.
        cube_z = float(info.get("cube_z", 0.0))
        lift_progress = max(0.0, (cube_z - 0.015) / max(self.lift_height - 0.015, 1e-6))
        if info.get("is_grasping", False) and lift_progress > self.lift_progress_cap:
            base_reward -= (lift_progress - self.lift_progress_cap) * 2.0

        # Drop penalty bump: v11 already subtracts -2 on drop; add another
        # ``drop_penalty_extra`` so the total matches the planned -10.
        if was_grasping and not info.get("is_grasping", False):
            base_reward -= self.drop_penalty_extra

        # Circle penalty: heavy soft penalty if the cube has drifted out of the
        # 4 cm circle around its reset position. Weighted by the curriculum
        # warmup ramp so the critic has time to adapt.
        xy_drift = float(info.get("xy_drift", 0.0))
        circle_penalty = 0.0
        if xy_drift > self.circle_radius:
            extra = (xy_drift - self.circle_radius) / max(self.circle_radius, 1e-6)
            circle_penalty = self.circle_penalty_base + self.circle_penalty_slope * extra
            circle_penalty *= self._circle_penalty_weight()

        return base_reward - circle_penalty
