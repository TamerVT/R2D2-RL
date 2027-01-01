"""Joint-space controller for the hybrid pipeline when the RL policy is used.

RCS's SO-101 cartesian IK cannot move the 5-DOF arm in XY (a fixed 6-DOF pose
over-constrains it), so the whole hybrid run uses a ``ControlMode.JOINTS`` env
and this controller drives every classical phase in joint space:

- **big XY moves** (approach, transport) -> the pregrasp regressor maps the
  target XY to a reaching joint configuration;
- **vertical moves** (lift) -> ``rcs.common.Pin`` IK, which solves cleanly for
  z-only targets.

It satisfies the executor's ``WaypointController`` protocol (``execute``) and
also exposes ``step_joints`` / ``step_delta`` / ``last_obs`` / ``robot_xyz`` so
the wrist-camera observer and the RL adapter can share one control path.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import rcs

from planning.hybrid_waypoint_planner import Waypoint
from rl.cube_pose import get_robot, regressor_pregrasp_joints

N_ARM_JOINTS = 5


@dataclass
class JointHybridController:
    """Drive classical hybrid phases in joint space on a ``ControlMode.JOINTS`` env."""

    env: Any
    regressor: Any  # LoadedPregraspRegressor
    max_iters_per_waypoint: int = 60
    max_joint_step: float = 0.06  # rad/step (RCS clamps at ~0.087)
    joint_tol: float = 0.02  # rad; "reached" when every joint is within this
    xy_regressor_threshold: float = 0.03  # m; bigger XY move -> use the regressor

    last_obs: dict[str, Any] | None = field(default=None, init=False)
    last_info: dict[str, Any] | None = field(default=None, init=False)
    step_count: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        so101 = rcs.common.RobotType("SO101")
        self._pin = rcs.common.Pin(rcs.ROBOTS[so101].mjcf_model_path, "gripper")
        self._robot = get_robot(self.env)

    # --------------------------------------------------------------- stepping

    def reset(self, seed: int | None = None):
        obs, info = self.env.reset(seed=seed)
        self.last_obs, self.last_info, self.step_count = obs, info, 0
        return obs, info

    def step_joints(self, joint_delta: np.ndarray, gripper: float | None = None):
        """Apply a 5-D joint delta + gripper through the joint-mode env."""
        joint_delta = np.asarray(joint_delta, dtype=np.float64).reshape(N_ARM_JOINTS)
        if gripper is None:
            gripper = self._current_gripper()
        action: dict = {}
        for robot_key, robot_space in self.env.action_space.spaces.items():
            sub: dict = {}
            for key in getattr(robot_space, "spaces", {}):
                if key == "gripper":
                    sub[key] = np.array([float(np.clip(gripper, 0.0, 1.0))], dtype=np.float32)
                else:  # "joints"
                    sub[key] = joint_delta.copy()
            action[robot_key] = sub
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.last_obs, self.last_info = obs, info
        self.step_count += 1
        return obs, reward, terminated, truncated, info

    def step_delta(self, delta_xyz: np.ndarray, gripper: float | None = None):
        """Compatibility shim for the wrist observer (it only passes zeros).

        A cartesian translation cannot be commanded on this 5-DOF arm, so this
        advances the sim one step holding the current joints (and gripper).
        """
        return self.step_joints(np.zeros(N_ARM_JOINTS), gripper)

    # ------------------------------------------------------------- properties

    @property
    def robot_xyz(self) -> np.ndarray:
        if self.last_obs is None:
            raise RuntimeError("Controller has no observation; call reset first.")
        return np.asarray(self.last_obs["robot"]["xyzrpy"], dtype=np.float64).reshape(6)[:3]

    def _arm_joints(self) -> np.ndarray:
        return np.asarray(self.last_obs["robot"]["joints"], dtype=np.float64).reshape(N_ARM_JOINTS)

    def _full_joints(self) -> np.ndarray:
        sim = self.env.get_wrapper_attr("sim")
        return np.asarray(sim.data.qpos[: N_ARM_JOINTS + 1], dtype=np.float64)

    def _current_gripper(self) -> float:
        if not isinstance(self.last_obs, dict):
            return 1.0
        try:
            return float(np.asarray(self.last_obs["robot"]["gripper"], dtype=np.float64).reshape(-1)[0])
        except (KeyError, TypeError, ValueError, IndexError):
            return 1.0

    # ---------------------------------------------------------------- execute

    def execute(self, waypoints: Sequence[Waypoint]) -> bool:
        """Drive each waypoint in joint space (regressor for XY, Pin IK for z)."""
        if self.last_obs is None:
            self.reset(seed=0)
        for waypoint in waypoints:
            target = self._target_joints(waypoint)
            if target is None:
                return False
            gripper = waypoint.gripper
            for _ in range(self.max_iters_per_waypoint):
                error = target - self._arm_joints()
                if float(np.max(np.abs(error))) <= self.joint_tol:
                    break
                step = np.clip(error, -self.max_joint_step, self.max_joint_step)
                _, _, terminated, truncated, _ = self.step_joints(step, gripper)
                if terminated or truncated:
                    return False
            # Settle one step on the final joint + gripper command.
            self.step_joints(np.zeros(N_ARM_JOINTS), gripper)
        return True

    def _target_joints(self, waypoint: Waypoint) -> np.ndarray | None:
        """Joint target for a waypoint: regressor for XY moves, Pin IK for z."""
        wp_xy = np.asarray(waypoint.xyz_base, dtype=np.float64).reshape(3)[:2]
        if float(np.linalg.norm(wp_xy - self.robot_xyz[:2])) > self.xy_regressor_threshold:
            # Big XY move (approach / transport): the pregrasp regressor maps a
            # target XY to a reaching joint configuration.
            return regressor_pregrasp_joints(self.regressor, wp_xy)
        # Vertical move (lift): Pin IK solves cleanly for a z-only delta.
        q6 = self._full_joints()
        fk = self._pin.forward(q6)
        dz = float(waypoint.xyz_base[2]) - float(self.robot_xyz[2])
        target_pose = rcs.common.Pose(
            fk.rotation_q(), np.asarray(fk.translation(), dtype=np.float64) + np.array([0.0, 0.0, dz])
        )
        q_sol = self._pin.inverse(target_pose, q6)
        if q_sol is None:
            return self._arm_joints()  # unreachable -> hold (best effort)
        return np.asarray(q_sol, dtype=np.float64)[:N_ARM_JOINTS]


def load_regressor(checkpoint: str | Path, device: str = "cpu"):
    """Load the pregrasp regressor used for the joint-space XY moves."""
    try:
        from control.pregrasp_joint_regressor import load_pregrasp_checkpoint
    except ImportError:  # pragma: no cover
        from simulation.control.pregrasp_joint_regressor import load_pregrasp_checkpoint
    return load_pregrasp_checkpoint(str(checkpoint), device=device)
