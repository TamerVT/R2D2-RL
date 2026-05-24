"""pick-101-style lift env backed by the Project 3/RCS SO-101 scene.

This keeps the policy-facing contract from pick-101's ``LiftCubeCartesianEnv``:

- observation: 21-D state vector
- action: 4-D ``delta_xyz + gripper`` Cartesian command
- reward: pick-101 reward versions, including v11

The MuJoCo model comes from ``Project3SO101Env`` instead of pick-101's standalone
``models/so101/lift_cube.xml``, so training uses the same patched RCS robot,
finger pads, and 3 cm cube assets that the hybrid pipeline deploys on.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

PROJECT3_ROOT = Path(__file__).resolve().parents[2]
PICK101_ROOT = PROJECT3_ROOT / "external" / "pick-101"
if str(PICK101_ROOT) not in sys.path:
    sys.path.insert(0, str(PICK101_ROOT))

from src.controllers.ik_controller import IKController
from src.envs.lift_cube import LiftCubeCartesianEnv
from src.envs.rewards import REWARD_FUNCTIONS

from envs.project3_so101_env import CubeSpec, Project3SO101Config, Project3SO101Env


class Pick101RcsLiftEnv(gym.Env):
    """State-based lift env using the Project 3/RCS scene."""

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 30}

    def __init__(
        self,
        render_mode: str | None = None,
        max_episode_steps: int = 300,
        action_scale: float = 0.02,
        lift_height: float = 0.08,
        hold_steps: int = 150,
        reward_type: str = "dense",
        reward_version: str = "v11",
        curriculum_stage: int = 3,
        lock_wrist: bool = True,
        cube_color: str = "green",
        cube_xy: tuple[float, float] = (0.25, 0.0),
        cube_jitter_xy: float = 0.02,
        cube_z: float = 0.01,
        cube_size_cm: int = 2,
        robot_z_offset: float = -0.03,
        settle_steps: int = 50,
    ) -> None:
        super().__init__()
        if curriculum_stage != 3:
            raise ValueError("Pick101RcsLiftEnv currently supports curriculum_stage=3 only.")

        self.render_mode = render_mode
        self.max_episode_steps = int(max_episode_steps)
        self.action_scale = float(action_scale)
        self.lift_height = float(lift_height)
        self.hold_steps = int(hold_steps)
        self.reward_type = reward_type
        self.reward_version = reward_version
        self.curriculum_stage = int(curriculum_stage)
        self.lock_wrist = bool(lock_wrist)
        self.cube_color = cube_color
        self.cube_xy = np.asarray(cube_xy, dtype=np.float64).reshape(2)
        self.cube_jitter_xy = float(cube_jitter_xy)
        self.cube_z = float(cube_z)
        self.cube_size_cm = int(cube_size_cm)
        self.settle_steps = int(settle_steps)

        p3_cfg = Project3SO101Config(
            cubes=[
                CubeSpec(
                    color=cube_color,
                    xy=(float(self.cube_xy[0]), float(self.cube_xy[1])),
                    z=self.cube_z,
                    size_cm=self.cube_size_cm,
                )
            ],
            enable_wrist_camera=False,
            headless=True,
            robot_z_offset=float(robot_z_offset),
        )
        self._scene = Project3SO101Env(p3_cfg)
        self._rcs_env = self._scene.create_env(self._scene.config())
        self._rcs_env.reset(seed=0)
        self.sim = self._rcs_env.get_wrapper_attr("sim")
        self.model = self.sim.model
        self.data = self.sim.data

        self.n_joints = 6
        self.ctrl_ranges = self.model.actuator_ctrlrange.copy()
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(4,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(21,), dtype=np.float32)

        self._static_pad_geom_id = _id_by_suffix(
            self.model, mujoco.mjtObj.mjOBJ_GEOM, "static_finger_pad"
        )
        self._moving_pad_geom_id = _id_by_suffix(
            self.model, mujoco.mjtObj.mjOBJ_GEOM, "moving_finger_pad"
        )
        self._cube_geom_id = _id_by_suffix(self.model, mujoco.mjtObj.mjOBJ_GEOM, "box_geom")
        self._cube_body_id = _id_by_suffix(self.model, mujoco.mjtObj.mjOBJ_BODY, "box_body")
        self._cube_joint_id = _id_by_suffix(self.model, mujoco.mjtObj.mjOBJ_JOINT, "box_joint")
        self._cube_qpos_addr = int(self.model.jnt_qposadr[self._cube_joint_id])
        self._gripper_joint_id = _id_by_suffix(self.model, mujoco.mjtObj.mjOBJ_JOINT, "6")
        self._gripper_qpos_addr = int(self.model.jnt_qposadr[self._gripper_joint_id])

        self.ik = IKController(self.model, self.data, end_effector_site="robotgripperframe")
        self._renderer = None
        self._target_ee_pos: np.ndarray | None = None
        self._step_count = 0
        self._hold_count = 0
        self._was_grasping = False
        self._prev_action = np.zeros(4, dtype=np.float32)

        if render_mode == "human":
            self._renderer = mujoco.Renderer(self.model)

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        self._rcs_env.reset(seed=seed)
        self.sim = self._rcs_env.get_wrapper_attr("sim")
        self.model = self.sim.model
        self.data = self.sim.data
        self.ik.model = self.model
        self.ik.data = self.data

        cube_xy = self.cube_xy.copy()
        if self.np_random is not None and self.cube_jitter_xy > 0:
            cube_xy += self.np_random.uniform(-self.cube_jitter_xy, self.cube_jitter_xy, size=2)
        self.data.qpos[self._cube_qpos_addr : self._cube_qpos_addr + 7] = [
            cube_xy[0],
            cube_xy[1],
            self.cube_z,
            1.0,
            0.0,
            0.0,
            0.0,
        ]

        # Same top-down stage-3 reset idea as pick-101: wrist open and above the
        # cube, with wrist roll horizontal.
        gripper_open_ctrl = _map_gripper_action(self.model, 0.3)
        self.data.qpos[:6] = [0.0, 0.0, 0.0, np.pi / 2, np.pi / 2, gripper_open_ctrl]
        self.data.qvel[:6] = 0.0
        self.data.ctrl[:6] = self.data.qpos[:6]
        mujoco.mj_forward(self.model, self.data)

        for _ in range(max(self.settle_steps, 0)):
            mujoco.mj_step(self.model, self.data)

        actual_cube_pos = self._cube_pos()
        above_pos = actual_cube_pos.copy()
        above_pos[1] -= 0.015
        above_pos[2] = actual_cube_pos[2] + 0.005 + 0.03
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
        return self._get_obs(), self._get_info()

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        action = np.clip(np.asarray(action, dtype=np.float32).reshape(4), -1.0, 1.0)
        if self._target_ee_pos is None:
            self._target_ee_pos = self.ik.get_ee_position().copy()
        self._target_ee_pos += action[:3].astype(np.float64) * self.action_scale
        self._target_ee_pos[0] = np.clip(self._target_ee_pos[0], 0.1, 0.5)
        self._target_ee_pos[1] = np.clip(self._target_ee_pos[1], -0.3, 0.3)
        self._target_ee_pos[2] = np.clip(self._target_ee_pos[2], 0.01, 0.4)

        if self.lock_wrist:
            ctrl = self.ik.step_toward_target(
                self._target_ee_pos,
                gripper_action=float(action[3]),
                gain=0.5,
                locked_joints=[4],
            )
            ctrl[4] = np.pi / 2
        else:
            ctrl = self.ik.step_toward_target(
                self._target_ee_pos,
                gripper_action=float(action[3]),
                gain=0.5,
            )

        self.data.ctrl[:] = ctrl
        for _ in range(10):
            mujoco.mj_step(self.model, self.data)

        self._step_count += 1
        obs = self._get_obs()
        info = self._get_info()
        if info["is_lifted"]:
            self._hold_count += 1
        else:
            self._hold_count = 0
        info["hold_count"] = self._hold_count
        info["is_success"] = self._hold_count >= self.hold_steps

        reward = self._compute_reward(info, was_grasping=self._was_grasping, action=action)
        self._was_grasping = bool(info["is_grasping"])
        self._prev_action = action.copy()
        terminated = bool(info["is_success"])
        truncated = self._step_count >= self.max_episode_steps
        return obs, float(reward), terminated, truncated, info

    def render(self, camera: str = "wide") -> np.ndarray | None:
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, height=480, width=640)
        cam = mujoco.MjvCamera()
        if camera == "closeup":
            cam.lookat[:] = [0.25, 0.0, 0.03]
            cam.distance = 0.35
            cam.azimuth = 90
            cam.elevation = -15
        elif camera == "wide2":
            cam.lookat[:] = [0.25, 0.0, 0.05]
            cam.distance = 0.8
            cam.azimuth = 45
            cam.elevation = -25
        else:
            cam.lookat[:] = [0.25, 0.0, 0.05]
            cam.distance = 0.8
            cam.azimuth = 135
            cam.elevation = -25
        self._renderer.update_scene(self.data, camera=cam)
        return self._renderer.render()

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
        close = getattr(self._rcs_env, "close", None)
        if callable(close):
            close()

    def _get_obs(self) -> np.ndarray:
        gripper_mat = self.ik.get_ee_orientation()
        obs = np.concatenate(
            [
                self.data.qpos[: self.n_joints].copy(),
                self.data.qvel[: self.n_joints].copy(),
                self.ik.get_ee_position(),
                LiftCubeCartesianEnv._rotation_matrix_to_euler(gripper_mat),
                self._cube_pos(),
            ]
        )
        return obs.astype(np.float32)

    def _get_info(self) -> dict[str, Any]:
        gripper_pos = self.ik.get_ee_position()
        cube_pos = self._cube_pos()
        cube_z = float(cube_pos[2])
        is_grasping = self._is_grasping()
        is_lifted = is_grasping and cube_z > self.lift_height
        has_static_contact, has_moving_contact = self._check_cube_contacts()
        return {
            "gripper_to_cube": float(np.linalg.norm(gripper_pos - cube_pos)),
            "cube_pos": cube_pos.copy(),
            "cube_z": cube_z,
            "gripper_pos": gripper_pos.copy(),
            "gripper_state": float(self.data.qpos[self._gripper_qpos_addr]),
            "has_gripper_contact": has_static_contact,
            "has_jaw_contact": has_moving_contact,
            "is_grasping": is_grasping,
            "is_lifted": is_lifted,
            "hold_count": self._hold_count,
            "is_success": self._hold_count >= self.hold_steps,
        }

    def _compute_reward(
        self,
        info: dict[str, Any],
        was_grasping: bool = False,
        action: np.ndarray | None = None,
    ) -> float:
        if self.reward_type == "sparse":
            return 0.0 if info["is_success"] else -1.0
        reward_fn = REWARD_FUNCTIONS.get(self.reward_version)
        if reward_fn is None:
            raise ValueError(f"Unknown reward version: {self.reward_version}")
        return float(reward_fn(self, info, was_grasping=was_grasping, action=action))

    def _cube_pos(self) -> np.ndarray:
        return np.asarray(self.data.xpos[self._cube_body_id], dtype=np.float64).copy()

    def _check_cube_contacts(self) -> tuple[bool, bool]:
        has_static = False
        has_moving = False
        for idx in range(self.data.ncon):
            geom1 = int(self.data.contact[idx].geom1)
            geom2 = int(self.data.contact[idx].geom2)
            other = None
            if geom1 == self._cube_geom_id:
                other = geom2
            elif geom2 == self._cube_geom_id:
                other = geom1
            if other == self._static_pad_geom_id:
                has_static = True
            if other == self._moving_pad_geom_id:
                has_moving = True
        return has_static, has_moving

    def _is_grasping(self) -> bool:
        is_closed = float(self.data.qpos[self._gripper_qpos_addr]) < 0.25
        has_static_contact, has_moving_contact = self._check_cube_contacts()
        return bool(is_closed and has_static_contact and has_moving_contact)


def _id_by_suffix(model: mujoco.MjModel, obj_type: mujoco.mjtObj, suffix: str) -> int:
    exact = mujoco.mj_name2id(model, obj_type, suffix)
    if exact >= 0:
        return int(exact)
    count = {
        mujoco.mjtObj.mjOBJ_GEOM: model.ngeom,
        mujoco.mjtObj.mjOBJ_BODY: model.nbody,
        mujoco.mjtObj.mjOBJ_JOINT: model.njnt,
        mujoco.mjtObj.mjOBJ_SITE: model.nsite,
    }[obj_type]
    matches = []
    for idx in range(count):
        name = mujoco.mj_id2name(model, obj_type, idx)
        if name and name.endswith(suffix):
            matches.append(idx)
    if len(matches) != 1:
        raise ValueError(f"Expected one MuJoCo {obj_type} ending with {suffix!r}, found {matches}")
    return int(matches[0])


def _map_gripper_action(model: mujoco.MjModel, gripper_action: float) -> float:
    ctrl_range = model.actuator_ctrlrange[5]
    normalized = (float(gripper_action) + 1.0) / 2.0
    return float(normalized * (ctrl_range[1] - ctrl_range[0]) + ctrl_range[0])
