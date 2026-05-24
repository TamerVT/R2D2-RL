"""Adapter for deploying a pick-101 SAC align/grasp policy in the RCS sim.

The policy/model definition stays in pick-101/stable-baselines3. This module
only builds the 21-D state vector that pick-101's ``LiftCubeCartesianEnv``
uses, applies the saved VecNormalize statistics, and forwards the predicted
Cartesian action through :class:`RcsWaypointController`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from control.waypoint_controller import RcsWaypointController
from estimation.block_belief import BlockBelief


PICK101_OBS_DIM = 21
PICK101_ACTION_DIM = 4
DEFAULT_PICK101_ACTION_SCALE = 0.02
DEFAULT_PICK101_MAX_STEPS = 300
DEFAULT_PICK101_CUBE_Z = 0.015


@dataclass(frozen=True)
class Pick101Artifacts:
    """Resolved pick-101 checkpoint paths."""

    model_path: Path
    vec_normalize_path: Path | None = None


def resolve_pick101_artifacts(
    run_dir: str | Path | None = None,
    model_path: str | Path | None = None,
    vec_normalize_path: str | Path | None = None,
) -> Pick101Artifacts | None:
    """Resolve a pick-101 run directory or explicit model path.

    ``run_dir`` follows pick-101's training layout. Prefer the best model when
    it exists, then the final model, then the latest checkpoint.
    """

    resolved_model = Path(model_path).expanduser() if model_path is not None else None
    resolved_vec = Path(vec_normalize_path).expanduser() if vec_normalize_path is not None else None

    if run_dir is not None:
        run_path = Path(run_dir).expanduser()
        if resolved_model is None:
            candidates = [
                run_path / "best_model" / "best_model.zip",
                run_path / "final_model.zip",
                *sorted((run_path / "checkpoints").glob("*.zip"), reverse=True),
            ]
            resolved_model = next((path for path in candidates if path.exists()), None)
        if resolved_vec is None:
            candidate = run_path / "vec_normalize.pkl"
            if candidate.exists():
                resolved_vec = candidate

    if resolved_model is None:
        return None

    if not resolved_model.exists():
        raise FileNotFoundError(f"pick-101 SAC model not found: {resolved_model}")
    if resolved_vec is not None and not resolved_vec.exists():
        raise FileNotFoundError(f"pick-101 VecNormalize stats not found: {resolved_vec}")
    return Pick101Artifacts(model_path=resolved_model, vec_normalize_path=resolved_vec)


def build_pick101_observation(
    controller: RcsWaypointController,
    belief: BlockBelief,
    *,
    cube_z: float = DEFAULT_PICK101_CUBE_Z,
) -> np.ndarray:
    """Build pick-101's 21-D observation from the current RCS sim state."""

    sim = _sim_from_controller(controller)
    joint_pos = _first_n(getattr(sim.data, "qpos", []), 6)
    joint_vel = _first_n(getattr(sim.data, "qvel", []), 6)
    gripper_pos, gripper_euler = _gripper_pose(controller, sim)
    cube_xy = np.asarray(belief.mean_xy, dtype=np.float64).reshape(2)
    cube_pos = np.array([cube_xy[0], cube_xy[1], cube_z], dtype=np.float64)

    obs = np.concatenate([joint_pos, joint_vel, gripper_pos, gripper_euler, cube_pos])
    if obs.shape != (PICK101_OBS_DIM,):
        raise RuntimeError(f"Expected pick-101 observation shape {(PICK101_OBS_DIM,)}, got {obs.shape}")
    return obs.astype(np.float32)


def pick101_action_to_controller(
    action: np.ndarray,
    *,
    action_scale: float = DEFAULT_PICK101_ACTION_SCALE,
) -> tuple[np.ndarray, float]:
    """Convert pick-101's normalized action into an RCS delta/gripper command."""

    clipped = np.clip(np.asarray(action, dtype=np.float64).reshape(PICK101_ACTION_DIM), -1.0, 1.0)
    delta_xyz = clipped[:3] * float(action_scale)
    gripper = float((clipped[3] + 1.0) * 0.5)
    return delta_xyz.astype(np.float64), float(np.clip(gripper, 0.0, 1.0))


def normalize_pick101_observation(obs: np.ndarray, vec_normalize: Any | None) -> np.ndarray:
    """Apply pick-101 VecNormalize statistics when available."""

    batched = np.asarray(obs, dtype=np.float32).reshape(1, PICK101_OBS_DIM)
    if vec_normalize is None:
        return batched
    try:
        normalized = vec_normalize.normalize_obs(batched.copy())
    except AttributeError:
        obs_rms = vec_normalize.obs_rms
        normalized = (batched - obs_rms.mean) / np.sqrt(obs_rms.var + vec_normalize.epsilon)
        normalized = np.clip(normalized, -vec_normalize.clip_obs, vec_normalize.clip_obs)
    return np.asarray(normalized, dtype=np.float32).reshape(1, PICK101_OBS_DIM)


@dataclass
class Pick101AlignGraspPolicy:
    """Hybrid-runtime local policy backed by a pick-101 SAC checkpoint."""

    controller: RcsWaypointController
    config: dict[str, Any]
    model_path: str | Path
    vec_normalize_path: str | Path | None = None
    action_scale: float = DEFAULT_PICK101_ACTION_SCALE
    max_steps: int = DEFAULT_PICK101_MAX_STEPS
    cube_z: float | None = None
    deterministic: bool = True
    device: str = "auto"

    def __post_init__(self) -> None:
        model_path = Path(self.model_path).expanduser()
        if not model_path.exists():
            raise FileNotFoundError(f"pick-101 SAC model not found: {model_path}")
        if self.max_steps < 1:
            raise ValueError("max_steps must be >= 1.")
        if self.action_scale <= 0:
            raise ValueError("action_scale must be positive.")

        from stable_baselines3 import SAC

        self.model = SAC.load(str(model_path), device=self.device)
        self.vec_normalize = (
            _load_vec_normalize(Path(self.vec_normalize_path).expanduser())
            if self.vec_normalize_path is not None
            else None
        )
        if self.cube_z is None:
            workspace = self.config.get("workspace") or {}
            self.cube_z = float(workspace.get("z_object_center", DEFAULT_PICK101_CUBE_Z))

    def run(self, phase: str, target_color: str, belief: BlockBelief) -> bool:
        if phase != "align_grasp":
            return False
        if self.controller.last_obs is None:
            self.controller.reset(seed=0)

        del target_color  # The pick-101 state policy only consumes cube pose.
        for _ in range(self.max_steps):
            obs = build_pick101_observation(
                self.controller,
                belief,
                cube_z=float(self.cube_z),
            )
            model_obs = normalize_pick101_observation(obs, self.vec_normalize)
            action, _ = self.model.predict(model_obs, deterministic=self.deterministic)
            delta_xyz, gripper = pick101_action_to_controller(action, action_scale=self.action_scale)
            _, _, terminated, truncated, _ = self.controller.step_delta(delta_xyz, gripper=gripper)
            if terminated or truncated:
                return False
        return True


def _load_vec_normalize(path: Path) -> Any:
    from gymnasium import Env, spaces
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    class _Pick101StateEnv(Env):
        metadata: dict[str, Any] = {}

        def __init__(self) -> None:
            self.observation_space = spaces.Box(
                low=-np.inf,
                high=np.inf,
                shape=(PICK101_OBS_DIM,),
                dtype=np.float32,
            )
            self.action_space = spaces.Box(
                low=-1.0,
                high=1.0,
                shape=(PICK101_ACTION_DIM,),
                dtype=np.float32,
            )

        def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
            super().reset(seed=seed)
            return np.zeros(PICK101_OBS_DIM, dtype=np.float32), {}

        def step(self, action):
            del action
            return np.zeros(PICK101_OBS_DIM, dtype=np.float32), 0.0, False, False, {}

    vec_env = DummyVecEnv([_Pick101StateEnv])
    vec_normalize = VecNormalize.load(str(path), vec_env)
    vec_normalize.training = False
    vec_normalize.norm_reward = False
    return vec_normalize


def _sim_from_controller(controller: RcsWaypointController) -> Any:
    try:
        return controller.env.get_wrapper_attr("sim")
    except AttributeError as exc:
        raise RuntimeError("RCS controller env does not expose a MuJoCo sim.") from exc


def _first_n(values: Any, n: int) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    if array.size >= n:
        return array[:n].copy()
    out = np.zeros(n, dtype=np.float64)
    out[: array.size] = array
    return out


def _gripper_pose(controller: RcsWaypointController, sim: Any) -> tuple[np.ndarray, np.ndarray]:
    site_id = _find_named_site(sim.model, "gripperframe")
    if site_id >= 0:
        pos = np.asarray(sim.data.site_xpos[site_id], dtype=np.float64).copy()
        mat = np.asarray(sim.data.site_xmat[site_id], dtype=np.float64).reshape(3, 3)
        return pos, _rotation_matrix_to_euler(mat)

    if controller.last_obs is None:
        return np.zeros(3, dtype=np.float64), np.zeros(3, dtype=np.float64)
    robot = controller.last_obs.get("robot") if isinstance(controller.last_obs, dict) else None
    if not isinstance(robot, dict):
        return np.zeros(3, dtype=np.float64), np.zeros(3, dtype=np.float64)
    if "xyzrpy" in robot:
        xyzrpy = _first_n(robot["xyzrpy"], 6)
        return xyzrpy[:3], xyzrpy[3:6]
    if "tquat" in robot:
        tquat = _first_n(robot["tquat"], 7)
        return tquat[:3], np.zeros(3, dtype=np.float64)
    return np.zeros(3, dtype=np.float64), np.zeros(3, dtype=np.float64)


def _find_named_site(model: Any, base_name: str) -> int:
    try:
        import mujoco

        site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, base_name)
        if site_id >= 0:
            return int(site_id)
        for idx in range(model.nsite):
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SITE, idx)
            if name and (name == base_name or name.endswith(base_name)):
                return int(idx)
    except Exception:
        return -1
    return -1


def _rotation_matrix_to_euler(matrix: np.ndarray) -> np.ndarray:
    """Same roll/pitch/yaw convention used by pick-101's lift env."""

    R = np.asarray(matrix, dtype=np.float64).reshape(3, 3)
    sy = np.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2)
    singular = sy < 1e-6
    if not singular:
        roll = np.arctan2(R[2, 1], R[2, 2])
        pitch = np.arctan2(-R[2, 0], sy)
        yaw = np.arctan2(R[1, 0], R[0, 0])
    else:
        roll = np.arctan2(-R[1, 2], R[1, 1])
        pitch = np.arctan2(-R[2, 0], sy)
        yaw = 0.0
    return np.array([roll, pitch, yaw], dtype=np.float64)
