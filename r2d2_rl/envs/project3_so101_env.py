"""Project 3 RCS-based SO101 sim environment.

Extends ``rcs.envs.configs.EmptyWorldSO101`` with:

- the patched SO101 wrist-body camera used by Flo's LeRobot-compatible env;
- one or more colored cubes placed on the floor in front of the arm;
- ``headless=True`` by default so the env can be created in WSL2 / CI without
  a display.

The default cube assets are the same 3 cm, high-friction cube geometry used by
pick-101's lift training env, so the hybrid sim matches the learned local policy
scale and contact assumptions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from rcs._core.sim import CameraType, SimCameraConfig
from rcs.envs.configs import EmptyWorldSO101
from rcs.envs.scenes import CameraAdderConfig, SimEnvCreatorConfig

import rcs

CUBE_ASSETS_DIR = Path(__file__).resolve().parent / "assets" / "cubes"

DEFAULT_CUBE_PATHS: dict[str, str] = {
    "blue": str(CUBE_ASSETS_DIR / "blue_cube_2cm.xml"),
    "green": str(CUBE_ASSETS_DIR / "green_cube_2cm.xml"),
    "purple": str(CUBE_ASSETS_DIR / "purple_cube_2cm.xml"),
    "orange": str(CUBE_ASSETS_DIR / "orange_cube_2cm.xml"),
    "yellow": str(CUBE_ASSETS_DIR / "yellow_cube_2cm.xml"),
    "red": str(CUBE_ASSETS_DIR / "red_cube_2cm.xml"),
}

# 3 cm cube assets matching pick-101's training cube geometry and contact
# settings (half-size 0.015, friction "0.5 0.05 0.001").
CUBE_PATHS_3CM: dict[str, str] = {
    "blue": str(CUBE_ASSETS_DIR / "blue_cube_3cm.xml"),
    "green": str(CUBE_ASSETS_DIR / "green_cube_3cm.xml"),
    "purple": str(CUBE_ASSETS_DIR / "purple_cube_3cm.xml"),
    "orange": str(CUBE_ASSETS_DIR / "orange_cube_3cm.xml"),
    "yellow": str(CUBE_ASSETS_DIR / "yellow_cube_3cm.xml"),
    "red": str(CUBE_ASSETS_DIR / "red_cube_3cm.xml"),
}


@dataclass(kw_only=True)
class CubeSpec:
    """One cube to drop into the scene at a fixed table-plane position."""

    color: str
    xy: tuple[float, float]
    z: float = 0.015
    yaw: float = 0.0
    size_cm: int = 3  # cube edge length in cm; 3 cm matches pick-101's training


@dataclass(kw_only=True)
class Project3SO101Config:
    """Project 3 specific overrides on top of :class:`EmptyWorldSO101`.

    Defaults reproduce a simple Eval-1 scene: a single green cube placed in
    front of the SO101 with a wrist camera enabled.
    """

    cubes: list[CubeSpec] = field(
        default_factory=lambda: [CubeSpec(color="green", xy=(0.25, 0.0), z=0.015)]
    )
    wrist_camera_resolution: tuple[int, int] = (640, 480)
    wrist_camera_fovy: float = 55.0
    wrist_camera_name: str = "robotwrist"
    use_embedded_wrist_camera: bool = True
    # Set False to skip wrist-camera rendering entirely (e.g. state-based RL
    # training, which never reads frames). Physics is identical either way.
    enable_wrist_camera: bool = True
    wrist_camera_offset: rcs.common.Pose | None = None
    # Match LeRobotAlignGraspEnv: lower the SO-101 base 3 cm so its mounting
    # plate rests on the floor plane.  This is what Flo's training data assumes,
    # so the regressor and the visual SAC policy generalize to the hybrid env
    # only when this offset is applied.
    robot_z_offset: float = -0.03
    headless: bool = True


class Project3SO101Env(EmptyWorldSO101):
    """SO101 scene with wrist camera + colored cubes for Project 3."""

    def __init__(self, p3_cfg: Project3SO101Config | None = None) -> None:
        super().__init__()
        self.p3_cfg = p3_cfg or Project3SO101Config()

    def config(self) -> SimEnvCreatorConfig:  # type: ignore[override]
        cfg = super().config()

        # Mirror the LeRobotAlignGraspEnv mounting so the SB3 policy / pregrasp
        # regressor live in the same world geometry they were trained against.
        cfg.robot_to_shared_base_frame = {
            "robot": rcs.common.Pose(
                translation=np.array([0.0, 0.0, self.p3_cfg.robot_z_offset], dtype=np.float64),
            )
        }

        if not self.p3_cfg.enable_wrist_camera:
            cfg.camera_cfgs = None
            cfg.camera_adds = None
        else:
            width, height = self.p3_cfg.wrist_camera_resolution
            wrist_camera_name = self.p3_cfg.wrist_camera_name
            cfg.camera_cfgs = {
                wrist_camera_name: SimCameraConfig(
                    identifier=wrist_camera_name,
                    type=CameraType.fixed,
                    resolution_width=width,
                    resolution_height=height,
                    frame_rate=30,
                ),
            }
            if self.p3_cfg.use_embedded_wrist_camera:
                # Flo's sim-to-real training path uses the camera embedded in
                # the patched SO101 XML. RCS prefixes ``<camera name="wrist">``
                # with the robot prefix, so it appears as ``robotwrist``.
                cfg.camera_adds = None
            else:
                wrist_offset = self.p3_cfg.wrist_camera_offset
                if wrist_offset is None:
                    wrist_offset = rcs.common.Pose(
                        translation=np.array([0.04, 0.0, 0.06]),
                        rpy_vector=np.array([np.pi / 2, 0.0, -0.8]),
                    )
                cfg.camera_adds = {
                    wrist_camera_name: CameraAdderConfig(
                        fovy=self.p3_cfg.wrist_camera_fovy,
                        offset=wrist_offset,
                        robot_name="robot",
                    ),
                }

        cube_objects: dict[str, tuple[str, rcs.common.Pose]] = {}
        for idx, cube in enumerate(self.p3_cfg.cubes):
            if cube.size_cm == 3:
                xml_path = CUBE_PATHS_3CM.get(cube.color)
            else:
                xml_path = DEFAULT_CUBE_PATHS.get(cube.color)
            if xml_path is None:
                raise ValueError(
                    f"No MJCF registered for cube color '{cube.color}' at size {cube.size_cm} cm."
                )
            half_yaw = cube.yaw / 2.0
            cube_objects[f"cube_{cube.color}_{idx}"] = (
                xml_path,
                rcs.common.Pose(
                    translation=np.array([cube.xy[0], cube.xy[1], cube.z]),
                    quaternion=np.array([0.0, 0.0, np.sin(half_yaw), np.cos(half_yaw)]),
                ),
            )
        cfg.world_frame_objects = cube_objects

        cfg.headless = self.p3_cfg.headless
        return cfg


def make_env(p3_cfg: Project3SO101Config | None = None) -> Any:
    """Convenience: build and return a ready-to-step Gym env."""
    scene = Project3SO101Env(p3_cfg)
    return scene.create_env(scene.config())
