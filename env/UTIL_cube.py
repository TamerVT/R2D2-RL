# env/cube_utils.py
import numpy as np
import mujoco
from dataclasses import dataclass
from typing import Sequence, Optional
from pathlib import Path
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

@dataclass
class Workspace2D:
    x_range: tuple[float, float]
    y_range: tuple[float, float]
    yaw_range: tuple[float, float] = (-np.pi, np.pi)

def _wxyz_from_yaw(yaw: float) -> np.ndarray:
    return np.array([np.cos(yaw/2.0), 0.0, 0.0, np.sin(yaw/2.0)], dtype=float)

def _get_freejoint_qadr(m: mujoco.MjModel, body_id: int) -> int:
    jadr = int(m.body_jntadr[body_id])
    if jadr < 0 or int(m.jnt_type[jadr]) != mujoco.mjtJoint.mjJNT_FREE:
        raise ValueError("Body must have a FREE joint as its first joint to be randomized.")
    return int(m.jnt_qposadr[jadr])

def _body_name(m: mujoco.MjModel, bid: int) -> str:
    return m.body(bid).name

def _geom_body_name(m: mujoco.MjModel, gid: int) -> str:
    return _body_name(m, int(m.geom_bodyid[gid]))

def _cube_halfheight_from_model(m: mujoco.MjModel, body_id: int) -> float:
    for gid in range(m.ngeom):
        if int(m.geom_bodyid[gid]) == body_id and int(m.geom_type[gid]) == mujoco.mjtGeom.mjGEOM_BOX:
            return float(m.geom_size[gid][2])
    raise ValueError("Expected a box geom on cube body to infer half-height.")

def _cube_radius_xy(m: mujoco.MjModel, body_id: int, margin: float) -> float:
    for gid in range(m.ngeom):
        if int(m.geom_bodyid[gid]) == body_id and int(m.geom_type[gid]) == mujoco.mjtGeom.mjGEOM_BOX:
            hx, hy = float(m.geom_size[gid][0]), float(m.geom_size[gid][1])
            return float(np.sqrt(hx*hx + hy*hy) + margin)
    return 0.03 + margin

def randomize_cube_positions_method(
    self,
    seed: Optional[int] = None,
    debug: bool = False,
) -> None:
    """Randomizes cube positions safely within hardcoded reach limits."""
    m = self.model
    d = self.data
    rng = np.random.default_rng(seed)

    # 1. Hardcoded reach and operational environment constants
    reach = 0.45
    surface_z = 0.0
    base_body_name = "robotbase"
    robot_body_prefix = "robot"
    min_sep_margin = 0.005
    max_tries_per_cube = 200
    forbid_env_contacts = False
    
    cube_body_names = [
        "blue_cube_body", "green_cube_body", "orange_cube_body",
        "purple_cube_body", "red_cube_body", "yellow_cube_body",
    ]

    # 2. Build the explicit tracking boundaries directly onto the class instance
    self.cube_workspace = Workspace2D(
        x_range=(0.12, reach),
        y_range=(-reach * 0.7, reach * 0.7),
        yaw_range=(-np.pi, np.pi)
    )

    # Resolve base orientation matrices
    base_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, base_body_name)
    if base_id < 0:
        raise ValueError(f"Base body '{base_body_name}' not found.")
        
    mujoco.mj_forward(m, d)
    p_base = d.xpos[base_id].copy()
    R_base = d.xmat[base_id].reshape(3, 3).copy()

    placed_xy_world: list[np.ndarray] = []
    placed_r: list[float] = []
    cube_ids: list[int] = []

    for nm in cube_body_names:
        bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, nm)
        if bid < 0:
            raise ValueError(f"Cube body not found: {nm}")
        cube_ids.append(bid)

    cube_radii = [_cube_radius_xy(m, bid, min_sep_margin) for bid in cube_ids]

    def contacts_ok(current_cube_name: str) -> bool:
        mujoco.mj_forward(m, d)
        mujoco.mj_collision(m, d)

        for ci in range(d.ncon):
            con = d.contact[ci]
            b1 = _geom_body_name(m, int(con.geom1))
            b2 = _geom_body_name(m, int(con.geom2))
            involved = {b1, b2}

            if current_cube_name not in involved:
                continue
            if any(name.startswith(robot_body_prefix) for name in involved if name != current_cube_name):
                return False
            if forbid_env_contacts:
                for name in involved:
                    if name in [current_cube_name, robot_body_prefix] or name in cube_body_names:
                        continue
                    return False
            if any((name in cube_body_names) for name in involved if name != current_cube_name):
                return False
        return True

    # --- Place each cube with rejection sampling ---
    for bid, r, name in zip(cube_ids, cube_radii, cube_body_names):
        qadr = _get_freejoint_qadr(m, bid)
        half_h = _cube_halfheight_from_model(m, bid)
        z_world = surface_z + half_h
        success = False
        
        # Save baseline coordinate state before mutation attempts
        old_qpos = d.qpos[qadr:qadr+7].copy()

        for attempt in range(max_tries_per_cube):
            # Samples are pulled cleanly from our locked instance properties
            x_b = rng.uniform(*self.cube_workspace.x_range)
            y_b = rng.uniform(*self.cube_workspace.y_range)
            yaw = rng.uniform(*self.cube_workspace.yaw_range)

            p_b = np.array([x_b, y_b, z_world], dtype=float)
            p_w = p_base + R_base @ p_b
            quat_wxyz = _wxyz_from_yaw(yaw)

            xy = p_w[:2]
            ok_sep = True
            for (xy2, r2) in zip(placed_xy_world, placed_r):
                if np.linalg.norm(xy - xy2) < (r + r2):
                    ok_sep = False
                    break
            if not ok_sep:
                continue

            # Directly update C memory blocks for the collision evaluation step
            d.qpos[qadr:qadr+3] = p_w
            d.qpos[qadr+3:qadr+7] = quat_wxyz

            if not contacts_ok(name):
                continue

            placed_xy_world.append(xy.copy())
            placed_r.append(r)
            success = True
            if debug:
                print(f"[randomize_cubes] placed {name} in {attempt+1} tries at {p_w}")
            break

        if not success:
            # Revert step modifications on absolute failure
            d.qpos[qadr:qadr+7] = old_qpos
            raise RuntimeError(f"Failed to place cube '{name}' safely after {max_tries_per_cube} tries.")

    mujoco.mj_forward(m, d)
    
