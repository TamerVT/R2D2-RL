# -*- coding: utf-8 -*-
"""
Created on Thu May 21 23:12:04 2026

@author: Flash 3.5
"""
import numpy as np
import mujoco
from pathlib import Path
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

def compute_full_6dof_ik(
    model: mujoco.MjModel, 
    data: mujoco.MjData, 
    spatial_deltas: np.ndarray, 
    site_name: str = "robotgripper_site"
) -> np.ndarray:
    """Computes joint targets from a relative 6-DoF Cartesian delta vector.
    
    spatial_deltas: [dx, dy, dz, droll, dpitch, dyaw] relative to current state
    Returns: absolute joint targets for the 5 active position joints [q0, q1, q2, q3, q4]
    """
    # 1. Look up our operational tracking site pointer
    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site_name)
    if site_id == -1:
        raise ValueError(f"Site '{site_name}' not found in geometry tree.")

    # 2. Allocate C-memory buffer blocks for full spatial math
    jac_translate = np.zeros((3, model.nv))
    jac_rotate    = np.zeros((3, model.nv))
    
    # Extract live translational and rotational Jacobians from physics memory
    mujoco.mj_jacSite(model, data, jac_translate, jac_rotate, site_id)
    
    # Stack them vertically to form the full 6xNV spatial Jacobian
    jac_full = np.vstack((jac_translate, jac_rotate))
    
    # 3. Isolate columns for your 5 active positioning arm joints (exclude the claw gripper)
    J = jac_full[:, :5]

    # 4. Damped Least Squares (DLS) Pseudo-Inverse to handle singularities smoothly
    # Form: J_pinv = J.T * inv(J * J.T + lambda^2 * I)
    damping = 0.01
    J_pseudo_inverse = J.T @ np.linalg.inv(J @ J.T + damping * np.eye(6))

    # 5. Compute joint angle adjustments (dq = J_pinv * dx)
    joint_deltas = J_pseudo_inverse @ spatial_deltas

    # 6. Accumulate onto the current physical joint positions
    current_qpos = data.qpos[:5]
    target_qpos = current_qpos + joint_deltas

    return target_qpos