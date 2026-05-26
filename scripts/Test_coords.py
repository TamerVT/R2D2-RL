# -*- coding: utf-8 -*-
"""
Created on Sun May 24 19:56:30 2026

@author: felix
"""

#!/usr/bin/main/env python
# -*- coding: utf-8 -*-

import time
import mujoco
import numpy as np
from pathlib import Path
import sys
from scipy.spatial.transform import Rotation as R
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from env.Environment import Environment

def test_gripper_offsets():
    # 1. Initialize environment with scene rendering enabled
    print("[Test] Launching environment visualizer...")
    env = Environment(render_scene=True, render_roboteye=False)
    
    # 2. Extract operational IDs
    site_name = "robotgripper"
    site_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_SITE, site_name)
    
    # 3. Reset and stage the robot near a cube to get a valid baseline posture
    env.reset_scene(randomize=["lights", "cubes"])
    selected_color = "blue"
    env.find_xy(selected_color)
    cube_body_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, selected_color + "_cube_body")
    true_cube_pos = env.data.xpos[cube_body_id].copy()
    
    print("[Test] Teleporting gripper to initial staging position...")
    env.robot_set_close_to_cube(radius=0.08, gripper_action=1.0) # Jaws open

    # 4. Capture baseline configuration at staging point
    baseline_xyz = env.data.site_xpos[site_id].copy()
    baseline_xmat = env.data.site_xmat[site_id].reshape(3, 3).copy()
    
    # Convert baseline matrix to MuJoCo quaternion [w, x, y, z] for the IK solver
    baseline_quat_mj = np.zeros(4)
    mujoco.mju_mat2Quat(baseline_quat_mj, baseline_xmat.flatten())
    
    # Reorder MuJoCo [w, x, y, z] to SciPy [x, y, z, w] layout convention
    eef_quat_scipy = np.array([baseline_quat_mj[1], baseline_quat_mj[2], baseline_quat_mj[3], baseline_quat_mj[0]])

    print("\n=======================================================")
    print("RUNNING LINEAR APPROACH TRACE (3-SECOND PAUSES)")
    print("=======================================================\n")
    
    num_trajectory_steps = 10
    
    Radius = np.linalg.norm(true_cube_pos - baseline_xyz) + 0.002
    # Linearly step the physical end-effector directly toward the cube frame
    for k in range(num_trajectory_steps):
        alpha = k / (num_trajectory_steps - 1)
        
        # Compute smooth linear path coordinates for the end-effector site
        target_xyz = (1.0 - alpha) * baseline_xyz + alpha * true_cube_pos
        
        # =============================================================================
        # REPLICATING REWARD FUNCTION LOGIC EXACTLY
        # =============================================================================
        rotation_matrix = R.from_quat(eef_quat_scipy).as_matrix()
        
        tip_offset_distance = 0.01
        tip_offset_jaw = 0.0
        
        # Compute local reward axes using matrix-vector products
        y_axis = rotation_matrix @ np.array([0, 1, 0])   # points toward fingertip
        jaw_axis = rotation_matrix @ np.array([0, 0, 1]) # points inside the jaw
        
        # Track component vectors exactly like your reward function
        fingertip_pos = target_xyz + (y_axis * tip_offset_distance) - (jaw_axis * tip_offset_jaw)
        distance_to_cube = np.linalg.norm(true_cube_pos - fingertip_pos)
        shifted_gripper_pos = fingertip_pos  - (jaw_axis * np.sqrt(Radius**2-(Radius-distance_to_cube)**2))
        
        # =============================================================================
        # Combine target position and locked baseline quaternion into 7D pose array
        target_pose = np.concatenate([shifted_gripper_pos, baseline_quat_mj])
        
        try:
            # Solve Inverse Kinematics for the stable linear coordinate step
            target_joints, residual = env.ik_solver_6dof(target_pose, site_name=site_name)
            
            print(f"Step {k+1}/{num_trajectory_steps} | Alpha: {alpha:.2f}")
            print(f"  -> Physical EE Location:      {target_xyz}")
            print(f"  -> Computed Fingertip Pos:    {fingertip_pos}")
            print(f"  -> Shifted Tracking Point:    {shifted_gripper_pos}")
            print(f"  -> Distance to Cube:          {distance_to_cube:.4f} m\n")
            
            # Teleport the physical arm configuration instantly
            env.robot_set(target_joints, gripper_action=1.0)
            
            # Pure wait state for visual validation in your viewer layout
            time.sleep(3.0)
            
        except (np.linalg.LinAlgError, ValueError) as e:
            print(f"    [Failed] Kinematic solver error at step {k+1}: {e}")
    time.sleep(10)
    print("\n=======================================================")
    print("APPROACH TRACE COMPLETE")
    print("=======================================================")

if __name__ == "__main__":
    test_gripper_offsets()