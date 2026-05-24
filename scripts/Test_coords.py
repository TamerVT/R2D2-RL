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
    env.find_xy("blue")
    
    print("[Test] Moving gripper to initial staging hemisphere...")
    env.getclose_to_cube(radius=0.06, gripper_action=1.0) # Jaws open
    
    # Let physics settle for a moment
    for _ in range(30):
        env.simulate_scene(env.data.qpos[42:47], 1.0)

    # 4. Capture baseline configuration at staging point
    baseline_xyz = env.data.site_xpos[site_id].copy()
    baseline_xmat = env.data.site_xmat[site_id].reshape(3, 3).copy()
    
    # Convert baseline matrix to MuJoCo quaternion [w, x, y, z] for the IK solver
    baseline_quat_mj = np.zeros(4)
    mujoco.mju_mat2Quat(baseline_quat_mj, baseline_xmat.flatten())
    # Reorder to [x, y, z, w] for standard SciPy tracking references if needed
    
    # 5. Define local direction vectors from the rotation matrix columns
    local_axes = {
        "+X (Jaw Line Right)":  baseline_xmat[:, 0],
        "-X (Jaw Line Left) ": -baseline_xmat[:, 0],
        "+Y (Planar Axis Forward)":  baseline_xmat[:, 1],
        "-Y (Planar Axis Backward)": -baseline_xmat[:, 1],
        "+Z (Up Shaft/Towards Joint)":  baseline_xmat[:, 2],
        "-Z (Down Shaft/Towards Tip)": -baseline_xmat[:, 2]
    }
    
    offset_magnitude = 0.03 # Test with a clear 3 cm step
    hold_steps = 40         # Number of simulation steps to hold the position visually

    print("\n=======================================================")
    print("STARTING 6-AXIS DIRECTIONAL TEST")
    print("Watch the passive viewer to confirm movements!")
    print("=======================================================\n")

    for axis_name, direction_vector in local_axes.items():
        print(f"--> Testing direction: {axis_name}")
        
        # Calculate target position in world coordinates by applying local offset
        target_xyz = baseline_xyz + (direction_vector * offset_magnitude)
        
        # Combine target position and locked baseline quaternion into 7D pose array
        target_pose = np.concatenate([target_xyz, baseline_quat_mj])
        
        try:
            # Solve Inverse Kinematics for offset target
            target_joints, residual = env.ik_solver_6dof(target_pose, site_name=site_name)
            
            if residual["position_error_m"] > 0.01:
                print(f"    [Warning] Target along {axis_name} is near kinematic limits.")
            
            # Command the arm to the offset position
            env.robot_get(target_joints, gripper_action=1.0)
            
            # Hold the position on screen so you can inspect it
            for _ in range(hold_steps):
                env.simulate_scene(target_joints, gripper_action=1.0)
                
            time.sleep(0.5) # Structural pause between directions
            
        except (np.linalg.LinAlgError, ValueError) as e:
            print(f"    [Failed] Kinematic solver error on axis {axis_name}: {e}")
            
        # Snap back to baseline staging coordinates before evaluating next direction
        print(f"    Returning to baseline tracking posture...")
        baseline_pose = np.concatenate([baseline_xyz, baseline_quat_mj])
        baseline_joints, _ = env.ik_solver_6dof(baseline_pose, site_name=site_name)
        env.robot_get(baseline_joints, gripper_action=1.0)
        for _ in range(20):
            env.simulate_scene(baseline_joints, gripper_action=1.0)

    print("\n=======================================================")
    print("TEST SUITE COMPLETE")
    print("=======================================================")

if __name__ == "__main__":
    test_gripper_offsets()