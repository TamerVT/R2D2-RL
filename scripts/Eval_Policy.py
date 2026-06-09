# -*- coding: utf-8 -*-
"""
Created on Sun May 24 09:22:54 2026

@author: felix
"""

import os
import torch
import torch.nn as nn
import numpy as np
from scipy.spatial.transform import Rotation as R
import mujoco
from pathlib import Path
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from env.Environment import Environment
# FIX: Import the SymmetricCubeAligner to handle the 7D relative orientation space
from Models.SAC_Gripper_control import SymmetricCubeAligner, SACAgent 
# Force system device matching to match training hardware
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =============================================================================
# 1. ACTOR ARCHITECTURE MATCHING DESIGN
# =============================================================================
class GaussianActor(nn.Module):
    def __init__(self, state_dim=7, action_dim=7, hidden_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU()
        )
        self.mu = nn.Linear(hidden_dim, action_dim)
        self.log_std = nn.Linear(hidden_dim, action_dim)

    def forward(self, state):
        x = self.net(state)
        mu = self.mu(x)
        log_std = torch.clamp(self.log_std(x), min=-20, max=2)
        return mu, log_std.exp()

    def select_deterministic_action(self, state):
        """Extracts the pure mean action vector without stochastic exploration noise."""
        state = torch.FloatTensor(state).unsqueeze(0).to(device)
        with torch.no_grad():
            mu, _ = self.forward(state)
            return torch.tanh(mu).cpu().numpy()[0]


# =============================================================================
# 2. STATE EXTRACTION LAYER (UPDATED TO MATCH YOUR 7D TRAINING ALIGNMENT)
# =============================================================================
def get_geometric_state(env: Environment, site_id, cube_body_id, jaw_qpos_adr, color_name, aligner):
    """Compiles the 7D relative state representation tracking relative positions 
    and relative Euler angle deviations using the SymmetricCubeAligner.
    """
    mujoco.mj_forward(env.model, env.data)
    env.find_xy(color_name)
    cube_xyz = env.data.xpos[cube_body_id].copy()
    cube_xmat = env.data.xmat[cube_body_id].reshape(3, 3)
    cube_quat_scipy = R.from_matrix(cube_xmat).as_quat()
    
    eef_xyz = env.data.site_xpos[site_id].copy()
    eef_xmat = env.data.site_xmat[site_id].reshape(3, 3)
    
    # Translate MuJoCo's native [w, x, y, z] quat to SciPy's [x, y, z, w] layout
    mj_quat = np.zeros(4)
    mujoco.mju_mat2Quat(mj_quat, eef_xmat.flatten())
    eef_quat_scipy = np.array([mj_quat[1], mj_quat[2], mj_quat[3], mj_quat[0]])
    
    # 1. Compute relative translation vector (rotated into local eef frame)
    rel_xyz_world = cube_xyz - eef_xyz
    rel_xyz = R.from_quat(eef_quat_scipy).inv().apply(rel_xyz_world)
    
    # 2. Extract closest symmetry and map relative Euler angles without affecting coordinates
    aligned_cube_quat = aligner.get_closest_symmetry(cube_quat_scipy, eef_quat_scipy)
    rel_rotation = R.from_quat(eef_quat_scipy).inv() * R.from_quat(aligned_cube_quat)
    rel_euler = rel_rotation.as_euler('xyz') 
    
    current_jaw_pos = env.data.qpos[jaw_qpos_adr]
    
    # Clean 7D State vector configuration: 3 (rel_xyz) + 3 (rel_euler) + 1 (jaw) = 7
    state = np.concatenate([rel_xyz, rel_euler, [current_jaw_pos]])
    return state, cube_xyz, cube_quat_scipy, eef_xyz, eef_quat_scipy, aligned_cube_quat


# =============================================================================
# 3. RANDOMIZED EVALUATION EXECUTION LOOP
# =============================================================================
def run_policy_evaluation(checkpoint_path, num_tests=20, max_steps=120):
    # Initialize the scene rendering viewport layers
    env = Environment(render_scene=True, render_roboteye=False)
    
    site_name = "robotgripper"
    site_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_SITE, site_name)
    jaw_qpos_adr = env.model.joint("robot6").qposadr[0]
    
    # Instantiate actor, aligner, and load saved parameter checkpoints
    actor = GaussianActor(state_dim=7, action_dim=7, hidden_dim=256).to(device)
    aligner = SymmetricCubeAligner()
    
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Specified checkpoint not found: {checkpoint_path}")
        
    actor.load_state_dict(torch.load(checkpoint_path, map_location=device))
    actor.eval()
    print(f"[Loader] Policy weights successfully loaded from: {checkpoint_path}")
    
    # Action increment scale ceilings
    max_translation_delta = 0.015  
    max_rotation_delta = 0.05      
    
    success_count = 0

    print(f"[Evaluation] Beginning {num_tests} randomized verification runs...")

    for test_idx in range(num_tests):
        # --- YOUR MANDATED STRUCTURE ---
        # 1. Randomize light angles and workspace coordinate placements
        env.reset_scene(randomize=["lights", "cubes"])
        
        # 2. Return arm to your designated scan posture with jaws open
        env.robot_set(env.after_scan, 1.0)
        
        # 3. Sample a color option from your compiled workspace array
        selected_color = np.random.choice(env.colors)
        
        # 4. Resolve the targeted color's spatial ground truth vector
        env.find_xy(selected_color)
        cube_body_name = f"{selected_color}_cube_body"
        cube_body_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, cube_body_name)
        
        # 5. Snap your 4-DoF tracking framework to the 15cm staging envelope
        print(f"\n--- Test Setup {test_idx+1}/{num_tests} | Target Color: {selected_color.upper()} ---")
        try:
            env.setclose_to_cube(radius=0.03)
        except RuntimeError as e:
            print(f"[IK Warning] Staging setup failed to find valid path: {e}. Skipping run.")
            continue
            
        # --- THE ACTOR TAKES OVER ---
        # FIX: Updated to accept and unpack with the aligner structure
        state, cube_init_pos, _, eef_xyz, eef_quat, _ = get_geometric_state(
            env, site_id, cube_body_id, jaw_qpos_adr, selected_color, aligner
        )
        current_euler = R.from_quat(eef_quat).as_euler('xyz')
        
        test_success = False
        
        for step in range(max_steps):
            # Compute actions deterministically using the network mean outputs
            action = actor.select_deterministic_action(state)
            
            # De-normalize actions into metric updates
            delta_xyz = action[:3] * max_translation_delta
            delta_euler = action[3:6] * max_rotation_delta
            gripper_action = action[6]
            
            target_xyz = eef_xyz + delta_xyz
            target_euler = current_euler + delta_euler
            target_quat = R.from_euler('xyz', target_euler).as_quat()
            
            target_pose = np.concatenate([target_xyz, target_quat])
            
            try:
                target_joints, residual = env.ik_solver_6dof(target_pose, site_name=site_name)
                env.simulate_scene(target_joints, gripper_action, num_cycles = 5)
            except (np.linalg.LinAlgError, ValueError):
                continue
            
            # FIX: Fetch fresh 7D relative states safely inside tracking steps
            state, live_cube_pos, _, next_eef_xyz, next_eef_quat, _ = get_geometric_state(
                env, site_id, cube_body_id, jaw_qpos_adr, selected_color, aligner
            )
            
            # Update transformation tracking hooks (maintaining your coordinate flow)
            eef_xyz = next_eef_xyz
            current_euler = target_euler
            
            # Evaluate success: Has the cube been lifted 4 cm off its baseline?
            z_lift_delta = live_cube_pos[2] - cube_init_pos[2]
            if z_lift_delta > 0.04:
                test_success = True
                success_count += 1
                print(f"[Result] Test {test_idx+1}: SUCCESS! Object lifted securely in {step} steps.")
                break
                
        if not test_success:
            final_dist = np.linalg.norm(state[:3])
            print(f"[Result] Test {test_idx+1}: FAILED. Final clearance gap: {final_dist*100:.2f} cm")

    # Display aggregate results
    success_rate = (success_count / num_tests) * 100
    print("\n" + "="*50)
    print(f"EVALUATION COMPLETE | Success Rate: {success_rate:.1f}% ({success_count}/{num_tests})")
    print("="*50)


if __name__ == "__main__":
    # Point this to the actor checkpoint file you wish to stress-test
    CHECKPOINT = "./checkpoints/smallerbatch_sac_actor_300.pth"
    run_policy_evaluation(checkpoint_path=CHECKPOINT, num_tests=10)