# -*- coding: utf-8 -*-
"""
Evaluation Script for PPO Trajectory Network (5-node Overlapping Action Chunking).
"""

import os
import sys
import time
import numpy as np
import torch
from scipy.spatial.transform import Rotation as R
import mujoco
from pathlib import Path

# Add project root to sys.path
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from env.Environment import Environment, NodeAlignedTrajectory
from Models.PPO_networks import PPOTrajActor
from Models.PPO_traj_train import (
    get_geometric_state,
    scale_trajectory_action,
    get_network_state,
    relative_to_global_waypoints
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def evaluate_ppo_traj(checkpoint_path, num_tests=10, max_episode_time=32.0):
    print("="*65)
    print(f"      PPO TRAJECTORY POLICY EVALUATION (28D Actions)")
    print("="*65)
    
    # 1. Initialize environment with GUI rendering enabled!
    env = Environment(render_scene=True, render_roboteye=False)
    site_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_SITE, "robotgripper")
    jaw_qpos_adr = env.model.joint("robot6").qposadr[0]
    
    # 2. Load the PPO Trajectory Actor network
    actor = PPOTrajActor(state_dim=35, action_dim=28).to(device)
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        
    actor.load_state_dict(torch.load(checkpoint_path, map_location=device))
    actor.eval()
    print(f"[Loader] Policy weights successfully loaded from: {checkpoint_path}")
    
    success_count = 0
    dt = 0.04
    
    for test_idx in range(num_tests):
        # 3. Reset the scene and find a random cube
        env.reset_scene(randomize=["lights", "cubes"])
        selected_color = np.random.choice(env.colors)
        cube_body_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, selected_color + "_cube_body")
        env.find_xy(selected_color)
        
        # Open gripper and set to staging posture
        env.robot_set(env.after_scan, -1)
        env.simulate_scene(env.after_scan, -1, num_cycles=1)
        env.setclose_to_cube(radius=0.03, gripper_action=1.74533)
        
        # 4. Get initial state
        cube_state_7d, cube_init_pos, cube_init_quat, eef_xyz, eef_quat, _ = get_geometric_state(
            env, site_id, cube_body_id, jaw_qpos_adr
        )
        
        print(f"\n--- Test Setup {test_idx+1}/{num_tests} | Target Color: {selected_color.upper()} ---")
        
        # Initialize trajectory manager
        traj_manager = NodeAlignedTrajectory(state_dim=7)
        eef_rotvec = R.from_quat(eef_quat).as_rotvec()
        init_traj_state = np.concatenate([eef_xyz, eef_rotvec, [cube_state_7d[6]]])
        traj_manager.reset(init_traj_state)
        
        sim_time = 0.0
        test_success = False
        step_idx = 0
        
        while sim_time < max_episode_time:
            # 5. Extract PPO state obs (35D)
            global_waypoints = traj_manager.get_snapshot()
            state_obs = get_network_state(cube_state_7d, global_waypoints, eef_xyz, eef_quat, cube_state_7d[6])
            
            # 6. Select deterministic action from actor
            state_tensor = torch.FloatTensor(state_obs).unsqueeze(0).to(device)
            with torch.no_grad():
                # sample_action(..., evaluate=True) returns deterministic action
                action, _, _ = actor.sample_action(state_tensor, evaluate=True)
                action = action.cpu().numpy()[0]
                
            # 7. Convert relative actions to global waypoints
            old_node_2 = global_waypoints[2].copy()
            scaled_rel_waypoints = scale_trajectory_action(action)
            new_global_waypoints = relative_to_global_waypoints(
                scaled_rel_waypoints, eef_xyz, eef_quat, cube_state_7d[6]
            )
            
            # C0 blending to guarantee continuity
            new_global_waypoints[0] = old_node_2
            traj_manager.update_trajectory(new_global_waypoints)
            
            ik_failed = False
            # Simulate 2 nodes of the new trajectory (1.6 seconds)
            steps_to_sim = int((2 * traj_manager.node_duration) / dt)
            
            for _ in range(steps_to_sim):
                target_state_7d = traj_manager.step(dt)
                target_xyz = target_state_7d[:3]
                target_rot = R.from_rotvec(target_state_7d[3:6])
                target_quat = target_rot.as_quat()
                gripper_target = target_state_7d[6]
                
                target_pose = np.concatenate([target_xyz, target_quat])
                
                try:
                    target_joints, residual = env.ik_solver_6dof(target_pose, site_name="robotgripper", tol=0.0001)
                except (np.linalg.LinAlgError, ValueError):
                    ik_failed = True
                    break
                    
                env.simulate_scene(target_joints, gripper_target, num_cycles=1)
                sim_time += dt
                
                # Check for success (cube lifted 5cm)
                cube_state_7d, cube_pos, _, eef_xyz, eef_quat, _ = get_geometric_state(
                    env, site_id, cube_body_id, jaw_qpos_adr
                )
                
                z_lift_delta = cube_pos[2] - cube_init_pos[2]
                if z_lift_delta > 0.05:
                    test_success = True
                    break
                    
                # Pause slightly to keep rendering smooth and visualizable
                time.sleep(0.01)
                
            if test_success or ik_failed:
                break
                
        if test_success:
            success_count += 1
            print(f"[Result] Test {test_idx+1}: SUCCESS! Object lifted securely in {sim_time:.2f}s.")
        else:
            reason = "IK solver failed" if ik_failed else "Timeout"
            final_dist = np.linalg.norm(cube_state_7d[:3])
            print(f"[Result] Test {test_idx+1}: FAILED ({reason}). Final clearance gap: {final_dist*100:.2f} cm")
            
        time.sleep(1.0) # Pause between runs
        
    success_rate = (success_count / num_tests) * 100
    print("\n" + "="*65)
    print(f"EVALUATION COMPLETE | Success Rate: {success_rate:.1f}% ({success_count}/{num_tests})")
    print("="*65)

if __name__ == "__main__":
    # Locate the checkpoints directory
    CHECKPOINT_DIR = os.path.join(PROJECT_ROOT, "checkpoints_traj")
    
    # Try to find the latest checkpoint
    existing_actors = [f for f in os.listdir(CHECKPOINT_DIR) if f.startswith("ppo_actor_")]
    if existing_actors:
        latest_actor = max(existing_actors, key=lambda f: int(f.replace("ppo_actor_", "").replace(".pth", "")))
        checkpoint_path = os.path.join(CHECKPOINT_DIR, latest_actor)
    else:
        checkpoint_path = ""
        print("[Error] No PPO actor checkpoints found in checkpoints_traj/!")
        
    if checkpoint_path:
        evaluate_ppo_traj(checkpoint_path=checkpoint_path, num_tests=10)
