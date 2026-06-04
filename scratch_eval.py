# -*- coding: utf-8 -*-
"""
Headless evaluation script for PPO checkpoints.
Matches the training pipeline execution logic exactly.
"""
import os
import sys
import glob
import numpy as np
import torch
import mujoco
from pathlib import Path
from scipy.spatial.transform import Rotation as R

# Add project root and Models to path
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.append(str(SCRIPT_DIR))
MODELS_DIR = SCRIPT_DIR / "Models"
if str(MODELS_DIR) not in sys.path:
    sys.path.append(str(MODELS_DIR))

from env.Environment import Environment, NodeAlignedTrajectory
from Models.PPO_networks import SymmetricCubeAligner, PPOActor
from Models.PPO_train import (
    get_geometric_state,
    scale_trajectory_action,
    decode_trajectory_waypoints,
    simulate_trajectory_segment
)

def evaluate_checkpoint(checkpoint_path, num_episodes=5):
    device = torch.device("cpu")
    print(f"\nEvaluating checkpoint: {checkpoint_path} on {device}", flush=True)
    
    actor = PPOActor(state_dim=7, action_dim=21).to(device)
    actor.load_state_dict(torch.load(checkpoint_path, map_location=device))
    actor.eval()
    
    env = Environment(render_scene=False, render_roboteye=False)
    aligner = SymmetricCubeAligner()
    
    site_name = "robotgripper"
    site_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_SITE, site_name)
    jaw_qpos_adr = env.model.joint("robot6").qposadr[0]
    
    trajectory_steps = 3
    segment_duration = 0.5
    dt = 0.04
    steps_per_segment = int(round(segment_duration / dt))   # 12 steps
    time_limit = 32.0
    
    successes = 0
    
    for episode in range(num_episodes):
        env.reset_scene(randomize=["lights", "cubes"])
        color = np.random.choice(env.colors)
        cube_body_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, color + "_cube_body")
        env.find_xy(color)
        
        try:
            env.robot_set(env.after_scan, -1)
            env.simulate_scene(env.after_scan, -1, num_cycles=1)
            env.setclose_to_cube(radius=0.03, gripper_action=1.74533)
        except Exception:
            continue
            
        current_state, cube_init_pos, cube_init_quat, _, _, _ = get_geometric_state(
            env, site_id, cube_body_id, jaw_qpos_adr, aligner
        )
        init_z = cube_init_pos[2]
        print(f"  [Start State] {current_state}", flush=True)
        
        sim_time = 0.0
        episode_done = False
        episode_success = False
        first_step = True
        
        while sim_time < time_limit and not episode_done:
            # Query actor to get trajectory waypoints starting from current_state
            state_tensor = torch.FloatTensor(current_state).unsqueeze(0).to(device)
            with torch.no_grad():
                action_tensor, _, _ = actor.sample_action(state_tensor, evaluate=True)
                raw_action = action_tensor.cpu().numpy()[0]
            if first_step:
                print(f"  [First Action] Mean: {raw_action.mean():.4f} | Range: [{raw_action.min():.4f}, {raw_action.max():.4f}]", flush=True)
                first_step = False
            scaled_deltas = scale_trajectory_action(raw_action)
            current_waypoints = decode_trajectory_waypoints(current_state, scaled_deltas)
            
            # Setup trajectory manager for the 1.5-second execution window (3 nodes)
            traj_manager = NodeAlignedTrajectory(trajectory_steps=trajectory_steps, segment_duration=segment_duration)
            traj_manager.reset(current_state)
            traj_manager.current_waypoints = current_waypoints.copy()
            traj_manager._fit_next_regular_segment()
            
            # Run the segment simulation
            for node_idx in range(trajectory_steps):
                ik_failed = simulate_trajectory_segment(
                    env, traj_manager, site_id, site_name, dt, steps_per_segment, cube_body_id,
                )
                if ik_failed:
                    episode_done = True
                    break
                
                # Check success at the end of each simulation step
                _, new_cube_pos, _, _, _, _ = get_geometric_state(
                    env, site_id, cube_body_id, jaw_qpos_adr, aligner
                )
                if new_cube_pos[2] - init_z > 0.05:
                    episode_success = True
                    episode_done = True
                    break
            
            if episode_done:
                break
                
            sim_time += trajectory_steps * segment_duration
            
            # Update state for the next decision cycle
            current_state, _, _, _, _, _ = get_geometric_state(
                env, site_id, cube_body_id, jaw_qpos_adr, aligner
            )
            
        if episode_success:
            successes += 1
            
        _, final_cube_pos, _, _, _, _ = get_geometric_state(
            env, site_id, cube_body_id, jaw_qpos_adr, aligner
        )
        dist = np.linalg.norm(final_cube_pos - cube_init_pos)
        print(f"  Episode {episode+1}/{num_episodes} - Success: {episode_success} | Lift Height: {final_cube_pos[2] - init_z:.4f}m | Cube Disp: {dist:.4f}m | Successes: {successes}", flush=True)
                
    success_rate = successes / num_episodes
    print(f"Evaluation Complete! Success Rate: {success_rate * 100:.1f}% ({successes}/{num_episodes})", flush=True)
    return success_rate

if __name__ == "__main__":
    checkpoint_dir = "./checkpoints"
    actor_files = glob.glob(os.path.join(checkpoint_dir, "ppo_actor_*.pth"))
    if actor_files:
        def get_episode_num(filepath):
            try:
                filename = os.path.basename(filepath)
                return int(filename.split("_")[-1].split(".")[0])
            except Exception:
                return -1
        actor_files.sort(key=get_episode_num, reverse=True)
        
        # Evaluate the latest checkpoint
        latest_checkpoint = actor_files[0]
        evaluate_checkpoint(latest_checkpoint, num_episodes=5)
        
        # Evaluate checkpoint 20 if available
        checkpoint_20 = os.path.join(checkpoint_dir, "ppo_actor_020.pth")
        if os.path.exists(checkpoint_20):
            evaluate_checkpoint(checkpoint_20, num_episodes=5)
    else:
        print("No checkpoints found.", flush=True)
