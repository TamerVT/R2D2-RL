# -*- coding: utf-8 -*-
"""
PPO Direct Action Showcase Evaluator.
"""

from pathlib import Path
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

import os
import glob
import time
import numpy as np
import torch
import mujoco

from env.Environment import Environment
from Models.PPO_networks import SymmetricCubeAligner, PPOActor
from Models.PPO_direct_train import get_geometric_state, execute_action
from Models.reward_direct import check_cube_contacts

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def main():
    print("Initializing PPO Direct Action Showcase Evaluator...")
    
    # 1. Locate the latest/best checkpoint
    checkpoint_dir = os.path.join(PROJECT_ROOT, "checkpoints_direct")
    if not os.path.exists(checkpoint_dir):
        print(f"No checkpoints directory found at {checkpoint_dir}")
        return
        
    actor_files = glob.glob(os.path.join(checkpoint_dir, "ppo_actor_*.pth"))
    if not actor_files:
        print("No trained PPO actor checkpoints found! Please run the PPO training pipeline first.")
        return
        
    # Prefer best, else latest
    best_actor = os.path.join(checkpoint_dir, "ppo_actor_best.pth")
    if os.path.exists(best_actor):
        actor_path = best_actor
    else:
        # Sort files to find latest
        def get_episode_num(filepath):
            try:
                filename = os.path.basename(filepath)
                return int(filename.split("_")[-1].split(".")[0])
            except Exception:
                return -1
        actor_files.sort(key=get_episode_num, reverse=True)
        actor_path = actor_files[0]
        
    print(f"Selected PPO checkpoint: {actor_path}")
    
    # 2. Load model
    actor = PPOActor(state_dim=7, action_dim=7).to(device)
    actor.load_state_dict(torch.load(actor_path, map_location=device))
    actor.eval()
    print("Model loaded successfully.")
    
    # 3. Initialize env with rendering
    env = Environment(render_scene=True, render_roboteye=False)
    
    site_name = "robotgripper"
    site_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_SITE, site_name)
    jaw_qpos_adr = env.model.joint("robot6").qposadr[0]
    
    num_eval_episodes = 10
    dt = 0.2  # direct action step covers 0.2s of physics (5 cycles * 0.04s)
    for episode in range(num_eval_episodes):
        print(f"\n=== Commencing PPO Showcase Episode {episode + 1} ===")
        while True:
            try:
                env.reset_scene(randomize=["lights", "cubes"])
                color = np.random.choice(env.colors)
                print(f"Cube Color: {color}")
                cube_body_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, color + "_cube_body")
                env.find_xy(color)
                
                env.robot_set(env.after_scan, -1)
                env.simulate_scene(env.after_scan, -1, num_cycles=1)
                env.setclose_to_cube(radius=0.03, gripper_action=1.74533)
                
                state_obs, cube_init_pos, _, eef_xyz, eef_quat, _ = get_geometric_state(
                    env, site_id, cube_body_id, jaw_qpos_adr
                )
                break
            except Exception as e:
                print(f"Failed to setup initial state (retrying): {e}")
                continue
        init_z = cube_init_pos[2]
        
        sim_time = 0.0
        episode_done = False
        last_tick_time = time.perf_counter()
        
        while sim_time < 32.0 and not episode_done:
            # Enforce 1x real-time rate for 0.2s control steps
            now = time.perf_counter()
            elapsed = now - last_tick_time
            sleep_time = dt - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)
            last_tick_time = time.perf_counter()
            
            # Predict action deterministically
            state_tensor = torch.FloatTensor(state_obs).unsqueeze(0).to(device)
            with torch.no_grad():
                action_tensor, _, _ = actor.sample_action(state_tensor, evaluate=True)
                action = action_tensor.cpu().numpy()[0]
            
            # Execute step
            ik_failed = False
            try:
                execute_action(env, action, eef_xyz, eef_quat, site_name)
            except (np.linalg.LinAlgError, ValueError):
                ik_failed = True
                print("IK Failure during showcase execution. Terminating episode.")
                episode_done = True
                break
                
            sim_time += dt
            
            # Get next state
            state_obs, cube_pos, _, eef_xyz, eef_quat, _ = get_geometric_state(
                env, site_id, cube_body_id, jaw_qpos_adr
            )
            
            # Check contacts
            jaw_contact, finger_contact = check_cube_contacts(env)
            if jaw_contact and finger_contact:
                print(f"[Contact] Active pinch contact detected at {sim_time:.2f}s")
            elif jaw_contact or finger_contact:
                print(f"[Contact] Single finger contact detected (jaw: {jaw_contact}, finger: {finger_contact}) at {sim_time:.2f}s")
            
            # Check success condition
            if cube_pos[2] - init_z > 0.05:
                print(f"SUCCESS! Cube lifted successfully at {sim_time:.2f}s")
                episode_done = True
                time.sleep(1.0)
                break

if __name__ == "__main__":
    main()
