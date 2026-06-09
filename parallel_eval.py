# -*- coding: utf-8 -*-
"""
Parallel evaluation script for PPO checkpoints.
"""
import os
import sys
import glob
import numpy as np
import torch
import mujoco
from pathlib import Path
from scipy.spatial.transform import Rotation as R
import multiprocessing

# Add project root and Models to path
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.append(str(SCRIPT_DIR))
MODELS_DIR = SCRIPT_DIR / "Models"
if str(MODELS_DIR) not in sys.path:
    sys.path.append(str(MODELS_DIR))

from env.Environment import Environment, NodeAlignedTrajectory
from Models.PPO_networks import SymmetricCubeAligner, PPOActor
from Models.PPO_train import get_geometric_state, scale_trajectory_action, reconstruct_13d_state

# Multiprocessing Worker Globals
worker_env = None
worker_aligner = None
worker_site_id = None
worker_jaw_qpos_adr = None
worker_actor = None
worker_device = None

def init_worker(checkpoint_path):
    global worker_env, worker_aligner, worker_site_id, worker_jaw_qpos_adr, worker_actor, worker_device
    worker_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load Actor
    worker_actor = PPOActor(state_dim=7, action_dim=21).to(worker_device)
    worker_actor.load_state_dict(torch.load(checkpoint_path, map_location=worker_device))
    worker_actor.eval()
    
    # Initialize Environment
    worker_env = Environment(render_scene=False, render_roboteye=False)
    worker_aligner = SymmetricCubeAligner()
    worker_site_id = mujoco.mj_name2id(worker_env.model, mujoco.mjtObj.mjOBJ_SITE, "robotgripper")
    worker_jaw_qpos_adr = worker_env.model.joint("robot6").qposadr[0]

def evaluate_episode_task(episode_seed):
    global worker_env, worker_aligner, worker_site_id, worker_jaw_qpos_adr, worker_actor, worker_device
    
    np.random.seed(episode_seed)
    worker_env.reset_scene(randomize=["lights", "cubes"])
    color = np.random.choice(worker_env.colors)
    cube_body_id = mujoco.mj_name2id(worker_env.model, mujoco.mjtObj.mjOBJ_BODY, color + "_cube_body")
    worker_env.find_xy(color)
    
    try:
        worker_env.robot_set(worker_env.after_scan, -1)
        worker_env.simulate_scene(worker_env.after_scan, -1, num_cycles=1)
        worker_env.setclose_to_cube(radius=0.03, gripper_action=1.74533)
    except Exception:
        return False
        
    _, init_cube_pos, _, _, _, _ = get_geometric_state(worker_env, worker_site_id, cube_body_id, worker_jaw_qpos_adr, worker_aligner)
    init_z = init_cube_pos[2]
    
    cube_xyz_ref = worker_env.data.xpos[cube_body_id].copy()
    cube_quat_ref = R.from_matrix(worker_env.data.xmat[cube_body_id].reshape(3, 3)).as_quat()
    
    mj_quat = np.zeros(4)
    mujoco.mju_mat2Quat(mj_quat, worker_env.data.site_xmat[worker_site_id].flatten())
    eef_quat_scipy = np.array([mj_quat[1], mj_quat[2], mj_quat[3], mj_quat[0]])
    aligned_cube_quat_ref = worker_aligner.get_closest_symmetry(cube_quat_ref, eef_quat_scipy)
    
    current_state, _, _, _, _, _ = get_geometric_state(worker_env, worker_site_id, cube_body_id, worker_jaw_qpos_adr, worker_aligner)
    
    trajectory_steps = 3
    segment_duration = 0.5
    dt = 0.04
    
    traj_manager = NodeAlignedTrajectory(trajectory_steps=trajectory_steps, segment_duration=segment_duration)
    traj_manager.reset(current_state)
    
    sim_time = 0.0
    episode_done = False
    
    while sim_time < 32.0 and not episode_done:
        if not traj_manager.is_in_transition:
            next_snap_idx, next_snap_state = traj_manager.get_snapshot_context()
            if next_snap_idx < len(traj_manager.current_waypoints):
                state_tensor = torch.FloatTensor(next_snap_state).unsqueeze(0).to(worker_device)
                with torch.no_grad():
                    action_tensor, _, _ = worker_actor.sample_action(state_tensor, evaluate=True)
                    raw_action = action_tensor.cpu().numpy()[0]
                scaled_deltas = scale_trajectory_action(raw_action)
                traj_manager.schedule_update(scaled_deltas, next_snap_idx)
                
                cube_xyz_ref = worker_env.data.xpos[cube_body_id].copy()
                cube_quat_ref = R.from_matrix(worker_env.data.xmat[cube_body_id].reshape(3, 3)).as_quat()
                
                mj_quat = np.zeros(4)
                mujoco.mju_mat2Quat(mj_quat, worker_env.data.site_xmat[worker_site_id].flatten())
                eef_quat_scipy = np.array([mj_quat[1], mj_quat[2], mj_quat[3], mj_quat[0]])
                aligned_cube_quat_ref = worker_aligner.get_closest_symmetry(cube_quat_ref, eef_quat_scipy)
        
        target = traj_manager.step(dt)
        rel_rotation = R.from_euler("xyz", target[3:6])
        target_quat = (R.from_quat(aligned_cube_quat_ref) * rel_rotation.inv()).as_quat()
        target_xyz = cube_xyz_ref - R.from_quat(target_quat).apply(target[:3])
        gripper_target = float(np.clip(target[6], 0.0, 1.74533))
        target_pose = np.concatenate([target_xyz, target_quat])
        
        try:
            target_joints, _ = worker_env.ik_solver_6dof(target_pose, site_name="robotgripper")
            worker_env.simulate_scene(target_joints, gripper_target, num_cycles=1)
        except Exception:
            break
            
        sim_time += dt
        
        _, new_cube_pos, _, _, _, _ = get_geometric_state(worker_env, worker_site_id, cube_body_id, worker_jaw_qpos_adr, worker_aligner)
        if new_cube_pos[2] - init_z > 0.05:
            return True
            
    return False

def evaluate_checkpoint_parallel(checkpoint_path, num_episodes=20):
    print(f"Evaluating checkpoint: {checkpoint_path} in parallel", flush=True)
    num_workers = 8
    
    seeds = [1337 + i for i in range(num_episodes)]
    
    # Use spawn to prevent CUDA re-initialization issues in subprocesses
    ctx = multiprocessing.get_context("spawn")
    with ctx.Pool(processes=num_workers, initializer=init_worker, initargs=(checkpoint_path,)) as pool:
        results = pool.map(evaluate_episode_task, seeds)
        
    successes = sum(results)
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
        evaluate_checkpoint_parallel(latest_checkpoint)
        
        # Also evaluate an early checkpoint if available (e.g. ppo_actor_020.pth)
        early_checkpoints = [f for f in actor_files if get_episode_num(f) in [20, 30, 40, 50]]
        if early_checkpoints:
            evaluate_checkpoint_parallel(early_checkpoints[0])
    else:
        print("No checkpoints found.", flush=True)
