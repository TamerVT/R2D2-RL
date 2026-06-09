# -*- coding: utf-8 -*-
"""
PPO Showcase Evaluator

Runs a fully trained PPO Trajectory Planner in inference mode with live rendering
using an asynchronous multiprocessing architecture.
"""

import os
import sys
import glob
import time
from pathlib import Path
import numpy as np
import torch
import mujoco
import multiprocessing

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from env.Environment import Environment, NodeAlignedTrajectory
from Models.PPO_networks import SymmetricCubeAligner
from Models.PPO_train import (
    get_geometric_state, 
    scale_trajectory_action, 
)
from scipy.spatial.transform import Rotation as R

def compute_worker(observation_queue, trajectory_queue, checkpoint_path, device_str, project_root_str):
    # Ensure sys.path contains project root in the spawned child process
    import sys
    if project_root_str not in sys.path:
        sys.path.append(project_root_str)
        
    import torch
    from Models.PPO_networks import PPOActor
    
    device = torch.device(device_str)
    
    print(f"[Compute Worker] Initializing PPOActor on {device_str}...")
    actor = PPOActor(state_dim=7, action_dim=21).to(device)
    actor.load_state_dict(torch.load(checkpoint_path, map_location=device))
    actor.eval()
    print("[Compute Worker] Model loaded successfully.")
    
    while True:
        try:
            item = observation_queue.get()
            if item is None:
                # Shutdown signal
                break
            
            snap_state, snap_idx = item
            
            # Predict trajectory deterministically (evaluate=True returns deterministic actions)
            state_tensor = torch.FloatTensor(snap_state).unsqueeze(0).to(device)
            with torch.no_grad():
                action_tensor, _, _ = actor.sample_action(state_tensor, evaluate=True)
                raw_action = action_tensor.cpu().numpy()[0]
            
            # Scale deltas
            scaled_deltas = scale_trajectory_action(raw_action)
            
            # Put scaled deltas and the snap_idx into the queue
            trajectory_queue.put((scaled_deltas, snap_idx))
        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"[Compute Worker] Error during inference: {e}")
            break
            
    print("[Compute Worker] Process exiting.")

def drain_queue(q):
    while True:
        try:
            q.get_nowait()
        except Exception:
            break

def main():
    # Set start method to spawn explicitly
    try:
        multiprocessing.set_start_method("spawn", force=True)
    except RuntimeError:
        pass
        
    print("Initializing PPO Showcase Evaluator...")
    
    # 1. Locate the latest checkpoint
    checkpoint_dir = os.path.join(PROJECT_ROOT, "checkpoints")
    if not os.path.exists(checkpoint_dir):
        print(f"No checkpoints directory found at {checkpoint_dir}")
        return
        
    actor_files = glob.glob(os.path.join(checkpoint_dir, "ppo_actor_*.pth"))
    if not actor_files:
        print("No trained PPO actor checkpoints found! Please run the PPO training pipeline first.")
        return
        
    latest_actor = max(actor_files, key=os.path.getctime)
    print(f"Selected PPO checkpoint: {latest_actor}")
    
    # 2. Setup queues and spawn the Compute Process
    observation_queue = multiprocessing.Queue()
    trajectory_queue = multiprocessing.Queue()
    
    device_str = "cuda" if torch.cuda.is_available() else "cpu"
    
    worker_process = multiprocessing.Process(
        target=compute_worker,
        args=(
            observation_queue, 
            trajectory_queue, 
            latest_actor, 
            device_str,
            str(PROJECT_ROOT)
        )
    )
    worker_process.start()
    
    # 3. Initialize the environment loop
    env = Environment(render_scene=True, render_roboteye=False)
    aligner = SymmetricCubeAligner()
    
    site_name = "robotgripper"
    site_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_SITE, site_name)
    jaw_qpos_adr = env.model.joint("robot6").qposadr[0]
    
    trajectory_steps = 3
    segment_duration = 0.5         # seconds between waypoints
    dt = 0.04
    steps_per_segment = int(round(segment_duration / dt))  # 12
    num_eval_episodes = 10
    
    try:
        for episode in range(num_eval_episodes):
            print(f"\n=== Commencing PPO Showcase Episode {episode + 1} ===")
            env.reset_scene(randomize=["lights", "cubes"])
            color = np.random.choice(env.colors)
            cube_body_id = mujoco.mj_name2id(
                env.model, mujoco.mjtObj.mjOBJ_BODY, color + "_cube_body"
            )
            env.find_xy(color)
            
            try:
                env.robot_set(env.after_scan, -1)
                env.simulate_scene(env.after_scan, -1, num_cycles=1)
                env.getclose_to_cube(radius=0.03, gripper_action=1.74533)
            except Exception as e:
                print(f"Failed to setup initial state: {e}")
                continue
                
            # Get initial cube height for success condition
            _, init_cube_pos, _, _, _, _ = get_geometric_state(
                env, site_id, cube_body_id, jaw_qpos_adr, aligner
            )
            init_z = init_cube_pos[2]
            
            # Capture initial reference cube pose for absolute target tracking
            cube_xyz_ref = env.data.xpos[cube_body_id].copy()
            cube_quat_ref = R.from_matrix(env.data.xmat[cube_body_id].reshape(3, 3)).as_quat()
            
            mj_quat = np.zeros(4)
            mujoco.mju_mat2Quat(mj_quat, env.data.site_xmat[site_id].flatten())
            eef_quat_scipy = np.array([mj_quat[1], mj_quat[2], mj_quat[3], mj_quat[0]])
            aligned_cube_quat_ref = aligner.get_closest_symmetry(cube_quat_ref, eef_quat_scipy)
            
            # Drain any stale values from the queues before beginning the episode
            drain_queue(observation_queue)
            drain_queue(trajectory_queue)
            
            # Get initial observation
            current_state, _, _, _, _, _ = get_geometric_state(
                env, site_id, cube_body_id, jaw_qpos_adr, aligner
            )
            
            # Instantiate clean trajectory manager
            traj_manager = NodeAlignedTrajectory(
                trajectory_steps=trajectory_steps, 
                segment_duration=segment_duration
            )
            traj_manager.reset(current_state[6:] if len(current_state) == 13 else current_state)
            
            # Kickstart the handshake by sending the first snapshot
            snap_idx, snap_state = traj_manager.get_snapshot_context()
            observation_queue.put((snap_state, snap_idx))
            
            nn_pending = True
            sim_time = 0.0
            episode_done = False
            last_tick_time = time.perf_counter()
            
            while sim_time < 32.0 and not episode_done:
                # 1. Enforce 1x real-time policy loop (25 Hz)
                now = time.perf_counter()
                elapsed = now - last_tick_time
                sleep_time = dt - elapsed
                if sleep_time > 0:
                    time.sleep(sleep_time)
                last_tick_time = time.perf_counter()
                
                # 2. Check for updates from the compute process
                updated_received = False
                try:
                    while not trajectory_queue.empty():
                        scaled_deltas, returned_snap_idx = trajectory_queue.get_nowait()
                        traj_manager.schedule_update(scaled_deltas, returned_snap_idx)
                        nn_pending = False
                        updated_received = True
                except Exception:
                    pass
                    
                # If we swapped the buffer, update the baseline reference pose instantly!
                if updated_received:
                    cube_xyz_ref = env.data.xpos[cube_body_id].copy()
                    cube_quat_ref = R.from_matrix(env.data.xmat[cube_body_id].reshape(3, 3)).as_quat()
                    
                    mj_quat = np.zeros(4)
                    mujoco.mju_mat2Quat(mj_quat, env.data.site_xmat[site_id].flatten())
                    eef_quat_scipy = np.array([mj_quat[1], mj_quat[2], mj_quat[3], mj_quat[0]])
                    aligned_cube_quat_ref = aligner.get_closest_symmetry(cube_quat_ref, eef_quat_scipy)
                    
                # 3. Request the next prediction when the transition segment is complete
                    next_snap_idx, next_snap_state = traj_manager.get_snapshot_context()
                    if next_snap_idx < len(traj_manager.current_waypoints):
                        observation_queue.put((next_snap_state, next_snap_idx))
                        nn_pending = True
                
                # 4. Advance spline
                target = traj_manager.step(dt)
                
                # 5. Extract target pose in world space
                rel_rotation = R.from_euler("xyz", target[3:6])
                target_quat = (R.from_quat(aligned_cube_quat_ref) * rel_rotation.inv()).as_quat()
                target_xyz = cube_xyz_ref - R.from_quat(target_quat).apply(target[:3])
                gripper_target = float(np.clip(target[6], 0.0, 1.74533))
                target_pose = np.concatenate([target_xyz, target_quat])
                
                # 6. Step physics
                try:
                    target_joints, _ = env.ik_solver_6dof(target_pose, site_name=site_name)
                    env.simulate_scene(target_joints, gripper_target, num_cycles=1)
                except (np.linalg.LinAlgError, ValueError):
                    print("IK Failure during showcase execution. Terminating episode.")
                    episode_done = True
                    break
                    
                sim_time += dt
                
                # 7. Check if lifted successfully
                _, new_cube_pos, _, _, _, _ = get_geometric_state(
                    env, site_id, cube_body_id, jaw_qpos_adr, aligner
                )
                if new_cube_pos[2] - init_z > 0.05:
                    print(f"SUCCESS! Cube lifted successfully at {sim_time:.2f}s")
                    episode_done = True
                    time.sleep(1.0) # Pause to let user see success
                    break
                    
    finally:
        # 4. Clean up worker process
        print("\nCleaning up processes...")
        observation_queue.put(None)
        worker_process.join(timeout=2.0)
        if worker_process.is_alive():
            print("Terminating worker process...")
            worker_process.terminate()
            worker_process.join()
        print("Done.")

if __name__ == "__main__":
    main()
