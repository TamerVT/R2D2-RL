# -*- coding: utf-8 -*-
"""
PPO Intermediate Evaluator

Evaluates the trained PPO policy using the exact same MPC candidate-evaluation 
and selection loop used during training, with rendering enabled so the user 
can inspect the physical trajectories.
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
from tqdm import tqdm

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

# Import environment and trajectory manager
from env.Environment import Environment, NodeAlignedTrajectory
from Models.PPO_networks import SymmetricCubeAligner, PPOActor
from Models.PPO_train import (
    get_geometric_state,
    scale_trajectory_action,
    decode_trajectory_waypoints,
    add_observation_noise,
    simulate_trajectory_segment,
    compute_environment_aware_reward,
    init_worker,
    simulate_trajectory_task,
    PPOAgent,
)
from scipy.spatial.transform import Rotation as R

def main():
    # Set start method to spawn explicitly to match PPO_eval/PPO_train
    try:
        multiprocessing.set_start_method("spawn", force=True)
    except RuntimeError:
        pass

    print("Initializing PPO Intermediate Evaluator...")
    
    # 1. Locate the latest checkpoint
    checkpoint_dir = os.path.join(PROJECT_ROOT, "checkpoints")
    if not os.path.exists(checkpoint_dir):
        print(f"No checkpoints directory found at {checkpoint_dir}")
        return
        
    actor_files = glob.glob(os.path.join(checkpoint_dir, "ppo_actor_*.pth"))
    if not actor_files:
        print("No trained PPO actor checkpoints found! Please run the PPO training pipeline first.")
        return
        
    actor_files.sort(key=os.path.getmtime, reverse=True)
    latest_actor = actor_files[0]
    print(f"Selected PPO checkpoint: {latest_actor}")
    
    # Initialize env with rendering enabled
    env = Environment(render_scene=True, render_roboteye=False)
    aligner = SymmetricCubeAligner()
    
    site_name = "robotgripper"
    site_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_SITE, site_name)
    jaw_qpos_adr = env.model.joint("robot6").qposadr[0]
    
    # Load agent
    agent = PPOAgent(state_dim=13, action_dim=21)
    agent.actor.load_state_dict(torch.load(latest_actor, map_location=torch.device("cuda" if torch.cuda.is_available() else "cpu")))
    agent.actor.eval()
    
    num_workers = 8
    print(f"[Eval] Initializing simulation pool with {num_workers} processes...")
    pool = multiprocessing.Pool(processes=num_workers, initializer=init_worker)
    
    num_episodes = 5
    time_limit = 32.0              # seconds of simulated time per episode
    trajectory_steps = 3
    segment_duration = 0.5         # seconds per trajectory segment
    dt = 0.04                      # policy timestep (25 Hz)
    steps_per_segment = int(round(segment_duration / dt))   # 12 steps
    
    success_count = 0
    
    try:
        for episode in range(num_episodes):
            print(f'\n=== Starting Evaluation Episode {episode + 1}/{num_episodes} ===')
            env.reset_scene(randomize=["lights", "cubes"])
            color = np.random.choice(env.colors)
            cube_body_id = mujoco.mj_name2id(
                env.model, mujoco.mjtObj.mjOBJ_BODY, color + "_cube_body"
            )
            env.find_xy(color)
            
            try:
                env.robot_set(env.after_scan, -1)
                env.simulate_scene(env.after_scan, -1, num_cycles=1)
                env.setclose_to_cube(radius=0.03, gripper_action=1.74533)
            except Exception as e:
                print(f"Setup failed: {e}")
                continue
                
            current_state, cube_init_pos, cube_init_quat, eef_xyz, eef_quat, _ = (
                get_geometric_state(env, site_id, cube_body_id, jaw_qpos_adr, aligner)
            )
            
            init_eef_pos = eef_xyz.copy()
            init_rot_matrix = R.from_quat(eef_quat).as_matrix()
            init_neg_z = init_rot_matrix @ np.array([0, 0, -1])
            init_pos_y = init_rot_matrix @ np.array([0, 1, 0])
            init_jaw_axis = init_rot_matrix @ np.array([0, 0, 1])
            init_y_axis = init_rot_matrix @ np.array([0, 1, 0])
            
            init_fingertip_offset = (init_jaw_axis * 0.03) - (init_y_axis * 0.01)
            fixed_target_grasp_pos = cube_init_pos - init_fingertip_offset
            init_curve_p1 = init_eef_pos + (init_neg_z * 0.01) + (init_pos_y * 0.01)
            
            # Initial forward trajectory setup from actor prediction
            # Note: We do NOT add observation noise in evaluation
            raw_action, log_prob, raw_x_t = agent.select_action(current_state, evaluate=True)
            scaled_deltas = scale_trajectory_action(raw_action)
            current_waypoints = decode_trajectory_waypoints(current_state, scaled_deltas)
            
            sim_time = 0.0
            episode_done = False
            episode_reward = 0.0
            episode_components_history = []
            
            pbar = tqdm(initial=sim_time, total=time_limit, desc=f"Episode {episode + 1}", unit="s")
            
            while sim_time < time_limit and not episode_done:
                prev_sim_time = sim_time
                
                # ========== PHASE 1: simulate current trajectory, collect snapshots ==========
                traj_manager = NodeAlignedTrajectory(trajectory_steps=trajectory_steps, segment_duration=segment_duration)
                traj_manager.reset(current_state[6:])
                traj_manager.current_waypoints = current_waypoints.copy()
                traj_manager._fit_next_regular_segment()
                
                snapshots = []
                phase1_failed = False
                
                for node_idx in range(trajectory_steps):
                    ik_failed = simulate_trajectory_segment(
                        env, traj_manager, site_id, site_name, dt, steps_per_segment, cube_body_id,
                    )
                    if ik_failed:
                        phase1_failed = True
                        break
                        
                    physical_state, phys_cube_pos, phys_cube_quat, phys_eef_xyz, \
                        phys_eef_quat, phys_aligned = get_geometric_state(
                            env, site_id, cube_body_id, jaw_qpos_adr, aligner,
                        )
                    phys_sim_time = sim_time + (node_idx + 1) * segment_duration
                    
                    phys_step_reward, phys_step_components = compute_environment_aware_reward(
                        env, phys_cube_pos, phys_cube_quat,
                        phys_eef_xyz, phys_eef_quat,
                        init_eef_pos, init_curve_p1, physical_state[-1],
                        cube_init_pos, cube_init_quat,
                        phys_aligned, phys_sim_time, fixed_target_grasp_pos,
                    )
                    episode_reward += phys_step_reward
                    episode_components_history.append(phys_step_components)
                    
                    snapshot_physics = env.get_snapshot()
                    snap_state, snap_cube_pos, _, _, _, _ = get_geometric_state(
                        env, site_id, cube_body_id, jaw_qpos_adr, aligner,
                    )
                    node_sim_time = sim_time + (node_idx + 1) * segment_duration
                    
                    snapshots.append({
                        "physics": snapshot_physics,
                        "state":   snap_state.copy(),
                        "sim_time": node_sim_time,
                    })
                    
                    if snap_cube_pos[2] - cube_init_pos[2] > 0.05:
                        episode_done = True
                        break
                        
                if phase1_failed or len(snapshots) == 0:
                    break
                if episode_done:
                    break
                    
                # ========== PHASE 2: evaluate network prediction at each snapshot ==========
                evaluated_by_snap = [[] for _ in range(len(snapshots))]
                
                if len(snapshots) > 0:
                    # In evaluation, we can sample stochastically to mimic training's search space,
                    # or deterministically. Let's sample stochastically (evaluate=False) to find the best local path.
                    num_samples = 5
                    flat_snapshots = []
                    states_batch = []
                    for snap in snapshots:
                        for _ in range(num_samples):
                            flat_snapshots.append(snap)
                            states_batch.append(snap["state"])
                            
                    batch_states = np.array(states_batch)
                    # Use evaluate=False to get stochastic exploration candidates
                    batch_actions, _, _ = agent.select_action_batch(batch_states, evaluate=False)
                    
                    tasks = []
                    for idx, snap in enumerate(flat_snapshots):
                        snap_action = batch_actions[idx]
                        snap_scaled_deltas = scale_trajectory_action(snap_action)
                        snap_waypoints = decode_trajectory_waypoints(
                            snap["state"], snap_scaled_deltas,
                        )
                        
                        task_args = (
                            snap["state"],
                            snap["physics"],
                            snap_waypoints,
                            snap["sim_time"],
                            init_eef_pos,
                            init_curve_p1,
                            cube_init_pos,
                            cube_init_quat,
                            cube_body_id,
                            site_name,
                            dt,
                            steps_per_segment,
                            trajectory_steps,
                            segment_duration,
                            fixed_target_grasp_pos,
                        )
                        tasks.append((snap_waypoints, task_args))
                        
                    # Dispatch simulation tasks in parallel
                    sim_results = pool.map(simulate_trajectory_task, [t[1] for t in tasks])
                    
                    for idx, (cumulative_reward, cumulative_components, final_state, eval_done) in enumerate(sim_results):
                        snap_idx = idx // num_samples
                        snap = flat_snapshots[idx]
                        snap_waypoints = tasks[idx][0]
                        
                        evaluated_by_snap[snap_idx].append({
                            "snapshot":  snap,
                            "waypoints": snap_waypoints,
                            "reward":    cumulative_reward,
                            "components": cumulative_components,
                        })
                        
                # ========== PHASE 3: advance from the globally best snapshot+action ==========
                best_candidate = None
                best_reward = -np.inf
                for snap_i, candidates in enumerate(evaluated_by_snap):
                    for cand in candidates:
                        if cand["reward"] > best_reward:
                            best_reward = cand["reward"]
                            best_candidate = cand
                            
                if best_candidate is None:
                    break
                    
                chosen = best_candidate
                env.reset_state(chosen["snapshot"]["physics"])
                
                # Sync render window with chosen state
                if env.viewer is not None:
                    env.viewer.sync()
                    
                current_state    = chosen["snapshot"]["state"].copy()
                current_waypoints = chosen["waypoints"].copy()
                sim_time = chosen["snapshot"]["sim_time"] + trajectory_steps * segment_duration
                
                time_advanced = sim_time - prev_sim_time
                pbar.update(time_advanced)
                pbar.set_postfix({"reward": f"{episode_reward:.2f}"})
                
            pbar.close()
            
            # Check success
            _, final_cube_pos, _, _, _, _ = get_geometric_state(env, site_id, cube_body_id, jaw_qpos_adr, aligner)
            if final_cube_pos[2] - cube_init_pos[2] > 0.05:
                print(f"SUCCESS! Cube lifted successfully in Episode {episode + 1}")
                success_count += 1
            else:
                print(f"FAILED. Episode {episode + 1} did not lift the cube.")
                
    finally:
        print("Closing simulation pool...")
        pool.close()
        pool.join()
        print("Done.")
        
    print(f"\nEvaluation complete: Success rate {success_count}/{num_episodes} ({(success_count/num_episodes)*100:.1f}%)")

if __name__ == "__main__":
    main()
