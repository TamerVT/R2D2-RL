# -*- coding: utf-8 -*-
"""
PPO Trajectory Planner Training Pipeline.
"""

from pathlib import Path
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import mujoco
from scipy.spatial.transform import Rotation as R
import multiprocessing
import glob
from tqdm import tqdm

from env.Environment import Environment, NodeAlignedTrajectory
from PPO_networks import SymmetricCubeAligner, PPOActor, PPOCritic
from reward import compute_environment_aware_reward

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =============================================================================
# TRAJECTORY PROCESSING HELPERS (Identical to original SAC environment scales)
# =============================================================================
MAX_TRANSLATION_DELTA = 0.01    # metres per waypoint delta
MAX_ROTATION_DELTA    = 0.1     # radians per waypoint delta
MAX_GRIPPER_DELTA     = 0.2     # jaw position units per waypoint delta

def add_observation_noise(state, pos_noise_std=0.005, rot_noise_std=0.002):
    """Synthetic noise simulating visual-head prediction errors."""
    noisy = state.copy()
    noisy[:3] += np.random.normal(0, pos_noise_std, size=3)
    noisy[3:6] += np.random.normal(0, rot_noise_std, size=3)
    return noisy

def scale_trajectory_action(raw_action_21d):
    """Scale tanh-squashed 21-D action to physical per-waypoint deltas."""
    traj = raw_action_21d.reshape(3, 7).copy()
    traj[:, :3]  *= MAX_TRANSLATION_DELTA
    traj[:, 3:6] *= MAX_ROTATION_DELTA
    traj[:, 6]   *= MAX_GRIPPER_DELTA
    return traj

def decode_trajectory_waypoints(base_state, scaled_deltas):
    """Cumulative-sum the per-waypoint deltas into absolute waypoints."""
    cumulative = np.cumsum(scaled_deltas, axis=0)
    waypoints = (base_state + cumulative).astype(np.float32)
    waypoints[:, 6] = np.clip(waypoints[:, 6], 0.0, 1.74533)
    return waypoints

def get_geometric_state(env, site_id, cube_body_id, jaw_qpos_adr, aligner):
    """Compiles a 7-D relative state: [rel_xyz(3), rel_euler(3), jaw_pos(1)]."""
    mujoco.mj_forward(env.model, env.data)
    cube_xyz = env.data.xpos[cube_body_id].copy()
    cube_quat_scipy = R.from_matrix(
        env.data.xmat[cube_body_id].reshape(3, 3)
    ).as_quat()

    eef_xyz = env.data.site_xpos[site_id].copy()
    mj_quat = np.zeros(4)
    mujoco.mju_mat2Quat(mj_quat, env.data.site_xmat[site_id].flatten())
    eef_quat_scipy = np.array([mj_quat[1], mj_quat[2], mj_quat[3], mj_quat[0]])

    rel_xyz = cube_xyz - eef_xyz
    aligned_cube_quat = aligner.get_closest_symmetry(cube_quat_scipy, eef_quat_scipy)
    rel_rotation = R.from_quat(eef_quat_scipy).inv() * R.from_quat(aligned_cube_quat)
    rel_euler = rel_rotation.as_euler("xyz")

    current_jaw_pos = env.data.qpos[jaw_qpos_adr]
    state = np.concatenate([rel_xyz, rel_euler, [current_jaw_pos]])
    return state, cube_xyz, cube_quat_scipy, eef_xyz, eef_quat_scipy, aligned_cube_quat

def simulate_trajectory_segment(env, traj_manager, site_id, site_name,
                                dt, steps_per_segment, cube_body_id):
    """Advance the simulation through one trajectory segment (0.2 s)."""
    cube_xyz_ref = env.data.xpos[cube_body_id].copy()
    cube_quat_ref = R.from_matrix(env.data.xmat[cube_body_id].reshape(3, 3)).as_quat()

    for _ in range(steps_per_segment):
        target = traj_manager.step(dt)
        rel_rotation = R.from_euler("xyz", target[3:6])
        target_xyz = cube_xyz_ref - target[:3]
        target_quat = (R.from_quat(cube_quat_ref) * rel_rotation.inv()).as_quat()
        gripper_target = float(np.clip(target[6], 0.0, 1.74533))
        target_pose = np.concatenate([target_xyz, target_quat])

        try:
            target_joints, _ = env.ik_solver_6dof(target_pose, site_name=site_name)
            env.simulate_scene(target_joints, gripper_target, num_cycles=1)
        except (np.linalg.LinAlgError, ValueError):
            return True          # IK failure
    return False                 # success


# =============================================================================
# PPO AGENT AND ROLLOUT BUFFER
# =============================================================================
class PPOBuffer:
    def __init__(self):
        self.clear()

    def push(self, state, action, raw_action, log_prob, reward, next_state, done):
        self.states.append(state)
        self.actions.append(action)
        self.raw_actions.append(raw_action)
        self.log_probs.append(log_prob)
        self.rewards.append(reward)
        self.next_states.append(next_state)
        self.dones.append(done)

    def clear(self):
        self.states = []
        self.actions = []
        self.raw_actions = []
        self.log_probs = []
        self.rewards = []
        self.next_states = []
        self.dones = []

    def __len__(self):
        return len(self.states)

    def get_tensors(self, critic, gamma):
        states_t = torch.FloatTensor(np.array(self.states)).to(device)
        actions_t = torch.FloatTensor(np.array(self.actions)).to(device)
        raw_actions_t = torch.FloatTensor(np.array(self.raw_actions)).to(device)
        log_probs_t = torch.FloatTensor(np.array(self.log_probs)).to(device)
        rewards_t = torch.FloatTensor(np.array(self.rewards)).unsqueeze(1).to(device) * 0.05
        next_states_t = torch.FloatTensor(np.array(self.next_states)).to(device)
        dones_t = torch.FloatTensor(np.array(self.dones)).unsqueeze(1).to(device)

        with torch.no_grad():
            values_t = critic(states_t)
            next_values_t = critic(next_states_t)
            # TD(0) value targets
            returns_t = rewards_t + gamma * (1.0 - dones_t) * next_values_t
            # Advantage calculation
            advantages_t = returns_t - values_t
            # Normalize advantages
            advantages_t = (advantages_t - advantages_t.mean()) / (advantages_t.std() + 1e-8)

        return states_t, actions_t, raw_actions_t, log_probs_t, returns_t, advantages_t


class PPOAgent:
    def __init__(self, state_dim=7, action_dim=21, lr=3e-4, gamma=0.97, clip_eps=0.2, c_val=0.5, c_ent=0.001):
        self.gamma = gamma
        self.clip_eps = clip_eps
        self.c_val = c_val
        self.c_ent = c_ent

        self.actor = PPOActor(state_dim, action_dim).to(device)
        self.critic = PPOCritic(state_dim).to(device)

        self.actor_opt = optim.Adam(self.actor.parameters(), lr=lr)
        self.critic_opt = optim.Adam(self.critic.parameters(), lr=lr, weight_decay=1e-4)

    def select_action(self, state, evaluate=False):
        """Select single action (evaluated on CPU/numpy interfaces)."""
        state = torch.FloatTensor(state).unsqueeze(0).to(device)
        with torch.no_grad():
            action, log_prob, raw_action = self.actor.sample_action(state, evaluate=evaluate)
            return action.cpu().numpy()[0], log_prob.cpu().numpy()[0], raw_action.cpu().numpy()[0]

    def select_action_batch(self, states, evaluate=False):
        """Batch-query action selection for candidate evaluation."""
        states_tensor = torch.FloatTensor(states).to(device)
        with torch.no_grad():
            actions, log_probs, raw_actions = self.actor.sample_action(states_tensor, evaluate=evaluate)
            return actions.cpu().numpy(), log_probs.cpu().numpy(), raw_actions.cpu().numpy()

    def update(self, buffer, batch_size=64, K_epochs=10):
        states, actions, raw_actions, old_log_probs, returns, advantages = buffer.get_tensors(self.critic, self.gamma)
        
        actor_losses = []
        critic_losses = []
        entropies = []
        
        dataset_size = states.size(0)
        
        for _ in range(K_epochs):
            indices = torch.randperm(dataset_size)
            for start_idx in range(0, dataset_size, batch_size):
                end_idx = min(start_idx + batch_size, dataset_size)
                batch_idx = indices[start_idx:end_idx]
                
                b_states = states[batch_idx]
                b_raw_actions = raw_actions[batch_idx]
                b_old_log_probs = old_log_probs[batch_idx]
                b_returns = returns[batch_idx]
                b_advantages = advantages[batch_idx]
                
                new_log_probs, entropy = self.actor.evaluate_actions(b_states, b_raw_actions)
                ratios = torch.exp(new_log_probs - b_old_log_probs)
                
                # Clipped Policy Gradient Objective
                surr1 = ratios * b_advantages
                surr2 = torch.clamp(ratios, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * b_advantages
                policy_loss = -torch.min(surr1, surr2).mean()
                
                # Value baseline regression loss
                values = self.critic(b_states)
                value_loss = F.mse_loss(values, b_returns)
                
                # Joint Loss
                loss = policy_loss + self.c_val * value_loss - self.c_ent * entropy.mean()
                
                # Gradient update step
                self.actor_opt.zero_grad()
                self.critic_opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.actor.parameters(), max_norm=0.5)
                nn.utils.clip_grad_norm_(self.critic.parameters(), max_norm=0.5)
                self.actor_opt.step()
                self.critic_opt.step()
                
                actor_losses.append(policy_loss.item())
                critic_losses.append(value_loss.item())
                entropies.append(entropy.mean().item())
                
        return {
            "actor_loss": np.mean(actor_losses),
            "critic_loss": np.mean(critic_losses),
            "entropy": np.mean(entropies)
        }


# =============================================================================
# MULTIPROCESSING SIMULATION WORKERS
# =============================================================================
worker_env = None
worker_aligner = None
worker_site_id = None
worker_jaw_qpos_adr = None

def init_worker():
    global worker_env, worker_aligner, worker_site_id, worker_jaw_qpos_adr
    from env.Environment import Environment
    from PPO_networks import SymmetricCubeAligner
    import mujoco
    worker_env = Environment(render_scene=False, render_roboteye=False)
    worker_aligner = SymmetricCubeAligner()
    worker_site_id = mujoco.mj_name2id(worker_env.model, mujoco.mjtObj.mjOBJ_SITE, "robotgripper")
    worker_jaw_qpos_adr = worker_env.model.joint("robot6").qposadr[0]

def simulate_trajectory_task(args):
    (
        snap_state,
        snapshot_physics,
        snap_waypoints,
        snap_sim_time,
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
    ) = args

    global worker_env, worker_aligner, worker_site_id, worker_jaw_qpos_adr
    if worker_env is None:
        init_worker()

    worker_env.reset_state(snapshot_physics)

    eval_traj = NodeAlignedTrajectory(trajectory_steps=trajectory_steps, segment_duration=segment_duration)
    eval_traj.reset(snap_state)
    eval_traj.current_waypoints = snap_waypoints.copy()
    eval_traj._fit_next_regular_segment()

    cumulative_reward = 0.0
    cumulative_components = {
        "approach": 0.0,
        "jaw_closed": 0.0,
        "grasp": 0.0,
        "upright": 0.0,
        "align": 0.0,
        "cube_xy": 0.0,
        "cube_roll": 0.0,
        "lift": 0.0,
        "force": 0.0,
        "time": 0.0,
        "success": 0.0,
    }
    eval_done = False

    for pred_node in range(trajectory_steps):
        ik_failed = simulate_trajectory_segment(
            worker_env, eval_traj, worker_site_id, site_name, dt, steps_per_segment, cube_body_id,
        )
        if ik_failed:
            break

        eval_state, eval_cube_pos, eval_cube_quat, eval_eef_xyz, \
            eval_eef_quat, eval_aligned = get_geometric_state(
                worker_env, worker_site_id, cube_body_id, worker_jaw_qpos_adr, worker_aligner,
            )
        eval_time = snap_sim_time + (pred_node + 1) * segment_duration

        step_reward, step_components = compute_environment_aware_reward(
            worker_env, eval_cube_pos, eval_cube_quat,
            eval_eef_xyz, eval_eef_quat,
            init_eef_pos, init_curve_p1, eval_state[-1],
            cube_init_pos, cube_init_quat,
            eval_aligned, eval_time, fixed_target_grasp_pos,
        )
        cumulative_reward += step_reward
        for k, v in step_components.items():
            cumulative_components[k] += v

        if eval_cube_pos[2] - cube_init_pos[2] > 0.05:
            eval_done = True
            break

    final_state, _, _, _, _, _ = get_geometric_state(
        worker_env, worker_site_id, cube_body_id, worker_jaw_qpos_adr, worker_aligner,
    )

    return cumulative_reward, cumulative_components, final_state, eval_done


# =============================================================================
# MAIN TRAINING PIPELINE
# =============================================================================
def main_training_loop():
    env = Environment(render_scene=False, render_roboteye=False)
    aligner = SymmetricCubeAligner()

    site_name = "robotgripper"
    site_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_SITE, site_name)
    jaw_qpos_adr = env.model.joint("robot6").qposadr[0]

    agent = PPOAgent(state_dim=7, action_dim=21)
    buffer = PPOBuffer()

    checkpoint_dir = "./checkpoints"
    os.makedirs(checkpoint_dir, exist_ok=True)

    start_episode = 0
    update_threshold = 512

    # Load latest PPO checkpoint if resuming
    actor_files = glob.glob(os.path.join(checkpoint_dir, "ppo_actor_*.pth"))
    if actor_files:
        def get_episode_num(filepath):
            try:
                filename = os.path.basename(filepath)
                return int(filename.split("_")[-1].split(".")[0])
            except Exception:
                return -1
        actor_files.sort(key=get_episode_num, reverse=True)
        
        for filepath in actor_files:
            ep = get_episode_num(filepath)
            critic_path = os.path.join(checkpoint_dir, f"ppo_critic_{ep:03d}.pth")
            if os.path.exists(critic_path):
                try:
                    agent.actor.load_state_dict(torch.load(filepath, map_location=device))
                    # We do not load the old critic weights because returns have been scaled down by 0.05.
                    # Starting the critic from scratch prevents massive initial gradient gradients.
                    # agent.critic.load_state_dict(torch.load(critic_path, map_location=device))
                    start_episode = ep
                    print(f"[Training] Resumed training from episode {start_episode} using PPO checkpoint {filepath}")
                    break
                except Exception as e:
                    print(f"[Training] Mismatch or error loading {filepath}: {e}")
                    continue

    total_episodes = 500
    batch_size = 64
    time_limit = 32.0              # seconds of simulated time per episode

    trajectory_steps = 3
    segment_duration = 0.5         # seconds per trajectory segment
    dt = 0.04                      # policy timestep (25 Hz)
    steps_per_segment = int(round(segment_duration / dt))   # 12 steps (0.48 seconds total per segment)

    print("[Training] Launching PPO trajectory planner training loop...")

    # Initialize persistent CPU simulation pool
    num_workers = 8
    print(f"[Training] Initializing simulation pool with {num_workers} processes...")
    pool = multiprocessing.Pool(processes=num_workers, initializer=init_worker)

    for episode in range(start_episode, total_episodes):
        print(f'[Training] Starting Episode {episode}')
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
        except Exception:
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
        noisy_state = add_observation_noise(current_state)
        raw_action, log_prob, raw_x_t = agent.select_action(noisy_state, evaluate=False)
        scaled_deltas = scale_trajectory_action(raw_action)
        current_waypoints = decode_trajectory_waypoints(current_state, scaled_deltas)

        sim_time = 0.0
        episode_done = False
        episode_reward = 0.0
        episode_components_history = []
        episode_components = {}
        train_metrics = []

        pbar = tqdm(initial=sim_time, total=time_limit, desc=f"Episode {episode:03d}", unit="s")

        while sim_time < time_limit and not episode_done:
            prev_sim_time = sim_time

            # ========== PHASE 1: simulate current trajectory, collect snapshots ==========
            traj_manager = NodeAlignedTrajectory(trajectory_steps=trajectory_steps, segment_duration=segment_duration)
            traj_manager.reset(current_state)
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
                for k, v in phys_step_components.items():
                    episode_components[k] = episode_components.get(k, 0.0) + v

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
                num_samples = 5
                flat_snapshots = []
                noisy_states = []
                for snap in snapshots:
                    for _ in range(num_samples):
                        flat_snapshots.append(snap)
                        noisy_states.append(add_observation_noise(snap["state"]))
                
                batch_noisy_states = np.array(noisy_states)
                batch_actions, batch_log_probs, batch_raw_actions = agent.select_action_batch(batch_noisy_states, evaluate=False)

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
                    
                    noisy_snap_state = batch_noisy_states[idx]
                    snap_action = batch_actions[idx]
                    snap_raw_action = batch_raw_actions[idx]
                    snap_log_prob = batch_log_probs[idx]
                    snap_waypoints = tasks[idx][0]

                    noisy_final_state = add_observation_noise(final_state)
                    
                    # Store rollout transition in PPO Buffer
                    buffer.push(
                        noisy_snap_state, snap_action, snap_raw_action,
                        snap_log_prob, cumulative_reward, noisy_final_state, eval_done,
                    )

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

            current_state    = chosen["snapshot"]["state"].copy()
            current_waypoints = chosen["waypoints"].copy()
            sim_time = chosen["snapshot"]["sim_time"] + trajectory_steps * segment_duration

            time_advanced = sim_time - prev_sim_time
            pbar.update(time_advanced)
            pbar.set_postfix({
                "reward": f"{episode_reward:.2f}",
                "buffer": len(buffer)
            })

            # ========== PHASE 4: train from PPO buffer when buffer threshold reached ==========
            if len(buffer) >= update_threshold:
                print(f"\n[Training] Triggering PPO Update on {len(buffer)} transitions...")
                metrics = agent.update(buffer, batch_size=batch_size, K_epochs=10)
                buffer.clear()
                train_metrics.append(metrics)
                print(
                    f"[Training] PPO Update metrics -> Actor Loss: {metrics['actor_loss']:.4f} | "
                    f"Critic Loss: {metrics['critic_loss']:.4f} | Entropy: {metrics['entropy']:.4f}"
                )

        pbar.close()

        # ======================== EPISODE COMPLETE ========================
        print(
            f"Episode {episode:03d} | "
            f"Reward: {episode_reward:.4f} | "
            f"Sim Time: {sim_time:.2f}s | "
            f"Buffer Transitions: {len(buffer)}"
        )

        if len(episode_components_history) > 0:
            print("-" * 65)
            print(f"Reward Component Breakdown for Episode {episode:03d}:")
            print(f"{'Component':<15} | {'Accumulated':<12} | {'Max Segment':<12} | {'Mean Segment':<12}")
            print("-" * 65)
            keys = [
                "approach", "jaw_closed", "grasp", "upright", "align",
                "cube_xy", "cube_roll", "lift", "force", "time", "success"
            ]
            for k in keys:
                vals = [comp[k] for comp in episode_components_history]
                accumulated = sum(vals)
                max_val = max(vals)
                mean_val = np.mean(vals)
                print(f"{k:<15} | {accumulated:>12.4f} | {max_val:>12.4f} | {mean_val:>12.4f}")
            print("-" * 65)
            totals = [sum(comp[k] for k in keys) for comp in episode_components_history]
            print(f"{'TOTAL':<15} | {sum(totals):>12.4f} | {max(totals):>12.4f} | {np.mean(totals):>12.4f}")
            print("-" * 65)

        if (episode + 1) % 5 == 0:
            torch.save(
                agent.actor.state_dict(),
                os.path.join(checkpoint_dir, f"ppo_actor_{episode + 1:03d}.pth"),
            )
            torch.save(
                agent.critic.state_dict(),
                os.path.join(checkpoint_dir, f"ppo_critic_{episode + 1:03d}.pth"),
            )
            print(f"[Checkpoint] Saved PPO checkpoints at episode {episode + 1}")

    print("[Training] Shutting down simulation pool...")
    pool.close()
    pool.join()
    print("[Training] Pool shut down complete.")

if __name__ == "__main__":
    main_training_loop()
