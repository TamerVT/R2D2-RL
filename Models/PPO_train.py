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
MAX_GRIPPER_DELTA     = 0.4     # jaw position units per waypoint delta

REWARD_SCALE = 0.05  # Applied at collection time, not inside GAE

def add_observation_noise(state, pos_noise_std=0.001, rot_noise_std=0.002):
    """Synthetic noise simulating visual-head prediction errors."""
    noisy = state.copy()
    if len(state) == 13:
        # Backward compatibility for 13D state
        noisy[6:9] += np.random.normal(0, pos_noise_std, size=3)
        noisy[9:12] += np.random.normal(0, rot_noise_std, size=3)
    else:
        # For 7D relative state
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
    base_rel = base_state[6:] if len(base_state) == 13 else base_state
    cumulative = np.cumsum(scaled_deltas, axis=0)
    waypoints = (base_rel + cumulative).astype(np.float32)
    waypoints[:, 6] = np.clip(waypoints[:, 6], 0.0, 1.74533)
    return waypoints

def reconstruct_13d_state(snap_state_7d, cube_xyz, cube_quat):
    """Reconstruct 13-D state from 7-D snapshot state and absolute cube pose."""
    rel_xyz = snap_state_7d[:3]
    rel_euler = snap_state_7d[3:6]
    jaw_pos = snap_state_7d[6]
    
    eef_xyz = cube_xyz - rel_xyz
    
    r_cube = R.from_quat(cube_quat)
    r_rel = R.from_euler("xyz", rel_euler)
    r_eef = r_cube * r_rel.inv()
    eef_euler = r_eef.as_euler("xyz")
    
    return np.concatenate([eef_xyz, eef_euler, rel_xyz, rel_euler, [jaw_pos]])

def get_geometric_state(env, site_id, cube_body_id, jaw_qpos_adr, aligner):
    """Compiles a 7-D relative state: [rel_xyz_local(3), rel_euler_local(3), jaw_pos(1)]."""
    mujoco.mj_forward(env.model, env.data)
    cube_xyz = env.data.xpos[cube_body_id].copy()
    cube_quat_scipy = R.from_matrix(
        env.data.xmat[cube_body_id].reshape(3, 3)
    ).as_quat()

    eef_xyz = env.data.site_xpos[site_id].copy()
    mj_quat = np.zeros(4)
    mujoco.mju_mat2Quat(mj_quat, env.data.site_xmat[site_id].flatten())
    eef_quat_scipy = np.array([mj_quat[1], mj_quat[2], mj_quat[3], mj_quat[0]])

    # Coordinate transformation: Rotate world translation error into eef-local frame
    rel_xyz_world = cube_xyz - eef_xyz
    rel_xyz = R.from_quat(eef_quat_scipy).inv().apply(rel_xyz_world)

    aligned_cube_quat = aligner.get_closest_symmetry(cube_quat_scipy, eef_quat_scipy)
    rel_rotation = R.from_quat(eef_quat_scipy).inv() * R.from_quat(aligned_cube_quat)
    rel_euler = rel_rotation.as_euler("xyz")

    current_jaw_pos = env.data.qpos[jaw_qpos_adr]
    state = np.concatenate([rel_xyz, rel_euler, [current_jaw_pos]])
    return state, cube_xyz, cube_quat_scipy, eef_xyz, eef_quat_scipy, aligned_cube_quat

def simulate_trajectory_segment(env, traj_manager, site_id, site_name,
                                dt, steps_per_segment, cube_body_id, aligner=None):
    """Advance the simulation through one trajectory segment (0.2 s)."""
    cube_xyz_ref = env.data.xpos[cube_body_id].copy()
    cube_quat_ref = R.from_matrix(env.data.xmat[cube_body_id].reshape(3, 3)).as_quat()

    if aligner is not None:
        mj_quat = np.zeros(4)
        mujoco.mju_mat2Quat(mj_quat, env.data.site_xmat[site_id].flatten())
        eef_quat_scipy = np.array([mj_quat[1], mj_quat[2], mj_quat[3], mj_quat[0]])
        aligned_cube_quat_ref = aligner.get_closest_symmetry(cube_quat_ref, eef_quat_scipy)
    else:
        aligned_cube_quat_ref = cube_quat_ref

    for _ in range(steps_per_segment):
        target = traj_manager.step(dt)
        rel_rotation = R.from_euler("xyz", target[3:6])
        target_quat = (R.from_quat(aligned_cube_quat_ref) * rel_rotation.inv()).as_quat()
        # Rotate the local target delta back to world space using the target eef orientation
        target_xyz = cube_xyz_ref - R.from_quat(target_quat).apply(target[:3])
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

    def get_tensors(self, critic, gamma, num_workers=8):
        states_t = torch.FloatTensor(np.array(self.states)).to(device)
        actions_t = torch.FloatTensor(np.array(self.actions)).to(device)
        raw_actions_t = torch.FloatTensor(np.array(self.raw_actions)).to(device)
        log_probs_t = torch.FloatTensor(np.array(self.log_probs)).to(device)
        rewards_t = torch.FloatTensor(np.array(self.rewards)).unsqueeze(1).to(device)
        next_states_t = torch.FloatTensor(np.array(self.next_states)).to(device)
        dones_t = torch.FloatTensor(np.array(self.dones)).unsqueeze(1).to(device)

        with torch.no_grad():
            values_t = critic(states_t)
            next_values_t = critic(next_states_t)
            
            # Generalized Advantage Estimation (GAE)
            lam = 0.95
            total_transitions = states_t.size(0)
            
            # Since workers are interleaved (W0_S0, W1_S0, ..., W7_S0, W0_S1, ...),
            # we reshape to (S, num_workers, 1) to compute GAE per worker trajectory.
            S = total_transitions // num_workers
            
            rewards_reshaped = rewards_t.view(S, num_workers, 1)
            dones_reshaped = dones_t.view(S, num_workers, 1)
            values_reshaped = values_t.view(S, num_workers, 1)
            next_values_reshaped = next_values_t.view(S, num_workers, 1)
            
            # delta_t = r_t + gamma * V_{t+1} * (1 - done_t) - V_t
            delta = rewards_reshaped + gamma * next_values_reshaped * (1.0 - dones_reshaped) - values_reshaped
            
            advantage_reshaped = torch.zeros_like(delta)
            gae = torch.zeros(num_workers, 1).to(device)
            for t in reversed(range(S)):
                mask = 1.0 - dones_reshaped[t]
                gae = delta[t] + gamma * lam * mask * gae
                advantage_reshaped[t] = gae
                
            # Flatten back to (total_transitions, 1)
            advantage = advantage_reshaped.view(total_transitions, 1)
            
            # Target return is unnormalized advantage + value
            returns_t = advantage + values_t
            
            # Normalize advantages for the actor policy gradient loss
            advantages_t = (advantage - advantage.mean()) / (advantage.std() + 1e-8)

        return states_t, actions_t, raw_actions_t, log_probs_t, returns_t, advantages_t, values_t


class PPOAgent:
    def __init__(self, state_dim=7, action_dim=21, lr=None, lr_actor=1e-4, lr_critic=3e-4, gamma=0.97, clip_eps=0.2, c_val=0.5, c_ent=0.01, target_kl=0.015):
        self.gamma = gamma
        self.clip_eps = clip_eps
        self.c_val = c_val
        self.c_ent = c_ent
        if lr is not None:
            lr_critic = lr
            lr_actor = lr / 10.0
        self.actor_lr = lr_actor
        self.critic_lr = lr_critic
        self.target_kl = target_kl

        self.actor = PPOActor(state_dim, action_dim).to(device)
        self.critic = PPOCritic(state_dim).to(device)

        self.actor_opt = optim.Adam(self.actor.parameters(), lr=self.actor_lr)
        self.critic_opt = optim.Adam(self.critic.parameters(), lr=self.critic_lr, weight_decay=1e-4)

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

    def compute_kl_mean(self, old_mu_batch, old_std_batch, mu_batch, std_batch):
        kl_per_dim = (torch.log(std_batch / old_std_batch)
                      + (old_std_batch.pow(2.0) + (old_mu_batch - mu_batch).pow(2.0)) / (2.0 * std_batch.pow(2.0))
                      - 0.5)
        kl_per_sample = kl_per_dim.sum(dim=-1)
        return kl_per_sample.mean()

    def adjust_learning_rate(self, kl, current_lr, min_lr=1e-5, max_lr=1e-3):
        new_lr = current_lr
        if kl > self.target_kl * 2.0:
            new_lr = max(current_lr / 1.5, min_lr)
        elif kl < self.target_kl / 1.5 and kl > 0:
            new_lr = min(current_lr * 1.5, max_lr)
        return new_lr

    def update(self, buffer, batch_size=256, K_epochs=10, num_workers=8):
        states, actions, raw_actions, old_log_probs, returns, advantages, old_values = buffer.get_tensors(self.critic, self.gamma, num_workers=num_workers)
        
        actor_losses = []
        critic_losses = []
        entropies = []
        
        dataset_size = states.size(0)

        # Pre-compute old policy distributions (before updates) to compute KL divergence correctly
        with torch.no_grad():
            old_mu, old_std = self.actor(states)
        
        for epoch in range(K_epochs):
            # Check KL divergence at the beginning of subsequent epochs
            if epoch > 0:
                with torch.no_grad():
                    new_mu, new_std = self.actor(states)
                    kl = self.compute_kl_mean(old_mu, old_std, new_mu, new_std).item()
                if kl > self.target_kl * 1.5:
                    print(f"[PPO Update] Early stopping at epoch {epoch} due to KL {kl:.4f} > {self.target_kl * 1.5:.4f}")
                    break

            indices = torch.randperm(dataset_size)
            for start_idx in range(0, dataset_size, batch_size):
                end_idx = min(start_idx + batch_size, dataset_size)
                batch_idx = indices[start_idx:end_idx]
                
                b_states = states[batch_idx]
                b_raw_actions = raw_actions[batch_idx]
                b_old_log_probs = old_log_probs[batch_idx]
                b_returns = returns[batch_idx]
                b_advantages = advantages[batch_idx]
                b_old_values = old_values[batch_idx]
                
                new_log_probs, entropy = self.actor.evaluate_actions(b_states, b_raw_actions)
                
                ratios = torch.exp(new_log_probs - b_old_log_probs)
                
                # Clipped Policy Gradient Objective
                surr1 = ratios * b_advantages
                surr2 = torch.clamp(ratios, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * b_advantages
                policy_loss = -torch.min(surr1, surr2).mean()
                
                # Value loss (simple MSE — no clipping, which throttles learning from scratch)
                values = self.critic(b_states)
                value_loss = (values - b_returns).pow(2).mean()
                
                # Joint Loss
                loss = policy_loss + self.c_val * value_loss - self.c_ent * entropy.mean()
                
                # Gradient update step
                self.actor_opt.zero_grad()
                self.critic_opt.zero_grad()
                loss.backward()
                
                # Gradient clipping
                nn.utils.clip_grad_norm_(self.actor.parameters(), max_norm=1.0)
                nn.utils.clip_grad_norm_(self.critic.parameters(), max_norm=1.0)

                self.actor_opt.step()
                self.critic_opt.step()
                
                actor_losses.append(policy_loss.item())
                critic_losses.append(value_loss.item())
                entropies.append(entropy.mean().item())
                
        # Adaptive Learning Rate adjustment based on KL divergence of the final updated policy (once per update step)
        with torch.no_grad():
            new_mu, new_std = self.actor(states)
            final_kl = self.compute_kl_mean(old_mu, old_std, new_mu, new_std).item()
            self.actor_lr = self.adjust_learning_rate(final_kl, self.actor_lr, min_lr=1e-5, max_lr=3e-4)
            for param_group in self.actor_opt.param_groups:
                param_group["lr"] = self.actor_lr

        return {
            "actor_loss": np.mean(actor_losses),
            "critic_loss": np.mean(critic_losses),
            "entropy": np.mean(entropies),
            "kl": final_kl,
            "lr": self.actor_lr
        }


def worker_process_fn(worker_id, action_queue, result_queue):
    """Dedicated worker process. Owns one environment and runs forever
    until it receives None on the action_queue.
    
    Args:
        worker_id: int — unique ID for this worker (0..num_workers-1)
        action_queue: multiprocessing.Queue — receives np.ndarray actions (21,) or None to shutdown
        result_queue: multiprocessing.Queue — sends back (state, reward, done, next_state, success, ep_history) tuples
    """
    from env.Environment import Environment, NodeAlignedTrajectory
    from PPO_networks import SymmetricCubeAligner
    import mujoco
    import numpy as np
    from scipy.spatial.transform import Rotation as R

    env = Environment(render_scene=False, render_roboteye=False)
    aligner = SymmetricCubeAligner()
    site_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_SITE, "robotgripper")
    jaw_qpos_adr = env.model.joint("robot6").qposadr[0]

    wstate = None  # will be set on reset

    def do_reset():
        """Resets the environment and returns the initial 7D state. Sets wstate."""
        nonlocal wstate
        while True:
            try:
                env.reset_scene(randomize=["lights", "cubes"])
                color = np.random.choice(env.colors)
                cube_body_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, color + "_cube_body")
                env.find_xy(color)

                env.robot_set(env.after_scan, -1)
                env.simulate_scene(env.after_scan, -1, num_cycles=1)
                env.setclose_to_cube(radius=0.03, gripper_action=1.74533)

                state, cube_init_pos, cube_init_quat, eef_xyz, eef_quat, _ = get_geometric_state(
                    env, site_id, cube_body_id, jaw_qpos_adr, aligner
                )
                break
            except Exception:
                continue

        init_rot_matrix = R.from_quat(eef_quat).as_matrix()
        init_neg_z = init_rot_matrix @ np.array([0, 0, -1])
        init_pos_y = init_rot_matrix @ np.array([0, 1, 0])
        init_jaw_axis = init_rot_matrix @ np.array([0, 0, 1])
        init_y_axis = init_rot_matrix @ np.array([0, 1, 0])

        init_fingertip_offset = (init_jaw_axis * 0.03) - (init_y_axis * 0.01)
        fixed_target_grasp_pos = cube_init_pos - init_fingertip_offset
        init_curve_p1 = eef_xyz + (init_neg_z * 0.01) + (init_pos_y * 0.01)

        wstate = {
            "sim_time": 0.0,
            "cube_init_pos": cube_init_pos,
            "cube_init_quat": cube_init_quat,
            "init_eef_pos": eef_xyz.copy(),
            "init_curve_p1": init_curve_p1,
            "fixed_target_grasp_pos": fixed_target_grasp_pos,
            "cube_body_id": cube_body_id,
            "color": color,
            "episode_components": {
                "approach": [], "jaw_closed": [], "grasp": [], "upright": [],
                "align": [], "cube_xy": [], "cube_roll": [], "lift": [],
                "force": [], "time": [], "success": [],
            },
        }
        return state

    # Initial reset
    current_state = do_reset()
    # Send back the initial state (reward=0, done=False, as a handshake)
    result_queue.put((current_state, 0.0, False, current_state, 0.0, None))

    # Main loop: wait for actions, execute, send results
    while True:
        action = action_queue.get()
        if action is None:
            break  # shutdown signal

        trajectory_steps = 3
        segment_duration = 0.5
        dt = 0.04
        steps_per_segment = int(round(segment_duration / dt))
        site_name = "robotgripper"

        current_state_obs, _, _, _, _, _ = get_geometric_state(
            env, site_id, wstate["cube_body_id"], jaw_qpos_adr, aligner
        )

        scaled_deltas = scale_trajectory_action(action)
        current_waypoints = decode_trajectory_waypoints(current_state_obs, scaled_deltas)

        traj_manager = NodeAlignedTrajectory(trajectory_steps=trajectory_steps, segment_duration=segment_duration)
        traj_manager.reset(current_state_obs)
        traj_manager.current_waypoints = current_waypoints.copy()
        traj_manager._fit_next_regular_segment()

        ik_failed = False
        cumulative_reward = 0.0
        episode_done = False

        for node_idx in range(trajectory_steps):
            ik_failed = simulate_trajectory_segment(
                env, traj_manager, site_id, site_name, dt, steps_per_segment, wstate["cube_body_id"], aligner
            )
            if ik_failed:
                break

            phys_state, phys_cube_pos, phys_cube_quat, phys_eef_xyz, phys_eef_quat, phys_aligned = get_geometric_state(
                env, site_id, wstate["cube_body_id"], jaw_qpos_adr, aligner
            )
            wstate["sim_time"] += segment_duration

            step_reward, step_components = compute_environment_aware_reward(
                env, phys_cube_pos, phys_cube_quat,
                phys_eef_xyz, phys_eef_quat,
                wstate["init_eef_pos"], wstate["init_curve_p1"], phys_state[-1],
                wstate["cube_init_pos"], wstate["cube_init_quat"],
                phys_aligned, wstate["sim_time"], wstate["fixed_target_grasp_pos"]
            )
            cumulative_reward += step_reward
            for k, v in step_components.items():
                wstate["episode_components"][k].append(v)

            if phys_cube_pos[2] - wstate["cube_init_pos"][2] > 0.05:
                episode_done = True
                break

        if wstate["sim_time"] >= 32.0 or ik_failed:
            episode_done = True

        final_state, final_cube_pos, _, _, _, _ = get_geometric_state(
            env, site_id, wstate["cube_body_id"], jaw_qpos_adr, aligner
        )
        success = float(final_cube_pos[2] - wstate["cube_init_pos"][2] > 0.05)

        if episode_done:
            ep_history = wstate["episode_components"].copy()
            next_state = do_reset()
        else:
            ep_history = None
            next_state = final_state

        result_queue.put((current_state_obs, cumulative_reward * REWARD_SCALE, episode_done, next_state, success, ep_history))


# =============================================================================
# VALIDATION/EVALUATION LOOP
# =============================================================================
def run_validation(agent, env, site_id, jaw_qpos_adr, aligner, num_episodes=5):
    """Evaluates the agent's current policy on validation episodes sequentially (no branching)."""
    print(f"\n[Validation] Running {num_episodes} validation episodes...")
    val_rewards = []
    successes = 0
    
    site_name = "robotgripper"
    trajectory_steps = 3
    segment_duration = 0.5
    dt = 0.04
    steps_per_segment = int(round(segment_duration / dt))
    time_limit = 32.0
    
    for ep in range(num_episodes):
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

        sim_time = 0.0
        episode_done = False
        episode_reward = 0.0

        while sim_time < time_limit and not episode_done:
            # Deterministic action selection from policy
            action, _, _ = agent.select_action(current_state, evaluate=True)
            scaled_deltas = scale_trajectory_action(action)
            current_waypoints = decode_trajectory_waypoints(current_state, scaled_deltas)

            traj_manager = NodeAlignedTrajectory(trajectory_steps=trajectory_steps, segment_duration=segment_duration)
            traj_manager.reset(current_state)
            traj_manager.current_waypoints = current_waypoints.copy()
            traj_manager._fit_next_regular_segment()

            ik_failed = False
            for node_idx in range(trajectory_steps):
                ik_failed = simulate_trajectory_segment(
                    env, traj_manager, site_id, site_name, dt, steps_per_segment, cube_body_id, aligner
                )
                if ik_failed:
                    break

                phys_state, phys_cube_pos, phys_cube_quat, phys_eef_xyz, phys_eef_quat, phys_aligned = get_geometric_state(
                    env, site_id, cube_body_id, jaw_qpos_adr, aligner
                )
                sim_time += segment_duration
                
                if phys_cube_pos[2] - cube_init_pos[2] > 0.05:
                    episode_done = True
                    break

                phys_step_reward, _ = compute_environment_aware_reward(
                    env, phys_cube_pos, phys_cube_quat,
                    phys_eef_xyz, phys_eef_quat,
                    init_eef_pos, init_curve_p1, phys_state[-1],
                    cube_init_pos, cube_init_quat,
                    phys_aligned, sim_time, fixed_target_grasp_pos,
                )
                episode_reward += phys_step_reward * REWARD_SCALE

            if ik_failed:
                break
                
            current_state, final_cube_pos, _, _, _, _ = get_geometric_state(
                env, site_id, cube_body_id, jaw_qpos_adr, aligner
            )

        if final_cube_pos[2] - cube_init_pos[2] > 0.05:
            successes += 1
        val_rewards.append(episode_reward)

    mean_reward = np.mean(val_rewards) if val_rewards else -float('inf')
    success_rate = successes / num_episodes if num_episodes > 0 else 0.0
    print(f"[Validation] Results -> Success Rate: {success_rate*100:.1f}% | Mean Reward: {mean_reward:.4f}")
    return mean_reward, success_rate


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
    update_threshold = 2048
    best_success_rate = 0.0
    best_val_reward = -float('inf')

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
                    agent.critic.load_state_dict(torch.load(critic_path, map_location=device))
                    start_episode = ep
                    print(f"[Training] Resumed training from episode {start_episode} using PPO checkpoint {filepath}")
                    break
                except Exception as e:
                    print(f"[Training] Mismatch or error loading {filepath}: {e}")
                    continue

    total_episodes = 15000
    batch_size = 256
    time_limit = 32.0              # seconds of simulated time per episode

    trajectory_steps = 3
    segment_duration = 0.5         # seconds per trajectory segment
    dt = 0.04                      # policy timestep (25 Hz)
    steps_per_segment = int(round(segment_duration / dt))   # 12 steps (0.48 seconds total per segment)

    print("[Training] Launching PPO trajectory planner training loop...")

    # Initialize persistent CPU simulation pool
    num_workers = 8
    print(f"[Training] Initializing {num_workers} dedicated worker processes...")
    action_queues = [multiprocessing.Queue() for _ in range(num_workers)]
    result_queues = [multiprocessing.Queue() for _ in range(num_workers)]
    workers = []
    for i in range(num_workers):
        p = multiprocessing.Process(target=worker_process_fn, args=(i, action_queues[i], result_queues[i]))
        p.start()
        workers.append(p)

    # Collect initial states from each worker's handshake message
    print("[Training] Waiting for worker environments to initialize...")
    current_states = []
    for i in range(num_workers):
        init_state, _, _, _, _, _ = result_queues[i].get()
        current_states.append(init_state)
    current_states = np.array(current_states)

    # Episode metrics tracking across workers
    episode_rewards = np.zeros(num_workers)
    total_episodes_finished = 0
    total_successes = 0

    moving_rewards = []
    moving_success_rates = []

    # One update requires update_threshold transitions in total.
    # Each step collects num_workers transitions.
    steps_per_update = update_threshold // num_workers

    print(f"[Training] Starting training loop from iteration {start_episode}. Steps per update: {steps_per_update}")

    for iteration in range(start_episode, total_episodes):
        # Collect transitions from parallel rollouts
        iteration_episodes = []
        # Initialize noisy_states at the start of iteration rollouts
        noisy_states = np.array([add_observation_noise(s) for s in current_states])
        for step in tqdm(range(steps_per_update), desc=f"Iteration {iteration:03d} Rollouts", leave=False):
            # 1. Select action batch from policy (using noisy states for exploration)
            batch_actions, batch_log_probs, batch_raw_actions = agent.select_action_batch(noisy_states, evaluate=False)

            # Dispatch actions to dedicated worker processes
            for i in range(num_workers):
                action_queues[i].put(batch_actions[i])

            # Collect results (blocks until each worker finishes its step)
            results = [result_queues[i].get() for i in range(num_workers)]

            # 3. Store transitions in buffer and track rewards
            next_states = []
            noisy_next_states = []
            for i in range(num_workers):
                state_i, reward_i, done_i, next_state_i, success_i, ep_history_i = results[i]
                
                noisy_next_state_i = add_observation_noise(next_state_i)
                noisy_next_states.append(noisy_next_state_i)

                buffer.push(
                    noisy_states[i], batch_actions[i], batch_raw_actions[i],
                    batch_log_probs[i], reward_i, noisy_next_state_i, done_i
                )

                episode_rewards[i] += reward_i
                next_states.append(next_state_i)

                if done_i:
                    total_episodes_finished += 1
                    total_successes += success_i
                    moving_rewards.append(episode_rewards[i])
                    moving_success_rates.append(success_i)
                    if len(moving_rewards) > 100:
                        moving_rewards.pop(0)
                        moving_success_rates.pop(0)
                    
                    if ep_history_i is not None:
                        iteration_episodes.append(ep_history_i)
                    
                    episode_rewards[i] = 0.0

            current_states = np.array(next_states)
            noisy_states = np.array(noisy_next_states)

        # Print the aggregated reward component breakdown table for this iteration
        if iteration_episodes:
            print("-" * 65)
            print(f"Aggregated Reward Component Breakdown for Iteration {iteration} ({len(iteration_episodes)} episodes finished):")
            print(f"{'Component':<15} | {'Accumulated':<12} | {'Max Segment':<12} | {'Mean Segment':<12}")
            print("-" * 65)
            keys = [
                "approach", "jaw_closed", "grasp", "upright", "align",
                "cube_xy", "cube_roll", "lift", "force", "time", "success"
            ]
            
            accumulated_sums = {k: [] for k in keys}
            max_vals = {k: [] for k in keys}
            mean_vals = {k: [] for k in keys}
            total_accumulated = []
            total_max = []
            total_mean = []
            
            for ep_hist in iteration_episodes:
                num_steps = len(ep_hist["approach"])
                ep_totals = [sum(ep_hist[k][j] for k in keys) for j in range(num_steps)]
                total_accumulated.append(sum(ep_totals))
                total_max.append(max(ep_totals) if ep_totals else 0.0)
                total_mean.append(np.mean(ep_totals) if ep_totals else 0.0)
                
                for k in keys:
                    vals = ep_hist[k]
                    accumulated_sums[k].append(sum(vals))
                    max_vals[k].append(max(vals) if vals else 0.0)
                    mean_vals[k].append(np.mean(vals) if vals else 0.0)
            
            for k in keys:
                mean_accumulated = np.mean(accumulated_sums[k])
                mean_max = np.mean(max_vals[k])
                mean_mean = np.mean(mean_vals[k])
                print(f"{k:<15} | {mean_accumulated:>12.4f} | {mean_max:>12.4f} | {mean_mean:>12.4f}")
            print("-" * 65)
            print(f"{'TOTAL':<15} | {np.mean(total_accumulated):>12.4f} | {np.mean(total_max):>12.4f} | {np.mean(total_mean):>12.4f}")
            print("-" * 65)

        # 4. Trigger PPO update
        print(f"\n[Training] Triggering PPO Update on {len(buffer)} transitions...")
        metrics = agent.update(buffer, batch_size=batch_size, K_epochs=10, num_workers=num_workers)
        buffer.clear()

        # Log training metrics
        mean_rew = np.mean(moving_rewards) if moving_rewards else 0.0
        mean_succ = np.mean(moving_success_rates) if moving_success_rates else 0.0
        print(
            f"Iteration {iteration:03d} | Finished Episodes: {total_episodes_finished} | "
            f"Moving Mean Reward: {mean_rew:.2f} | Moving Success Rate: {mean_succ*100:.1f}%"
        )
        print(
            f"[Training] PPO Update metrics -> Actor Loss: {metrics['actor_loss']:.4f} | "
            f"Critic Loss: {metrics['critic_loss']:.4f} | Entropy: {metrics['entropy']:.4f} | "
            f"KL: {metrics['kl']:.4f} | LR: {metrics['lr']:.2e}"
        )

        # Fallback periodic checkpoints (every 10 iterations)
        if (iteration + 1) % 10 == 0:
            torch.save(
                agent.actor.state_dict(),
                os.path.join(checkpoint_dir, f"ppo_actor_{iteration + 1:03d}.pth"),
            )
            torch.save(
                agent.critic.state_dict(),
                os.path.join(checkpoint_dir, f"ppo_critic_{iteration + 1:03d}.pth"),
            )
            print(f"[Checkpoint] Saved PPO checkpoints at iteration {iteration + 1}")

        # Validation-based checkpoint saving (every 10 iterations)
        if (iteration + 1) % 10 == 0:
            val_reward, val_success = run_validation(
                agent, env, site_id, jaw_qpos_adr, aligner, num_episodes=5
            )
            if val_success > best_success_rate or (val_success == best_success_rate and val_reward > best_val_reward):
                best_success_rate = val_success
                best_val_reward = val_reward
                torch.save(
                    agent.actor.state_dict(),
                    os.path.join(checkpoint_dir, "ppo_actor_best.pth"),
                )
                torch.save(
                    agent.critic.state_dict(),
                    os.path.join(checkpoint_dir, "ppo_critic_best.pth"),
                )
                print(f"[Checkpoint] New BEST model saved! Success rate: {best_success_rate*100:.1f}%, Mean Reward: {best_val_reward:.4f}")

    print("[Training] Shutting down worker processes...")
    for q in action_queues:
        q.put(None)  # shutdown signal
    for p in workers:
        p.join(timeout=10.0)
        if p.is_alive():
            p.terminate()
    print("[Training] All workers shut down.")

if __name__ == "__main__":
    main_training_loop()
