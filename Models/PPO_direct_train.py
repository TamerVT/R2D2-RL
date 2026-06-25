# -*- coding: utf-8 -*-
"""
PPO Direct Action Training Pipeline.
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
import cv2
from collections import deque

from env.Environment import Environment
from PPO_networks import PPOActor, PPOCritic
from reward_direct import compute_reward, get_closest_symmetry, get_local_target_error

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =============================================================================
# CONSTANTS & PHYSICAL DELTAS
# =============================================================================
MAX_TRANSLATION_DELTA = 0.005 # 5 mm per step
MAX_ROTATION_DELTA = 0.05     # 0.05 rad (~2.9 degrees) per step
NUM_SIM_CYCLES = 5            # 5 cycles * 0.04s = 0.2s of physics simulation

# =============================================================================
# OBSERVATION & STATE PROCESSING HELPERS
# =============================================================================
def add_observation_noise(state, pos_noise_std=0.001, rot_noise_std=0.002):
    """Synthetic noise simulating visual-head prediction errors."""
    noisy = state.copy()
    noisy[:3] += np.random.normal(0, pos_noise_std, size=3)
    noisy[3:6] += np.random.normal(0, rot_noise_std, size=3)
    return noisy

def get_geometric_state(env, site_id, cube_body_id, jaw_qpos_adr):
    """Compiles a 7-D relative state in local end-effector coordinates using reward helper functions."""
    mujoco.mj_forward(env.model, env.data)
    cube_xyz = env.data.xpos[cube_body_id].copy()
    cube_quat_scipy = R.from_matrix(
        env.data.xmat[cube_body_id].reshape(3, 3)
    ).as_quat()

    eef_xyz = env.data.site_xpos[site_id].copy()
    mj_quat = np.zeros(4)
    mujoco.mju_mat2Quat(mj_quat, env.data.site_xmat[site_id].flatten())
    eef_quat_scipy = np.array([mj_quat[1], mj_quat[2], mj_quat[3], mj_quat[0]])

    # Align the cube reference frame using the vectorized get_closest_symmetry
    aligned_cube_quat = get_closest_symmetry(cube_quat_scipy, eef_quat_scipy)
    
    # Calculate local target errors in the EE frame
    delta_pos_ee, delta_rotvec_ee = get_local_target_error(
        cube_xyz, aligned_cube_quat, eef_xyz, eef_quat_scipy, half_side=0.01
    )

    current_jaw_pos = env.data.qpos[jaw_qpos_adr]
    state = np.concatenate([delta_pos_ee, delta_rotvec_ee, [current_jaw_pos]])
    return state, cube_xyz, cube_quat_scipy, eef_xyz, eef_quat_scipy, aligned_cube_quat

def execute_action(env, action_7d, eef_xyz, eef_quat, site_name):
    """Convert 7-D local network action to world-frame IK target and simulate 0.2s of physics."""
    # 1. Scale action to physical deltas in local frame
    delta_xyz = action_7d[:3] * MAX_TRANSLATION_DELTA
    delta_rotvec = action_7d[3:6] * MAX_ROTATION_DELTA
    gripper_target = (action_7d[6] + 1.0) / 2.0 * 1.91986 - 0.17453

    # 2. Compute target pose in world frame by projecting local deltas
    current_rot = R.from_quat(eef_quat)
    
    # Rotate local translation delta to world coordinates and add to EE position
    delta_xyz_world = current_rot.apply(delta_xyz)
    target_xyz = eef_xyz + delta_xyz_world
    
    # Apply local rotation delta (intrinsic rotation)
    delta_rot = R.from_rotvec(delta_rotvec)
    target_quat = (current_rot * delta_rot).as_quat()

    target_pose = np.concatenate([target_xyz, target_quat])

    # 3. Solve IK (returns 5 joint angles)
    target_joints, residual = env.ik_solver_6dof(target_pose, site_name=site_name, tol=0.0001)

    # 4. Simulate 5 PID cycles (5 * 0.04s = 0.2s of physics)
    env.simulate_scene(target_joints, gripper_target, num_cycles=NUM_SIM_CYCLES)
    return gripper_target, residual

def init_worker_episode(env, site_id, jaw_qpos_adr):
    """Resets environment and places gripper close to the cube."""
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
                env, site_id, cube_body_id, jaw_qpos_adr
            )
            break
        except Exception:
            continue

    wstate = {
        "sim_time": 0.0,
        "cube_init_pos": cube_init_pos,
        "cube_init_quat": cube_init_quat,
        "cube_body_id": cube_body_id,
        "color": color,
        "episode_components": {
            "approach": [], "jaw_closed": [], "grasp": [], "upright": [],
            "align": [], "cube_xy": [], "cube_roll": [], "lift": [],
            "force": [], "time": [], "success": [], "action_penalty": [],
        },
    }
    return state, wstate

# =============================================================================
# PPO ROLLOUT BUFFER
# =============================================================================
class PPOBuffer:
    def __init__(self):
        self.clear()

    def push(self, state, action, raw_action, log_prob, reward, next_state, done, timeout=False):
        self.states.append(state)
        self.actions.append(action)
        self.raw_actions.append(raw_action)
        self.log_probs.append(log_prob)
        self.rewards.append(reward)
        self.next_states.append(next_state)
        self.dones.append(done)
        self.timeouts.append(timeout)

    def clear(self):
        self.states = []
        self.actions = []
        self.raw_actions = []
        self.log_probs = []
        self.rewards = []
        self.next_states = []
        self.dones = []
        self.timeouts = []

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
        timeouts_t = torch.FloatTensor(np.array(self.timeouts)).unsqueeze(1).to(device)

        with torch.no_grad():
            values_t = critic(states_t)
            next_values_t = critic(next_states_t)
            
            lam = 0.95
            total_transitions = states_t.size(0)
            S = total_transitions // num_workers
            
            rewards_reshaped = rewards_t.view(S, num_workers, 1)
            dones_reshaped = dones_t.view(S, num_workers, 1)
            timeouts_reshaped = timeouts_t.view(S, num_workers, 1)
            values_reshaped = values_t.view(S, num_workers, 1)
            next_values_reshaped = next_values_t.view(S, num_workers, 1)
            
            # Bootstrap mask: 0 if it's a true termination (done and not timeout), 1 otherwise
            bootstrap_mask = 1.0 - (dones_reshaped * (1.0 - timeouts_reshaped))
            
            delta = rewards_reshaped + gamma * next_values_reshaped * bootstrap_mask - values_reshaped
            
            advantage_reshaped = torch.zeros_like(delta)
            gae = torch.zeros(num_workers, 1).to(device)
            for t in reversed(range(S)):
                mask = bootstrap_mask[t]
                gae = delta[t] + gamma * lam * mask * gae
                advantage_reshaped[t] = gae
                
            advantage = advantage_reshaped.view(total_transitions, 1)
            returns_t = advantage + values_t
            advantages_t = (advantage - advantage.mean()) / (advantage.std() + 1e-8)

        return states_t, actions_t, raw_actions_t, log_probs_t, returns_t, advantages_t, values_t

# =============================================================================
# PPO AGENT
# =============================================================================
class PPOAgent:
    def __init__(self, state_dim=7, action_dim=7, 
                lr_actor=3e-4, lr_critic=1e-3, 
                gamma=0.99, clip_eps=0.2, 
                c_val=0.5, c_ent=0.0001, target_kl=0.02):
        self.gamma = gamma
        self.clip_eps = clip_eps
        self.c_val = c_val
        self.c_ent = c_ent
        self.actor_lr = lr_actor
        self.critic_lr = lr_critic
        self.target_kl = target_kl

        self.actor = PPOActor(state_dim, action_dim).to(device)
        self.critic = PPOCritic(state_dim).to(device)

        self.actor_opt = optim.Adam(self.actor.parameters(), lr=self.actor_lr)
        self.critic_opt = optim.Adam(self.critic.parameters(), lr=self.critic_lr, weight_decay=1e-4)

    def select_action(self, state, evaluate=False):
        """Select single action."""
        state = torch.FloatTensor(state).unsqueeze(0).to(device)
        with torch.no_grad():
            action, log_prob, raw_action = self.actor.sample_action(state, evaluate=evaluate)
            return action.cpu().numpy()[0], log_prob.cpu().numpy()[0], raw_action.cpu().numpy()[0]

    def select_action_batch(self, states, evaluate=False):
        """Batch-query action selection."""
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

    def adjust_learning_rate(self, kl, current_lr, min_lr=1e-6, max_lr=6e-4):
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

        with torch.no_grad():
            old_mu, old_std = self.actor(states)
            
        actor_stopped = False
        
        for epoch in range(K_epochs):
            if not actor_stopped and epoch > 0:
                with torch.no_grad():
                    new_mu, new_std = self.actor(states)
                    kl = self.compute_kl_mean(old_mu, old_std, new_mu, new_std).item()
                if kl > self.target_kl * 1.5:
                    print(f"[PPO Update] Actor early stopping at epoch {epoch} due to KL {kl:.4f} > {self.target_kl * 1.5:.4f}")
                    actor_stopped = True
                    final_kl = kl

            indices = torch.randperm(dataset_size)
            for start_idx in range(0, dataset_size, batch_size):
                end_idx = min(start_idx + batch_size, dataset_size)
                batch_idx = indices[start_idx:end_idx]
                
                b_states = states[batch_idx]
                b_raw_actions = raw_actions[batch_idx]
                b_old_log_probs = old_log_probs[batch_idx]
                b_returns = returns[batch_idx]
                b_advantages = advantages[batch_idx]
                
                values = self.critic(b_states)
                value_loss = (values - b_returns).pow(2).mean()
                
                self.critic_opt.zero_grad()
                value_loss.backward()
                nn.utils.clip_grad_norm_(self.critic.parameters(), max_norm=1.0)
                self.critic_opt.step()
                
                critic_losses.append(value_loss.item())

                if not actor_stopped:
                    new_log_probs, entropy = self.actor.evaluate_actions(b_states, b_raw_actions)
                    
                    ratios = torch.exp(new_log_probs - b_old_log_probs)
                    surr1 = ratios * b_advantages
                    surr2 = torch.clamp(ratios, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * b_advantages
                    
                    policy_loss = -torch.min(surr1, surr2).mean()
                    
                    # We compute total loss just for the actor part now
                    actor_loss_total = policy_loss - self.c_ent * entropy.mean()
                    
                    self.actor_opt.zero_grad()
                    actor_loss_total.backward()
                    nn.utils.clip_grad_norm_(self.actor.parameters(), max_norm=1.0)
                    self.actor_opt.step()
                    
                    actor_losses.append(policy_loss.item())
                    entropies.append(entropy.mean().item())
                
        if not actor_stopped:
            with torch.no_grad():
                new_mu, new_std = self.actor(states)
                final_kl = self.compute_kl_mean(old_mu, old_std, new_mu, new_std).item()

        self.actor_lr = self.adjust_learning_rate(final_kl, self.actor_lr, min_lr=1e-6, max_lr=6e-4)
        for param_group in self.actor_opt.param_groups:
            param_group["lr"] = self.actor_lr

        return {
            "actor_loss": np.mean(actor_losses) if len(actor_losses) > 0 else 0.0,
            "critic_loss": np.mean(critic_losses),
            "entropy": np.mean(entropies) if len(entropies) > 0 else 0.0,
            "kl": final_kl,
            "lr": self.actor_lr,
            "critic_lr": self.critic_lr
        }

# =============================================================================
# WORKER PROCESS FUNCTION
# =============================================================================
def worker_process_fn(worker_id, action_queue, result_queue):
    """Worker process: manages environment, acts on action queue."""
    from env.Environment import Environment
    import mujoco
    import numpy as np
    import cv2
    from collections import deque

    env = Environment(render_scene=False, render_roboteye=False)
    env.make_renderer(width=128, height=128)
    site_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_SITE, "robotgripper")
    jaw_qpos_adr = env.model.joint("robot6").qposadr[0]
    
    image_buffer = deque(maxlen=3)

    state, wstate = init_worker_episode(env, site_id, jaw_qpos_adr)
    
    for _ in range(3):
        try:
            img_bin = env.Cam_preprocessed().astype(np.float32) / 255.0
            image_buffer.append(img_bin)
        except Exception:
            pass

    # Initial handshake
    result_queue.put((state, 0.0, False, state, 0.0, None, None, False, None))

    while True:
        action = action_queue.get()
        if action is None:
            break

        state_obs, cube_pos, cube_quat, eef_xyz, eef_quat, aligned_cube_quat = get_geometric_state(
            env, site_id, wstate["cube_body_id"], jaw_qpos_adr
        )

        ik_failed = False
        old_jaw = state_obs[-1]
        residual = None
        try:
            _, residual = execute_action(env, action, eef_xyz, eef_quat, "robotgripper")
        except (np.linalg.LinAlgError, ValueError):
            ik_failed = True
            residual = {"position_error_m": 0.05, "rotation_error_rad": 0.5}

        next_state_obs, next_cube_pos, next_cube_quat, next_eef_xyz, next_eef_quat, next_aligned = get_geometric_state(
            env, site_id, wstate["cube_body_id"], jaw_qpos_adr
        )

        wstate["sim_time"] += NUM_SIM_CYCLES * 0.02

        reward, components = compute_reward(
            env=env,
            cube_pos=next_cube_pos,
            cube_quat=next_cube_quat,
            eef_pos=next_eef_xyz,
            eef_quat=next_eef_quat,
            jaw_position=next_state_obs[-1],
            cube_init_pos=wstate["cube_init_pos"],
            cube_init_quat=wstate["cube_init_quat"],
            time_elapsed=wstate["sim_time"],
            old_jaw_pos=old_jaw,
            ik_residual=residual
        )

        # Capture next image
        try:
            img_bin = env.Cam_preprocessed().astype(np.float32) / 255.0
            image_buffer.append(img_bin)
        except Exception:
            pass # Fail gracefully if renderer drops a frame
            
        true_target = next_state_obs[:6].copy()
        
        if len(image_buffer) == 3:
            data_tuple = (np.stack(list(image_buffer), axis=0), true_target)
        else:
            data_tuple = None

        z_delta = next_cube_pos[2] - wstate["cube_init_pos"][2]
        success = float(z_delta > 0.05)
        done = (success > 0.5) or (wstate["sim_time"] >= 32.0) or ik_failed
        timeout = (wstate["sim_time"] >= 32.0) and not (success > 0.5)

        for k, v in components.items():
            wstate["episode_components"][k].append(v)

        if done:
            ep_history = wstate["episode_components"].copy()
            reset_state, wstate = init_worker_episode(env, site_id, jaw_qpos_adr)
            for _ in range(3):
                try:
                    img_bin = env.Cam_preprocessed().astype(np.float32) / 255.0
                    image_buffer.append(img_bin)
                except Exception:
                    pass
        else:
            ep_history = None
            reset_state = None

        result_queue.put((state_obs, reward, done, next_state_obs, success, ep_history, reset_state, timeout, data_tuple))

# =============================================================================
# VALIDATION LOOP
# =============================================================================
def run_validation(agent, env, site_id, jaw_qpos_adr, num_episodes=5):
    """Evaluates the agent's current policy on validation episodes sequentially."""
    print(f"\n[Validation] Running {num_episodes} validation episodes...")
    val_rewards = []
    successes = 0
    time_limit = 32.0

    for ep in range(num_episodes):
        try:
            env.reset_scene(randomize=["lights", "cubes"])
            color = np.random.choice(env.colors)
            cube_body_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, color + "_cube_body")
            env.find_xy(color)
            env.robot_set(env.after_scan, -1)
            env.simulate_scene(env.after_scan, -1, num_cycles=1)
            env.setclose_to_cube(radius=0.03, gripper_action=1.74533)
        except Exception:
            continue

        state_obs, cube_init_pos, cube_init_quat, eef_xyz, eef_quat, _ = get_geometric_state(
            env, site_id, cube_body_id, jaw_qpos_adr
        )

        sim_time = 0.0
        episode_done = False
        episode_reward = 0.0

        while sim_time < time_limit and not episode_done:
            action, _, _ = agent.select_action(state_obs, evaluate=True)
            
            old_jaw = state_obs[-1]
            ik_failed = False
            residual = None
            try:
                _, residual = execute_action(env, action, eef_xyz, eef_quat, "robotgripper")
            except (np.linalg.LinAlgError, ValueError):
                ik_failed = True

            state_obs, cube_pos, cube_quat, eef_xyz, eef_quat, aligned_cube_quat = get_geometric_state(
                env, site_id, cube_body_id, jaw_qpos_adr
            )
            sim_time += NUM_SIM_CYCLES * 0.02

            reward, _ = compute_reward(
                env=env,
                cube_pos=cube_pos,
                cube_quat=cube_quat,
                eef_pos=eef_xyz,
                eef_quat=eef_quat,
                old_jaw_pos=old_jaw,
                jaw_position=state_obs[-1],
                cube_init_pos=cube_init_pos,
                cube_init_quat=cube_init_quat,
                time_elapsed=sim_time,
                ik_residual=residual
            )
            episode_reward += reward

            z_delta = cube_pos[2] - cube_init_pos[2]
            if z_delta > 0.05 or ik_failed:
                episode_done = True

        if cube_pos[2] - cube_init_pos[2] > 0.05:
            successes += 1
        val_rewards.append(episode_reward)

    mean_reward = np.mean(val_rewards) if val_rewards else -float('inf')
    success_rate = successes / num_episodes if num_episodes > 0 else 0.0
    print(f"[Validation] Results -> Success Rate: {success_rate*100:.1f}% | Mean Reward: {mean_reward:.4f}")
    return mean_reward, success_rate

# =============================================================================
# STATS LOGGER
# =============================================================================
def print_reward_breakdown(iteration, iteration_episodes):
    """Prints the aggregated reward components table for finished episodes in an iteration."""
    if not iteration_episodes:
        return
    print("-" * 65)
    print(f"Aggregated Reward Component Breakdown for Iteration {iteration} ({len(iteration_episodes)} episodes finished):")
    print(f"{'Component':<15} | {'Accumulated':<12} | {'Max Segment':<12} | {'Mean Segment':<12}")
    print("-" * 65)
    keys = [
        "approach", "jaw_closed", "grasp", "upright", "align",
        "cube_xy", "cube_roll", "lift", "force", "time", "success", "action_penalty"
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

# =============================================================================
# CHECKPOINT & ROLLOUT RUNNERS
# =============================================================================
def load_checkpoint_if_exists(agent, checkpoint_dir, reset_critic=False, reset_entropy=False):
    """Loads latest actor/critic checkpoints and returns the starting episode number."""
    start_episode = 0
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
                    print(f"[Training] Loaded actor checkpoint {filepath}")
                    
                    if reset_critic:
                        print(f"[Training] Soft Restart: Critic weights NOT loaded (critic reset to random initialization).")
                    else:
                        agent.critic.load_state_dict(torch.load(critic_path, map_location=device))
                        print(f"[Training] Loaded critic checkpoint {critic_path}")
                        
                    if reset_entropy is not False:
                        fill_val = reset_entropy if isinstance(reset_entropy, (int, float)) else -0.5
                        agent.actor.log_std.data.fill_(fill_val)
                        print(f"[Training] Soft Restart: Actor log_std reset to {fill_val} (std ~ {np.exp(fill_val):.3f}) for exploration control.")
                        
                    start_episode = ep
                    print(f"[Training] Resumed training from episode {start_episode}")
                    break
                except Exception as e:
                    print(f"[Training] Mismatch or error loading {filepath}: {e}")
                    continue
    return start_episode

def run_rollouts(agent, buffer, num_workers, steps_per_update, action_queues, result_queues, current_states, episode_rewards, moving_rewards, moving_success_rates, iteration_episodes, visual_data_buffer):
    """Runs parallel rollouts for steps_per_update steps, collecting transitions in buffer."""
    noisy_states = np.array([add_observation_noise(s) for s in current_states])
    total_episodes_finished = 0
    total_successes = 0

    for step in tqdm(range(steps_per_update), desc="Rollouts", leave=False):
        batch_actions, batch_log_probs, batch_raw_actions = agent.select_action_batch(noisy_states, evaluate=False)

        for i in range(num_workers):
            action_queues[i].put(batch_actions[i])

        results = [result_queues[i].get() for i in range(num_workers)]

        next_states = []
        noisy_next_states = []
        for i in range(num_workers):
            state_i, reward_i, done_i, next_state_i, success_i, ep_history_i, reset_state_i, timeout_i, data_tuple_i = results[i]
            
            noisy_next_state_i = add_observation_noise(next_state_i)
            noisy_next_states.append(noisy_next_state_i)
            
            if data_tuple_i is not None:
                visual_data_buffer.append(data_tuple_i)

            buffer.push(
                noisy_states[i], batch_actions[i], batch_raw_actions[i],
                batch_log_probs[i], reward_i, noisy_next_state_i, done_i, timeout_i
            )

            episode_rewards[i] += reward_i
            
            if reset_state_i is not None:
                next_states.append(reset_state_i)
            else:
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

        current_states[:] = next_states
        noisy_states = np.array(noisy_next_states)

    return total_episodes_finished, total_successes

# =============================================================================
# MAIN TRAINING LOOP
# =============================================================================
def main_training_loop():
    """Main direct PPO training pipeline."""
    env = Environment(render_scene=False, render_roboteye=False)
    site_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_SITE, "robotgripper")
    jaw_qpos_adr = env.model.joint("robot6").qposadr[0]

    agent = PPOAgent(state_dim=7, action_dim=7)
    buffer = PPOBuffer()

    checkpoint_dir = "./checkpoints_direct"
    os.makedirs(checkpoint_dir, exist_ok=True)

    start_episode = load_checkpoint_if_exists(agent, checkpoint_dir, reset_critic=False, reset_entropy=False)
    update_threshold = 2560
    best_success_rate = 0.0
    best_val_reward = -float('inf')

    # Workers
    num_workers = 8
    action_queues = [multiprocessing.Queue() for _ in range(num_workers)]
    result_queues = [multiprocessing.Queue() for _ in range(num_workers)]
    workers = []
    for i in range(num_workers):
        p = multiprocessing.Process(target=worker_process_fn, args=(i, action_queues[i], result_queues[i]))
        p.start()
        workers.append(p)

    # Handshake
    current_states = []
    for i in range(num_workers):
        init_state, _, _, _, _, _, _, _, _ = result_queues[i].get()
        current_states.append(init_state)
    current_states = np.array(current_states)

    episode_rewards = np.zeros(num_workers)
    total_episodes_finished = 0
    moving_rewards = []
    moving_success_rates = []
    steps_per_update = update_threshold // num_workers
    
    visual_data_buffer = []

    print(f"[Training] Launching direct PPO loop. Steps per update: {steps_per_update}")

    try:
        for iteration in range(start_episode, 15000):
            iteration_episodes = []
            
            ep_fin, succ_cnt = run_rollouts(
                agent, buffer, num_workers, steps_per_update,
                action_queues, result_queues, current_states,
                episode_rewards, moving_rewards, moving_success_rates,
                iteration_episodes, visual_data_buffer
            )
            total_episodes_finished += ep_fin

            print_reward_breakdown(iteration, iteration_episodes)

            print(f"\n[Training] Triggering PPO Update on {len(buffer)} transitions...")
            metrics = agent.update(buffer, batch_size=256, K_epochs=50, num_workers=num_workers)
            buffer.clear()

            mean_rew = np.mean(moving_rewards) if moving_rewards else 0.0
            mean_succ = np.mean(moving_success_rates) if moving_success_rates else 0.0
            print(
                f"Iteration {iteration:03d} | Ep: {total_episodes_finished} | "
                f"Reward: {mean_rew:.1f} | Succ: {mean_succ*100:.1f}%"
            )
            print(
                f"Loss A: {metrics['actor_loss']:.4f} | C: {metrics['critic_loss']:.1f} | "
                f"Ent: {metrics['entropy']:.3f} | KL: {metrics['kl']:.4f} | LR A: {metrics['lr']:.1e} | C: {metrics['critic_lr']:.1e}"
            )
            
            # Save visual dataset
            if len(visual_data_buffer) > 0:
                print(f"[Data Collection] Accumulated {len(visual_data_buffer)} visual frames, saving...")
                images, targets = zip(*visual_data_buffer)
                images = np.array(images, dtype=np.float32)
                targets = np.array(targets, dtype=np.float32)
                dataset_path = os.path.join(checkpoint_dir, f"visual_dataset_iter_{iteration + 1:03d}.npz")
                np.savez_compressed(dataset_path, images=images, targets=targets)
                visual_data_buffer.clear()

            if (iteration + 1) % 15 == 0:
                torch.save(agent.actor.state_dict(), os.path.join(checkpoint_dir, f"ppo_actor_{iteration + 1:03d}.pth"))
                torch.save(agent.critic.state_dict(), os.path.join(checkpoint_dir, f"ppo_critic_{iteration + 1:03d}.pth"))
                print(f"[Checkpoint] Saved standard checkpoints at iteration {iteration + 1}")

                val_reward, val_success = run_validation(agent, env, site_id, jaw_qpos_adr, num_episodes=10)
                if val_success > best_success_rate or (val_success == best_success_rate and val_reward > best_val_reward):
                    best_success_rate = val_success
                    best_val_reward = val_reward
                    torch.save(agent.actor.state_dict(), os.path.join(checkpoint_dir, "ppo_actor_best.pth"))
                    torch.save(agent.critic.state_dict(), os.path.join(checkpoint_dir, "ppo_critic_best.pth"))
                    print(f"[Checkpoint] New BEST saved: {best_success_rate*100:.1f}%, Mean Reward: {best_val_reward:.4f}")

    finally:
        print("[Training] Shutting down worker processes...")
        for q in action_queues:
            q.put(None)
        for p in workers:
            p.join(timeout=5.0)
            if p.is_alive():
                p.terminate()
        print("[Training] All workers shut down.")

if __name__ == "__main__":
    try:
        multiprocessing.set_start_method("spawn", force=True)
    except RuntimeError:
        pass
    main_training_loop()
