# -*- coding: utf-8 -*-
"""
PPO Trajectory Training Pipeline (5-node Overlapping Action Chunking).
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
from PPO_networks import PPOTrajActor, PPOTrajCritic
from reward_direct import compute_reward, get_closest_symmetry, get_local_target_error

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =============================================================================
# CONSTANTS & PHYSICAL DELTAS
# =============================================================================
MAX_TRANSLATION_DELTA = 0.1     # 10 cm max spatial prediction range from base node
MAX_ROTATION_DELTA    = 0.5     # 0.5 rad max rotation range from base node
MAX_GRIPPER_DELTA     = 1.0     # 1.0 max gripper relative movement
NUM_SIM_CYCLES = 1              # 1 cycle * 50 substeps * 0.0008s = 0.04s (25Hz)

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
    """Compiles a 7-D relative state of the cube in local end-effector coordinates."""
    mujoco.mj_forward(env.model, env.data)
    cube_xyz = env.data.xpos[cube_body_id].copy()
    cube_quat_scipy = R.from_matrix(
        env.data.xmat[cube_body_id].reshape(3, 3)
    ).as_quat()

    eef_xyz = env.data.site_xpos[site_id].copy()
    mj_quat = np.zeros(4)
    mujoco.mju_mat2Quat(mj_quat, env.data.site_xmat[site_id].flatten())
    eef_quat_scipy = np.array([mj_quat[1], mj_quat[2], mj_quat[3], mj_quat[0]])

    aligned_cube_quat = get_closest_symmetry(cube_quat_scipy, eef_quat_scipy)
    
    delta_pos_ee, delta_rotvec_ee = get_local_target_error(
        cube_xyz, aligned_cube_quat, eef_xyz, eef_quat_scipy, half_side=0.01
    )

    current_jaw_pos = env.data.qpos[jaw_qpos_adr]
    state = np.concatenate([delta_pos_ee, delta_rotvec_ee, [current_jaw_pos]])
    return state, cube_xyz, cube_quat_scipy, eef_xyz, eef_quat_scipy, aligned_cube_quat

def global_to_relative_waypoints(waypoints_global, base_pose_xyz, base_pose_quat, base_jaw):
    """
    Translates 5 global waypoints into coordinates relative to base_pose.
    Returns shape (5, 7) relative waypoints.
    """
    rel_waypoints = np.zeros_like(waypoints_global)
    base_rot = R.from_quat(base_pose_quat)
    base_rot_inv = base_rot.inv()
    
    for i in range(5):
        delta_pos = waypoints_global[i, :3] - base_pose_xyz
        rel_waypoints[i, :3] = base_rot_inv.apply(delta_pos)
        
        target_rot = R.from_rotvec(waypoints_global[i, 3:6])
        rel_rot = base_rot_inv * target_rot
        rel_waypoints[i, 3:6] = rel_rot.as_rotvec()
        rel_waypoints[i, 6] = waypoints_global[i, 6] - base_jaw
        
    return rel_waypoints

def relative_to_global_waypoints(waypoints_relative, base_pose_xyz, base_pose_quat, base_jaw):
    """Translates 5 relative waypoints back into global coordinates."""
    global_waypoints = np.zeros_like(waypoints_relative)
    base_rot = R.from_quat(base_pose_quat)
    
    for i in range(5):
        rel_pos = waypoints_relative[i, :3]
        global_waypoints[i, :3] = base_pose_xyz + base_rot.apply(rel_pos)
        
        rel_rot = R.from_rotvec(waypoints_relative[i, 3:6])
        global_rot = base_rot * rel_rot
        global_waypoints[i, 3:6] = global_rot.as_rotvec()
        
        global_waypoints[i, 6] = np.clip(waypoints_relative[i, 6] + base_jaw, 0.0, 1.91986)
        
    return global_waypoints

def scale_trajectory_action(action_28d):
    traj = action_28d.reshape(4, 7).copy()
    traj[:, :3]  *= MAX_TRANSLATION_DELTA
    traj[:, 3:6] *= MAX_ROTATION_DELTA
    traj[:, 6]   *= MAX_GRIPPER_DELTA
    
    # Prepend the mathematical 0-vector for node 0
    full_traj = np.zeros((5, 7), dtype=np.float32)
    full_traj[1:] = traj
    return full_traj

def get_network_state(cube_state_7d, global_waypoints, eef_xyz, eef_quat, eef_jaw):
    """Builds the 35D state vector."""
    rel_waypoints = global_to_relative_waypoints(global_waypoints, eef_xyz, eef_quat, eef_jaw)
    state_obs = np.concatenate([
        cube_state_7d,
        rel_waypoints[0],
        rel_waypoints[1],
        rel_waypoints[3],
        rel_waypoints[4]
    ])
    return state_obs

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

            cube_state_7d, cube_init_pos, cube_init_quat, eef_xyz, eef_quat, _ = get_geometric_state(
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
    
    # Init trajectory manager at current position
    traj_manager = NodeAlignedTrajectory(state_dim=7)
    eef_rotvec = R.from_quat(eef_quat).as_rotvec()
    init_traj_state = np.concatenate([eef_xyz, eef_rotvec, [cube_state_7d[6]]])
    traj_manager.reset(init_traj_state)
    
    global_waypoints = traj_manager.get_snapshot()
    state_obs = get_network_state(cube_state_7d, global_waypoints, eef_xyz, eef_quat, cube_state_7d[6])
    
    return state_obs, wstate, traj_manager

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
    def __init__(self, state_dim=35, action_dim=35, 
                lr_actor=3e-4, lr_critic=3e-3, 
                gamma=0.99, clip_eps=0.2, 
                c_val=0.5, c_ent=0.0003, target_kl=0.05):
        self.gamma = gamma
        self.clip_eps = clip_eps
        self.c_val = c_val
        self.c_ent = c_ent
        self.actor_lr = lr_actor
        self.critic_lr = lr_critic
        self.target_kl = target_kl

        self.actor = PPOTrajActor(state_dim, action_dim).to(device)
        self.critic = PPOTrajCritic(state_dim).to(device)

        self.actor_opt = optim.Adam(self.actor.parameters(), lr=self.actor_lr)
        self.critic_opt = optim.Adam(self.critic.parameters(), lr=self.critic_lr, weight_decay=1e-4)

    def select_action(self, state, evaluate=False):
        state = torch.FloatTensor(state).unsqueeze(0).to(device)
        with torch.no_grad():
            action, log_prob, raw_action = self.actor.sample_action(state, evaluate=evaluate)
            return action.cpu().numpy()[0], log_prob.cpu().numpy()[0], raw_action.cpu().numpy()[0]

    def select_action_batch(self, states, evaluate=False):
        states_tensor = torch.FloatTensor(states).to(device)
        with torch.no_grad():
            actions, log_probs, raw_actions = self.actor.sample_action(states_tensor, evaluate=evaluate)
            return actions.cpu().numpy(), log_probs.cpu().numpy(), raw_actions.cpu().numpy()

    def compute_kl_max(self, old_mu_batch, old_std_batch, mu_batch, std_batch):
        kl_per_dim = (torch.log(std_batch / old_std_batch)
                      + (old_std_batch.pow(2.0) + (old_mu_batch - mu_batch).pow(2.0)) / (2.0 * std_batch.pow(2.0))
                      - 0.5)
        return kl_per_dim.max()

    def adjust_learning_rate(self, kl, current_lr, min_lr=1e-6, max_lr=1e-3):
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
                    kl = self.compute_kl_max(old_mu, old_std, new_mu, new_std).item()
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
                value_loss = F.huber_loss(values, b_returns, delta=10.0)
                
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
                final_kl = self.compute_kl_max(old_mu, old_std, new_mu, new_std).item()

        self.actor_lr = self.adjust_learning_rate(final_kl, self.actor_lr, min_lr=1e-6, max_lr=1e-3)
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
    from env.Environment import Environment
    import mujoco
    import numpy as np

    env = Environment(render_scene=False, render_roboteye=False)
    site_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_SITE, "robotgripper")
    jaw_qpos_adr = env.model.joint("robot6").qposadr[0]
    dt = 0.04

    state_obs, wstate, traj_manager = init_worker_episode(env, site_id, jaw_qpos_adr)
    result_queue.put((state_obs, 0.0, False, state_obs, 0.0, None, None, False))

    while True:
        action = action_queue.get()
        if action is None:
            break

        cube_state_7d, cube_pos, cube_quat, eef_xyz, eef_quat, aligned_cube_quat = get_geometric_state(
            env, site_id, wstate["cube_body_id"], jaw_qpos_adr
        )
        
        old_global_waypoints = traj_manager.get_snapshot()
        old_node_2 = old_global_waypoints[2].copy()
        
        scaled_rel_waypoints = scale_trajectory_action(action)
        new_global_waypoints = relative_to_global_waypoints(scaled_rel_waypoints, eef_xyz, eef_quat, cube_state_7d[6])
        
        # To guarantee perfect C0 continuity during the blend, the new trajectory MUST 
        # start exactly where the old trajectory was aiming for at this exact moment.
        new_global_waypoints[0] = old_node_2
        
        traj_manager.update_trajectory(new_global_waypoints)
        
        ik_failed = False
        cumulative_reward = 0.0
        
        # ---------------------------------------------------------
        # PHASE 1: Real Execution (simulate 2 nodes = 1.6s)
        # ---------------------------------------------------------
        steps_to_sim = int((2 * traj_manager.node_duration) / dt)
        
        for step_idx in range(steps_to_sim):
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
                residual = {"position_error_m": 0.05, "rotation_error_rad": 0.5}
                break
                
            env.simulate_scene(target_joints, gripper_target, num_cycles=NUM_SIM_CYCLES)
            wstate["sim_time"] += dt
            
            c_state_7d, c_pos, c_quat, c_eef_xyz, c_eef_quat, c_aligned = get_geometric_state(
                env, site_id, wstate["cube_body_id"], jaw_qpos_adr
            )
            
            reward, components = compute_reward(
                env=env,
                cube_pos=c_pos,
                cube_quat=c_quat,
                eef_pos=c_eef_xyz,
                eef_quat=c_eef_quat,
                jaw_position=c_state_7d[6],
                cube_init_pos=wstate["cube_init_pos"],
                cube_init_quat=wstate["cube_init_quat"],
                time_elapsed=wstate["sim_time"],
                old_jaw_pos=gripper_target,
                ik_residual=residual
            )
            cumulative_reward += reward
            for k, v in components.items():
                wstate["episode_components"][k].append(v)
                
            if c_pos[2] - wstate["cube_init_pos"][2] > 0.05:
                break
                
        # End of Phase 1 check
        c_state_7d, c_pos, c_quat, c_eef_xyz, c_eef_quat, c_aligned = get_geometric_state(
            env, site_id, wstate["cube_body_id"], jaw_qpos_adr
        )
        z_delta = c_pos[2] - wstate["cube_init_pos"][2]
        success = float(z_delta > 0.05)
        done = (success > 0.5) or (wstate["sim_time"] >= 32.0) or ik_failed
        timeout = (wstate["sim_time"] >= 32.0) and not (success > 0.5)

        # ---------------------------------------------------------
        # PHASE 2: Future Rollout (simulate 2 future nodes = 1.6s)
        # ---------------------------------------------------------
        if not done:
            sim_snapshot = env.get_snapshot()
            backup_active_idx = traj_manager.active_idx
            backup_time_since_node = traj_manager.time_since_node
            backup_current_state = traj_manager.current_state.copy()
            backup_is_blending = traj_manager.is_blending
            backup_blend_alpha = traj_manager.blend_alpha
            backup_sim_time = wstate["sim_time"]
            backup_old_jaw = wstate.get("old_jaw_pos", c_state_7d[6])
            
            future_steps = int((2 * traj_manager.node_duration) / dt)
            for step_idx in range(future_steps):
                target_state_7d = traj_manager.step(dt)
                target_xyz = target_state_7d[:3]
                target_rot = R.from_rotvec(target_state_7d[3:6])
                target_quat = target_rot.as_quat()
                gripper_target = target_state_7d[6]
                
                target_pose = np.concatenate([target_xyz, target_quat])
                try:
                    target_joints, residual = env.ik_solver_6dof(target_pose, site_name="robotgripper", tol=0.0001)
                except (np.linalg.LinAlgError, ValueError):
                    residual = {"position_error_m": 0.05, "rotation_error_rad": 0.5}
                    break
                    
                env.simulate_scene(target_joints, gripper_target, num_cycles=NUM_SIM_CYCLES)
                wstate["sim_time"] += dt
                
                f_state_7d, f_pos, f_quat, f_eef_xyz, f_eef_quat, _ = get_geometric_state(
                    env, site_id, wstate["cube_body_id"], jaw_qpos_adr
                )
                reward, _ = compute_reward(
                    env=env, cube_pos=f_pos, cube_quat=f_quat, eef_pos=f_eef_xyz, eef_quat=f_eef_quat,
                    jaw_position=f_state_7d[6], cube_init_pos=wstate["cube_init_pos"],
                    cube_init_quat=wstate["cube_init_quat"], time_elapsed=wstate["sim_time"],
                    old_jaw_pos=gripper_target, ik_residual=residual
                )
                cumulative_reward += reward
                if f_pos[2] - wstate["cube_init_pos"][2] > 0.05:
                    break
                    
            # Revert state back to the end of Phase 1!
            env.reset_state(sim_snapshot)
            traj_manager.active_idx = backup_active_idx
            traj_manager.time_since_node = backup_time_since_node
            traj_manager.current_state = backup_current_state
            traj_manager.is_blending = backup_is_blending
            traj_manager.blend_alpha = backup_blend_alpha
            wstate["sim_time"] = backup_sim_time
            wstate["old_jaw_pos"] = backup_old_jaw

        if done:
            ep_history = wstate["episode_components"].copy()
            next_state_obs, wstate, traj_manager = init_worker_episode(env, site_id, jaw_qpos_adr)
            reset_state = next_state_obs
        else:
            ep_history = None
            reset_state = None
            global_waypoints = traj_manager.get_snapshot()
            next_state_obs = get_network_state(c_state_7d, global_waypoints, c_eef_xyz, c_eef_quat, c_state_7d[6])

        result_queue.put((state_obs, cumulative_reward, done, next_state_obs, success, ep_history, reset_state, timeout))

# =============================================================================
# MAIN TRAINING LOOP
# =============================================================================
def main_training_loop():
    env = Environment(render_scene=False, render_roboteye=False)

    agent = PPOAgent(state_dim=35, action_dim=28)
    buffer = PPOBuffer()

    checkpoint_dir = "./checkpoints_traj"
    os.makedirs(checkpoint_dir, exist_ok=True)

    start_episode = 0
    update_threshold = 1920
    
    # --- Checkpoint Loading Logic ---
    reset_critic = True  # Set to True to load actor weights but start critic weights fresh
    
    existing_actors = [f for f in os.listdir(checkpoint_dir) if f.startswith("ppo_actor_")]
    if existing_actors:
        # Find the one with the highest iteration number numerically
        latest_actor = max(existing_actors, key=lambda f: int(f.replace("ppo_actor_", "").replace(".pth", "")))
        iteration_num = int(latest_actor.replace("ppo_actor_", "").replace(".pth", ""))
        latest_critic = latest_actor.replace("actor", "critic")
        
        try:
            agent.actor.load_state_dict(torch.load(os.path.join(checkpoint_dir, latest_actor)))
            # Force reset the actor exploration standard deviation (entropy) to default (std ~= 0.3)
            with torch.no_grad():
                agent.actor.log_std.fill_(-1.2)
                
            if not reset_critic:
                agent.critic.load_state_dict(torch.load(os.path.join(checkpoint_dir, latest_critic)))
                print(f"[Checkpoint] Found existing checkpoints! Resuming actor & critic from iteration {iteration_num}...")
            else:
                print(f"[Checkpoint] Resumed actor weights from iteration {iteration_num} (exploration reset). Critic weights re-initialized fresh!")
            start_episode = iteration_num
        except RuntimeError as e:
            print(f"[Checkpoint] Architecture mismatch (likely 35D -> 28D change). Starting fresh. Error: {e}")
            start_episode = 0
    else:
        print("[Checkpoint] No existing checkpoints found. Starting fresh.")

    num_workers = 8
    action_queues = [multiprocessing.Queue() for _ in range(num_workers)]
    result_queues = [multiprocessing.Queue() for _ in range(num_workers)]
    workers = []
    for i in range(num_workers):
        p = multiprocessing.Process(target=worker_process_fn, args=(i, action_queues[i], result_queues[i]))
        p.start()
        workers.append(p)

    current_states = []
    for i in range(num_workers):
        init_state, _, _, _, _, _, _, _ = result_queues[i].get()
        current_states.append(init_state)
    current_states = np.array(current_states)

    episode_rewards = np.zeros(num_workers)
    total_episodes_finished = 0
    moving_rewards = []
    moving_success_rates = []
    steps_per_update = update_threshold // num_workers

    print(f"[Training] Launching Trajectory PPO loop. Steps per update: {steps_per_update}")

    try:
        for iteration in range(start_episode, 15000):
            iteration_episodes = []
            noisy_states = np.array([add_observation_noise(s) for s in current_states])
            
            for step in tqdm(range(steps_per_update), desc="Rollouts", leave=False):
                batch_actions, batch_log_probs, batch_raw_actions = agent.select_action_batch(noisy_states, evaluate=False)

                for i in range(num_workers):
                    action_queues[i].put(batch_actions[i])

                results = [result_queues[i].get() for i in range(num_workers)]

                next_states = []
                noisy_next_states = []
                for i in range(num_workers):
                    state_i, reward_i, done_i, next_state_i, success_i, ep_history_i, reset_state_i, timeout_i = results[i]
                    
                    noisy_next_state_i = add_observation_noise(next_state_i)
                    noisy_next_states.append(noisy_next_state_i)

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
                f"[Training] PPO Update metrics -> Actor Loss: {metrics['actor_loss']:.4f} | "
                f"Critic Loss: {metrics['critic_loss']:.4f} | Entropy: {metrics['entropy']:.4f} | "
                f"KL: {metrics['kl']:.4f} | LR: {metrics['lr']:.2e}"
            )

            if iteration_episodes:
                keys = [
                    "approach", "jaw_closed", "grasp", "upright", 
                    "align", "cube_xy", "cube_roll", "lift", "force", "time", "success", "action_penalty"
                ]
                # We have 80 steps per transition: 20 per node transition (nodes 1, 2, 3, 4).
                # We will aggregate the sums per transition, then take the mean and max across transitions.
                node_stats = {k: {1: [], 2: [], 3: [], 4: []} for k in keys}
                
                for ep_hist in iteration_episodes:
                    num_steps = len(ep_hist["approach"])
                    num_transitions = num_steps // 80
                    for t_idx in range(num_transitions):
                        start = t_idx * 80
                        for k in keys:
                            if k not in ep_hist or len(ep_hist[k]) == 0:
                                continue
                            node_stats[k][1].append(sum(ep_hist[k][start : start+20]))
                            node_stats[k][2].append(sum(ep_hist[k][start+20 : start+40]))
                            node_stats[k][3].append(sum(ep_hist[k][start+40 : start+60]))
                            node_stats[k][4].append(sum(ep_hist[k][start+60 : start+80]))

                print("\n----- mean (max) -----")
                header = f"{'node:':<15} | {'1':^15} | {'2':^15} | {'3':^15} | {'4':^15}"
                print(header)
                print("-" * len(header))
                
                for k in keys:
                    if len(node_stats[k][1]) == 0:
                        continue
                    n1_mean, n1_max = np.mean(node_stats[k][1]), np.max(node_stats[k][1])
                    n2_mean, n2_max = np.mean(node_stats[k][2]), np.max(node_stats[k][2])
                    n3_mean, n3_max = np.mean(node_stats[k][3]), np.max(node_stats[k][3])
                    n4_mean, n4_max = np.mean(node_stats[k][4]), np.max(node_stats[k][4])
                    
                    row = (
                        f"{k:<15} | "
                        f"{n1_mean:>6.1f} ({n1_max:>5.1f}) | "
                        f"{n2_mean:>6.1f} ({n2_max:>5.1f}) | "
                        f"{n3_mean:>6.1f} ({n3_max:>5.1f}) | "
                        f"{n4_mean:>6.1f} ({n4_max:>5.1f})"
                    )
                    print(row)
                print("-" * len(header))

            torch.save(agent.actor.state_dict(), os.path.join(checkpoint_dir, f"ppo_actor_{iteration + 1:03d}.pth"))
            torch.save(agent.critic.state_dict(), os.path.join(checkpoint_dir, f"ppo_critic_{iteration + 1:03d}.pth"))
            print(f"[Checkpoint] Saved checkpoints for iteration {iteration + 1}")

    finally:
        for q in action_queues:
            q.put(None)
        for p in workers:
            p.join(timeout=5.0)
            if p.is_alive():
                p.terminate()

if __name__ == "__main__":
    main_training_loop()
