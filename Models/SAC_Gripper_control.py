# -*- coding: utf-8 -*-
"""
Created on Sun May 24 07:49:53 2026

@author: flash
"""

import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Normal
from scipy.spatial.transform import Rotation as R

# Ensure reproducibility across your tensor operations
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =============================================================================
# 1. SYMMETRIC CUBE ALIGNMENT UTILITY (SciPy Convention)
# =============================================================================
class SymmetricCubeAligner:
    def __init__(self):
        """Generates the unique 24 rotational symmetries of a 3D cube."""
        steps = [0, 90, 180, 270]
        unique_rotations = set()
        for x in steps:
            for y in steps:
                for z in steps:
                    r = R.from_euler('xyz', [x, y, z], degrees=True)
                    q_key = tuple(np.round(r.as_quat(), decimals=4))
                    unique_rotations.add(q_key)
        self.sym_quats = np.array(list(unique_rotations))

    def get_closest_symmetry(self, q_target, q_eef):
        """Finds the cube symmetry mapping that minimizes the angular error 

        relative to the current end-effector orientation.
        """
        r_target = R.from_quat(q_target)
        best_dot = -1.0
        best_quat = q_target
        
        for q_sym in self.sym_quats:
            r_candidate = r_target * R.from_quat(q_sym)
            q_candidate = r_candidate.as_quat()
            dot_product = abs(np.sum(q_candidate * q_eef))
            if dot_product > best_dot:
                best_dot = dot_product
                best_quat = q_candidate
        return best_quat


# =============================================================================
# 2. SAC NEURAL NETWORK ARCHITECTURES (hidden_dim = 256)
# =============================================================================
class TwinCritic(nn.Module):
    def __init__(self, state_dim=7, action_dim=70, hidden_dim=512):
        super().__init__()
        # Expanded to 3 dense layers with 512 feature widths
        self.q1 = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
        self.q2 = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, state, action):
        sa = torch.cat([state, action], dim=1)
        return self.q1(sa), self.q2(sa)


class GaussianActor(nn.Module):
    def __init__(self, state_dim=7, action_dim=70, hidden_dim=512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )
        self.mu = nn.Linear(hidden_dim, action_dim)
        self.log_std = nn.Linear(hidden_dim, action_dim)

    def forward(self, state):
        x = self.net(state)
        mu = self.mu(x)
        # Clamping log_std tightly ensures numerical stability across all 21 values
        # A min of -3 (std ≈ 0.05) prevents the policy from collapsing into a Dirac delta.
        # A max of 0.0 (std = 1.0) prevents the entropy bonus from exploding negatively, 
        # since Tanh squashes anything > 1.0 into the boundaries anyway.
        log_std = torch.clamp(self.log_std(x), min=-3, max=0.0)
        return mu, log_std.exp()

    def sample_action(self, state):
        mu, std = self.forward(state)
        dist = Normal(mu, std)
        x_t = dist.rsample()  
        action = torch.tanh(x_t)  
        
        # High-dimensional stabilization factor (1e-6) to protect log divisions
        log_prob = dist.log_prob(x_t) - torch.log(1 - action.pow(2) + 1e-6)
        return action, log_prob.sum(dim=-1, keepdim=True)


class SACAgent:
    def __init__(self, state_dim=7, action_dim=70, lr=3e-4, gamma=0.97, tau=0.005):
        # gamma=0.97 ≈ 0.99^3: each buffer entry stores a 3-segment cumulative reward
        # treated as a single Bellman step, so the effective discount on the next-state
        # value must be gamma^trajectory_steps, not gamma^1.
        self.gamma = gamma
        self.tau = tau
        
        # Target entropy: -0.5 * action_dim gives SAC enough room to explore during
        # early training before collapsing to a near-deterministic policy.
        # The standard -action_dim heuristic collapses alpha too quickly for high-dim
        # continuous action spaces where the buffer is sparse early on.
        # Target entropy: -0.5 * action_dim
        self.target_entropy = -0.1 * float(action_dim)
        
        # Networks
        self.actor = GaussianActor(state_dim, action_dim).to(device)
        self.critic = TwinCritic(state_dim, action_dim).to(device)
        self.critic_target = TwinCritic(state_dim, action_dim).to(device)
        self.critic_target.load_state_dict(self.critic.state_dict())

        # Alpha is now a FIXED constant. Auto-tuning is disabled because in a
        # 21-D action space, the entropy bonus (-alpha * log_pi) easily reaches
        # +17/step at alpha=0.5, completely drowning the physical reward of ~-3.5/step.
        # At alpha=0.01, entropy bonus is ~0.35/step: enough to break ties, not enough
        # to overpower physics.
        self._fixed_alpha = 0.01

        # Optimizers
        self.actor_opt = optim.Adam(self.actor.parameters(), lr=lr)
        # CRITICAL: Add weight_decay to the Critic to flatten out hallucinated Q-value
        # spikes for out-of-distribution actions. This physically prevents overestimation divergence.
        self.critic_opt = optim.Adam(self.critic.parameters(), lr=lr, weight_decay=1e-4)

    @property
    def alpha(self):
        # Fixed alpha = 0.01. No auto-tuning.
        return torch.tensor([self._fixed_alpha], device=device)

    def preprocess_state(self, state):
        """Scale the translation components of the state vector to align feature magnitudes."""
        if isinstance(state, list):
            state = np.array(state)
        if isinstance(state, np.ndarray):
            if state.ndim == 2:
                scaled = state.copy()
                scaled[:, :3] *= 20.0
                return scaled
            else:
                scaled = state.copy()
                scaled[:3] *= 20.0
                return scaled
        elif torch.is_tensor(state):
            scale = torch.tensor([20.0, 20.0, 20.0, 1.0, 1.0, 1.0, 1.0], dtype=state.dtype, device=state.device)
            if state.ndim == 2:
                return state * scale.unsqueeze(0)
            else:
                return state * scale
        return state

    def select_action(self, state, evaluate=False):
        state = self.preprocess_state(state)
        state = torch.FloatTensor(state).unsqueeze(0).to(device)
        with torch.no_grad():
            if evaluate:
                mu, _ = self.actor(state)
                return torch.tanh(mu).cpu().numpy()[0]
            else:
                action, _ = self.actor.sample_action(state)
                return action.cpu().numpy()[0]

    def select_action_batch(self, states, evaluate=False):
        states = self.preprocess_state(states)
        states_tensor = torch.FloatTensor(states).to(device)
        with torch.no_grad():
            if evaluate:
                mu, _ = self.actor(states_tensor)
                return torch.tanh(mu).cpu().numpy()
            else:
                actions, _ = self.actor.sample_action(states_tensor)
                return actions.cpu().numpy()

    def train_step(self, replay_buffer, batch_size):
        if len(replay_buffer) < batch_size:
            return None
        states, actions, rewards, next_states, dones = replay_buffer.sample(batch_size)
        states = self.preprocess_state(states)
        next_states = self.preprocess_state(next_states)
        with torch.no_grad():
            next_actions, next_log_pi = self.actor.sample_action(next_states)
            target_q1, target_q2 = self.critic_target(next_states, next_actions)
            # Use self.alpha dynamically
            target_q = torch.min(target_q1, target_q2) - self.alpha * next_log_pi
            y_target = rewards + (1 - dones) * self.gamma * target_q

        curr_q1, curr_q2 = self.critic(states, actions)
        critic_loss = F.mse_loss(curr_q1, y_target) + F.mse_loss(curr_q2, y_target)

        self.critic_opt.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), max_norm=1.0)
        self.critic_opt.step()
        
        new_actions, log_pi = self.actor.sample_action(states)
        q1_new, q2_new = self.critic(states, new_actions)
        
        # Calculate policy loss against the minimum critic prediction
        actor_loss = ((self.alpha.detach() * log_pi) - torch.min(q1_new, q2_new)).mean()

        self.actor_opt.zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), max_norm=1.0)
        self.actor_opt.step()

        # Target network update decoupled and moved to separate method

        return {
            "critic_loss": critic_loss.item(),
            "actor_loss": actor_loss.item(),
            "alpha": self.alpha.item(),
            "mean_q": torch.min(q1_new, q2_new).mean().item(),
        }

    def update_target_network(self):
        """Polyak target network update, called once per planning iteration."""
        for target, param in zip(self.critic_target.parameters(), self.critic.parameters()):
            target.data.copy_(target.data * (1.0 - self.tau) + param.data * self.tau)


class ReplayBuffer:
    def __init__(self, capacity=100000):
        self.buffer = []
        self.capacity = capacity
        self.idx = 0

    def push(self, state, action, reward, next_state, done):
        if len(self.buffer) < self.capacity:
            self.buffer.append(None)
        self.buffer[self.idx] = (state, action, reward, next_state, done)
        self.idx = (self.idx + 1) % self.capacity

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        state, action, reward, next_state, done = zip(*batch)
        return (torch.FloatTensor(np.array(state)).to(device),
                torch.FloatTensor(np.array(action)).to(device),
                torch.FloatTensor(np.array(reward)).unsqueeze(1).to(device),
                torch.FloatTensor(np.array(next_state)).to(device),
                torch.FloatTensor(np.array(done)).unsqueeze(1).to(device))

    def __len__(self):
        return len(self.buffer)