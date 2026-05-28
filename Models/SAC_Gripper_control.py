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
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
        self.q2 = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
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
        # LayerNorm helps prevent activation saturation across high-dim heads
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )
        self.mu = nn.Linear(hidden_dim, action_dim)
        self.log_std = nn.Linear(hidden_dim, action_dim)

    def forward(self, state):
        x = self.net(state)
        mu = self.mu(x)
        # Clamping log_std tightly ensures numerical stability across all 70 values
        log_std = torch.clamp(self.log_std(x), min=-5, max=2)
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
    def __init__(self, state_dim=7, action_dim=70, lr=3e-4, gamma=0.99, tau=0.005):
        self.gamma = gamma
        self.tau = tau
        
        # 1. Target entropy heuristic (negative of action dimension)
        self.target_entropy = -float(action_dim)
        
        # 2. Initialize log_alpha as a learnable tensor parameter
        self.log_alpha = torch.zeros(1, requires_grad=True, device=device)
        self.alpha_opt = optim.Adam([self.log_alpha], lr=lr)

        # Networks
        self.actor = GaussianActor(state_dim, action_dim).to(device)
        self.critic = TwinCritic(state_dim, action_dim).to(device)
        self.critic_target = TwinCritic(state_dim, action_dim).to(device)
        self.critic_target.load_state_dict(self.critic.state_dict())

        # Optimizers
        self.actor_opt = optim.Adam(self.actor.parameters(), lr=lr)
        self.critic_opt = optim.Adam(self.critic.parameters(), lr=lr)

    # FIX 1: Move the property out of __init__ to the class level
    @property
    def alpha(self):
        return self.log_alpha.exp()

    def select_action(self, state, evaluate=False):
        state = torch.FloatTensor(state).unsqueeze(0).to(device)
        with torch.no_grad():
            if evaluate:
                mu, _ = self.actor(state)
                return torch.tanh(mu).cpu().numpy()[0]
            else:
                action, _ = self.actor.sample_action(state)
                return action.cpu().numpy()[0]

    def select_action_batch(self, states, evaluate=False):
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
            return
        states, actions, rewards, next_states, dones = replay_buffer.sample(batch_size)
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

        # Detach log_pi to prevent gradients from leaking back into the actor network
        alpha_loss = -(self.log_alpha * (log_pi + self.target_entropy).detach()).mean()
        
        self.alpha_opt.zero_grad()
        alpha_loss.backward()
        self.alpha_opt.step()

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