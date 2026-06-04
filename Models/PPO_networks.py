# -*- coding: utf-8 -*-
"""
PPO Network Architectures for Trajectory Planner.
"""

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal
from scipy.spatial.transform import Rotation as R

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
# 2. PPO NEURAL NETWORK ARCHITECTURES
# =============================================================================
class PPOActor(nn.Module):
    def __init__(self, state_dim=7, action_dim=21, hidden_dim=512):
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
        # Trainable log standard deviation, initialized to log_std = -1.0 (std ≈ 0.37)
        self.log_std = nn.Parameter(torch.ones(action_dim) * -1.0)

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

    def forward(self, state):
        state = self.preprocess_state(state)
        x = self.net(state)
        mu = self.mu(x)
        # Broadcast standard deviations to match batch size
        std = self.log_std.exp().expand_as(mu)
        return mu, std

    def sample_action(self, state, evaluate=False):
        """Samples a stochastic action (or deterministic if evaluate=True) and returns

        the action scaled in [-1, 1], its log-probability, and the raw pre-tanh sample.
        """
        mu, std = self.forward(state)
        if evaluate:
            action = torch.tanh(mu)
            # Dummy logprob of 0, and pre-tanh raw action is simply mu
            return action, torch.zeros(state.size(0), 1, device=state.device), mu
        else:
            dist = Normal(mu, std)
            x_t = dist.rsample()
            action = torch.tanh(x_t)
            # Log prob calculation with Jacobian correction for tanh mapping
            log_prob = dist.log_prob(x_t) - torch.log(1 - action.pow(2) + 1e-6)
            return action, log_prob.sum(dim=-1, keepdim=True), x_t

    def evaluate_actions(self, states, raw_actions):
        """Evaluates a batch of states and corresponding raw actions (pre-tanh).

        Returns the log-probabilities and policy distribution entropy.
        """
        mu, std = self.forward(states)
        dist = Normal(mu, std)
        actions = torch.tanh(raw_actions)
        log_prob = dist.log_prob(raw_actions) - torch.log(1 - actions.pow(2) + 1e-6)
        entropy = dist.entropy()
        return log_prob.sum(dim=-1, keepdim=True), entropy.sum(dim=-1, keepdim=True)


class PPOCritic(nn.Module):
    def __init__(self, state_dim=7, hidden_dim=512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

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

    def forward(self, state):
        state = self.preprocess_state(state)
        return self.net(state)
