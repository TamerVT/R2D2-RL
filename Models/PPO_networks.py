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
        relative to the upright version of the current end-effector orientation.
        """
        # 1. Compute the upright projection of q_eef
        r_eef = R.from_quat(q_eef)
        mat_eef = r_eef.as_matrix()
        
        # The approach axis of the gripper is the Y-axis (column 1). We want it to point straight down.
        y_upright = np.array([0.0, 0.0, -1.0])
        
        # Project the actual jaw axis (column 2) onto the horizontal plane
        z_eef = mat_eef[:, 2]
        z_proj = z_eef.copy()
        z_proj[2] = 0.0
        z_norm = np.linalg.norm(z_proj)
        if z_norm > 1e-4:
            z_upright = z_proj / z_norm
        else:
            # Fallback: project x_eef (column 0) onto the horizontal plane
            x_eef = mat_eef[:, 0]
            x_proj = x_eef.copy()
            x_proj[2] = 0.0
            x_norm = np.linalg.norm(x_proj)
            if x_norm > 1e-4:
                x_upright = x_proj / x_norm
                z_upright = np.cross(np.array([0.0, 0.0, 1.0]), x_upright)
            else:
                z_upright = np.array([1.0, 0.0, 0.0])
                
        x_upright = np.cross(y_upright, z_upright)
        
        # Reconstruct rotation matrix for upright eef orientation
        mat_upright = np.column_stack([x_upright, y_upright, z_upright])
        r_upright = R.from_matrix(mat_upright)
        q_upright = r_upright.as_quat()
        
        # 2. Find symmetry closest to q_upright
        r_target = R.from_quat(q_target)
        best_dot = -1.0
        best_quat = q_target
        
        for q_sym in self.sym_quats:
            r_candidate = r_target * R.from_quat(q_sym)
            q_candidate = r_candidate.as_quat()
            dot_product = abs(np.sum(q_candidate * q_upright))
            if dot_product > best_dot:
                best_dot = dot_product
                best_quat = q_candidate
        return best_quat


# =============================================================================
# 2. PPO NEURAL NETWORK ARCHITECTURES
# =============================================================================
class PPOActor(nn.Module):
    def __init__(self, state_dim=7, action_dim=7, hidden_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )
        self.mu = nn.Linear(hidden_dim, action_dim)
        # Trainable log standard deviation, initialized to log_std = -0.5 (std ≈ 0.61)
        self.log_std = nn.Parameter(torch.ones(action_dim) * -1.2)

    def preprocess_state(self, state):
        """Scale the translation components of the state vector to align feature magnitudes."""
        if isinstance(state, list):
            state = np.array(state)
        if torch.is_tensor(state):
            dim = state.shape[-1]
            if dim == 13:
                scale_arr = [20.0, 20.0, 20.0, 1.0, 1.0, 1.0, 20.0, 20.0, 20.0, 1.0, 1.0, 1.0, 1.0]
            elif dim == 7:
                scale_arr = [20.0, 20.0, 20.0, 1.0, 1.0, 1.0, 1.0]
            else:
                return state
            scale = torch.tensor(scale_arr, dtype=state.dtype, device=state.device)
            return state * scale
        else:
            state = np.asarray(state)
            dim = state.shape[-1]
            if dim == 13:
                scale_arr = [20.0, 20.0, 20.0, 1.0, 1.0, 1.0, 20.0, 20.0, 20.0, 1.0, 1.0, 1.0, 1.0]
            elif dim == 7:
                scale_arr = [20.0, 20.0, 20.0, 1.0, 1.0, 1.0, 1.0]
            else:
                return state
            return state * np.array(scale_arr, dtype=state.dtype)

    def forward(self, state):
        state = self.preprocess_state(state)
        x = self.net(state)
        mu = torch.tanh(self.mu(x))
        # Broadcast standard deviations to match batch size
        std = self.log_std.exp().expand_as(mu)
        return mu, std

    def sample_action(self, state, evaluate=False):
        """Samples a stochastic action (or deterministic if evaluate=True) and returns
        the action clipped in [-1, 1], its log-probability, and the raw unclipped sample.
        """
        mu, std = self.forward(state)
        if evaluate:
            action = torch.clamp(mu, -1.0, 1.0)
            return action, torch.zeros(state.size(0), 1, device=state.device), mu
        else:
            dist = Normal(mu, std)
            x_t = dist.rsample()
            action = torch.clamp(x_t, -1.0, 1.0)
            log_prob = dist.log_prob(x_t).sum(dim=-1, keepdim=True)
            return action, log_prob, x_t

    def evaluate_actions(self, states, raw_actions):
        """Evaluates a batch of states and corresponding raw actions (unclipped).
        Returns the log-probabilities and policy distribution entropy.
        """
        mu, std = self.forward(states)
        dist = Normal(mu, std)
        log_prob = dist.log_prob(raw_actions).sum(dim=-1, keepdim=True)
        entropy = dist.entropy().sum(dim=-1, keepdim=True)
        return log_prob, entropy


class PPOCritic(nn.Module):
    def __init__(self, state_dim=7, hidden_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

    def preprocess_state(self, state):
        """Scale the translation components of the state vector to align feature magnitudes."""
        if isinstance(state, list):
            state = np.array(state)
        if torch.is_tensor(state):
            dim = state.shape[-1]
            if dim == 13:
                scale_arr = [20.0, 20.0, 20.0, 1.0, 1.0, 1.0, 20.0, 20.0, 20.0, 1.0, 1.0, 1.0, 1.0]
            elif dim == 7:
                scale_arr = [20.0, 20.0, 20.0, 1.0, 1.0, 1.0, 1.0]
            else:
                return state
            scale = torch.tensor(scale_arr, dtype=state.dtype, device=state.device)
            return state * scale
        else:
            state = np.asarray(state)
            dim = state.shape[-1]
            if dim == 13:
                scale_arr = [20.0, 20.0, 20.0, 1.0, 1.0, 1.0, 20.0, 20.0, 20.0, 1.0, 1.0, 1.0, 1.0]
            elif dim == 7:
                scale_arr = [20.0, 20.0, 20.0, 1.0, 1.0, 1.0, 1.0]
            else:
                return state
            return state * np.array(scale_arr, dtype=state.dtype)

    def forward(self, state):
        state = self.preprocess_state(state)
        return self.net(state)

# =============================================================================
# 3. PPO NEURAL NETWORK ARCHITECTURES FOR TRAJECTORY (5 NODES)
# =============================================================================
class PPOTrajActor(nn.Module):
    def __init__(self, state_dim=42, action_dim=35, hidden_dim=512):
        super().__init__()
        # State dim: 7D cube relative to node 2 + 5 waypoints * 7D = 42D
        # Action dim: 5 waypoints * 7D = 35D
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )
        self.mu = nn.Linear(hidden_dim, action_dim)
        self.log_std = nn.Parameter(torch.ones(action_dim) * -1.2)

    def forward(self, state):
        if isinstance(state, list):
            state = np.array(state)
        if not torch.is_tensor(state):
            state = torch.tensor(state, dtype=torch.float32, device=device)
        x = self.net(state)
        mu = torch.tanh(self.mu(x))
        std = self.log_std.exp().expand_as(mu)
        return mu, std

    def sample_action(self, state, evaluate=False):
        mu, std = self.forward(state)
        if evaluate:
            action = torch.clamp(mu, -1.0, 1.0)
            return action, torch.zeros(state.size(0), 1, device=state.device), mu
        else:
            dist = Normal(mu, std)
            x_t = dist.rsample()
            action = torch.clamp(x_t, -1.0, 1.0)
            log_prob = dist.log_prob(x_t).sum(dim=-1, keepdim=True)
            return action, log_prob, x_t

    def evaluate_actions(self, states, raw_actions):
        mu, std = self.forward(states)
        dist = Normal(mu, std)
        log_prob = dist.log_prob(raw_actions).sum(dim=-1, keepdim=True)
        entropy = dist.entropy().sum(dim=-1, keepdim=True)
        return log_prob, entropy

class PPOTrajCritic(nn.Module):
    def __init__(self, state_dim=42, hidden_dim=512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, state):
        if isinstance(state, list):
            state = np.array(state)
        if not torch.is_tensor(state):
            state = torch.tensor(state, dtype=torch.float32, device=device)
        return self.net(state)
