import os
import glob
import numpy as np
import torch
import sys
from pathlib import Path

# Add Models to path so we can import already defined helpers
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT / "Models") not in sys.path:
    sys.path.append(str(PROJECT_ROOT / "Models"))

from PPO_networks import PPOActor
from reward_direct import get_closest_symmetry, get_local_target_error
from scipy.spatial.transform import Rotation as R

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- Direct Action Constants and Helpers ---
MAX_TRANSLATION_DELTA_DIRECT = 0.005
MAX_ROTATION_DELTA_DIRECT = 0.05
NUM_SIM_CYCLES_DIRECT = 5

def execute_action(env, action_7d, eef_xyz, eef_quat, site_name):
    delta_xyz = action_7d[:3] * MAX_TRANSLATION_DELTA_DIRECT
    delta_rotvec = action_7d[3:6] * MAX_ROTATION_DELTA_DIRECT
    gripper_target = (action_7d[6] + 1.0) / 2.0 * 1.91986 - 0.17453
    current_rot = R.from_quat(eef_quat)
    delta_xyz_world = current_rot.apply(delta_xyz)
    target_xyz = eef_xyz + delta_xyz_world
    delta_rot = R.from_rotvec(delta_rotvec)
    target_quat = (current_rot * delta_rot).as_quat()
    target_pose = np.concatenate([target_xyz, target_quat])
    target_joints, _ = env.ik_solver_6dof(target_pose, site_name=site_name, tol=0.0001)
    env.simulate_scene(target_joints, gripper_target, num_cycles=NUM_SIM_CYCLES_DIRECT)


def get_rel_cube_state_direct(cube_pos, cube_quat, eef_pos, eef_quat):
    """
    Concise wrapper using the already-defined math in reward_direct.py.
    Returns the 6D relative state vector (3D pos error, 3D rot vector error).
    """
    aligned_cube_quat = get_closest_symmetry(cube_quat, eef_quat)
    delta_pos_ee, delta_rotvec_ee = get_local_target_error(
        cube_pos, aligned_cube_quat, eef_pos, eef_quat, half_side=0.01
    )
    return np.concatenate([delta_pos_ee, delta_rotvec_ee])

class DirectActorWrapper:
    def __init__(self, model):
        self.model = model
        
    def get_action(self, state):
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)
        with torch.no_grad():
            action_tensor, _, _ = self.model.sample_action(state_tensor, evaluate=True)
            return action_tensor.cpu().numpy()[0]

def load_actor_method(type_actor='direct'):
    if type_actor != 'direct':
        raise ValueError("Only 'direct' actor is supported.")
        
    checkpoint_dir = os.path.join(PROJECT_ROOT, "checkpoints_direct")
    checkpoint_path = None
    
    if os.path.exists(checkpoint_dir):
        best_actor = os.path.join(checkpoint_dir, "ppo_actor_best.pth")
        if os.path.exists(best_actor):
            checkpoint_path = best_actor
        else:
            actor_files = glob.glob(os.path.join(checkpoint_dir, "ppo_actor_*.pth"))
            if actor_files:
                def get_episode_num(filepath):
                    try:
                        filename = os.path.basename(filepath)
                        return int(filename.split("_")[-1].split(".")[0])
                    except Exception:
                        return -1
                actor_files.sort(key=get_episode_num, reverse=True)
                checkpoint_path = actor_files[0]
                
    actor_model = PPOActor(state_dim=7, action_dim=7).to(device)
    if checkpoint_path and os.path.exists(checkpoint_path):
        print(f"[load_actor] Loading checkpoint: {checkpoint_path}")
        actor_model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    else:
        print("[load_actor] No checkpoint found. Using randomly initialized policy.")
        
    actor_model.eval()
    return DirectActorWrapper(actor_model)

class MockCubeFinder:
    def get_state(self, env, initial_xy):
        # Uses Environment's method to get the relative 6D state of the cube
        return env.get_rel_cube_state(initial_xy)

def load_vision_method():
    return MockCubeFinder()
