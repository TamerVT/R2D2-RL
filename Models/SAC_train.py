# -*- coding: utf-8 -*-
"""
Created on Sun May 24 07:50:53 2026

@author: Flash
"""
from pathlib import Path
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))


import numpy as np
from env.Environment import Environment
from SAC_Gripper_control import SymmetricCubeAligner, SACAgent, ReplayBuffer
from scipy.spatial.transform import Rotation as R
import mujoco
import os
import cv2
import json
import torch

# =============================================================================
# 3. CORRECTED MULTIPHASE REWARD FUNCTION
# =============================================================================
def compute_time_optimized_multiphase_reward(
    true_cube_pos, true_cube_quat, current_eef_pos, current_eef_quat, 
    aligned_cube_quat, current_jaw_position, cube_initial_pos, cube_initial_quat,
    current_step, max_steps=120
):
    A_MAX = 0.03    
    
    # 1. Orientation Error Metric (SciPy format: [x, y, z, w])
    dot_prod = np.clip(np.abs(np.sum(aligned_cube_quat * current_eef_quat)), 0.0, 1.0)
    theta_error = 2.0 * np.arccos(dot_prod)
    
    # Isolate the true physical baseline distance to the cube center
    distance_to_cube = np.linalg.norm(true_cube_pos - current_eef_pos)
    
    # 2. MONOMIAL APPROACH WEIGHT (Squared Decay)
    approach_phase_weight = np.clip((distance_to_cube - 0.02) / 0.13, 0.0, 1.0)
    a = A_MAX * (approach_phase_weight ** 2)
    
    # 3. LOCAL GRIPPER FRAME OFFSET PROJECTION
    # Extract the current orientation matrix directly from the end-effector quaternion
    rotation_matrix = R.from_quat(current_eef_quat).as_matrix()
    
    # Local Y-Axis ([:, 1]) is your physical longitudinal finger approach axis
    local_approach_axis = rotation_matrix[:, 1]
    
    # THE GRIPPER-CENTRIC SHIFT: Project a virtual tool tracking point 
    # forward along the gripper's own look-vector.
    shifted_gripper_pos = current_eef_pos + (local_approach_axis * a)
    
    # 4. Gated Phase Rewards and Penalties
    # Protection: current_jaw_position must be scaled [0, 1] to prevent sign flips open jaw is negative
    jaw_closed_penalty = 2.0 * current_jaw_position * approach_phase_weight
    
    # The tracking norm now cleanly evaluates the actual cube position 
    # against your advanced virtual gripper point.
    reward_approach = -np.linalg.norm(true_cube_pos - shifted_gripper_pos) - (0.1 * theta_error)
    
    # Grasp confirmation check
    reward_grasp = 2.0 * current_jaw_position if distance_to_cube < 0.02 else 0.0
    
    # 5. Lifting Validation
    reward_lift = 0.0
    cube_roll_penalty = 0.0
    z_delta = true_cube_pos[2] - cube_initial_pos[2]
    
    if z_delta > 0.003:
        reward_lift += 10.0 * z_delta
        euler_angles = np.abs((R.from_quat(cube_initial_quat).inv() * R.from_quat(true_cube_quat)).as_euler('xyz', degrees=True))
        tilt_x = np.min([euler_angles[0] % 90, 90 - (euler_angles[0] % 90)])
        tilt_y = np.min([euler_angles[1] % 90, 90 - (euler_angles[1] % 90)])
        cube_roll_penalty = -0.05 * (tilt_x + tilt_y)

    # Dynamic time optimization step penalty
    time_penalty = -0.05 - (0.05 * (current_step / max_steps))

    return reward_approach + jaw_closed_penalty + reward_grasp + reward_lift + cube_roll_penalty + time_penalty


# =============================================================================
# 4. DATA EXTRACTION LAYER
# =============================================================================
def get_geometric_state(env: Environment, site_id, cube_body_id, jaw_qpos_adr):
    """Compiles the 8D bottleneck state representation standardizing orientations 

    to SciPy format [x, y, z, w].
    """
    env.find_xy("blue")
    cube_xyz = env.data.xpos[cube_body_id].copy()
    cube_xmat = env.data.xmat[cube_body_id].reshape(3, 3)
    cube_quat_scipy = R.from_matrix(cube_xmat).as_quat()
    
    eef_xyz = env.data.site_xpos[site_id].copy()
    eef_xmat = env.data.site_xmat[site_id].reshape(3, 3)
    
    # Translate MuJoCo's [w, x, y, z] to SciPy's [x, y, z, w]
    mj_quat = np.zeros(4)
    mujoco.mju_mat2Quat(mj_quat, eef_xmat.flatten())
    eef_quat_scipy = np.array([mj_quat[1], mj_quat[2], mj_quat[3], mj_quat[0]])
    
    rel_xyz = cube_xyz - eef_xyz
    current_jaw_pos = env.data.qpos[jaw_qpos_adr]
    
    state = np.concatenate([rel_xyz, eef_quat_scipy, [current_jaw_pos]])
    return state, cube_xyz, cube_quat_scipy, eef_xyz, eef_quat_scipy


# =============================================================================
# 5. INTEGRATED MAIN TRAINING PIPELINE
# =============================================================================
def main_training_pipeline():
    env = Environment(render_scene=False, render_roboteye=False)
    
    # Enforce native object attribute registrations
    site_name = "robotgripper"
    site_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_SITE, site_name)
    cube_body_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, "blue_cube_body")
    jaw_qpos_adr = env.model.joint("robot6").qposadr[0]
    
    agent = SACAgent(state_dim=8, action_dim=7)
    buffer = ReplayBuffer(capacity=100000)
    aligner = SymmetricCubeAligner()
    
    # Initialize workspace Directories
    video_dir, checkpoint_dir, vision_dump_dir = "./videos", "./checkpoints", "./collected_data"
    for folder in [video_dir, checkpoint_dir, vision_dump_dir]:
        os.makedirs(folder, exist_ok=True)
        
    metadata_filepath = os.path.join(vision_dump_dir, "metadata.jsonl")
    
    total_episodes = 1000
    max_steps_per_episode = 120
    batch_size = 64
    
    max_translation_delta = 0.015  # 1.5 cm step limit
    max_rotation_delta = 0.05      # ~3 degrees step limit
    visual_record_index = 40000

    print("[Training] Pipeline fully integrated. Launching training loops...")

    for episode in range(total_episodes):
        record_this_episode = (episode == 0) or ((episode + 1) % 50 == 0)
        video_writer = None
        
        

        env.reset_scene(randomize=["lights", "cubes"])
        env.robot_get(env.after_scan, -1)
        color = np.random.choice(env.colors)
        env.find_xy(color)
        env.getclose_to_cube(radius=0.05)  # Drop down onto upper staging hemisphere
        if record_this_episode:
            video_path = os.path.join(video_dir, f"episode_{episode:03d}.mp4")
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            video_writer = cv2.VideoWriter(video_path, fourcc, 25.0, (640, 480))
            print(color)
        # Capture baseline anchor configurations for this episode's lifting checks
        state, cube_init_pos, cube_init_quat, eef_xyz, eef_quat = get_geometric_state(env, site_id, cube_body_id, jaw_qpos_adr)
        current_euler = R.from_quat(eef_quat).as_euler('xyz')
        
        episode_reward = 0
        
        for step in range(max_steps_per_episode):
            # Render video frame if active loop cadence requires it
            if record_this_episode and video_writer is not None:
                raw_rgb = env.render_camera(camera_name='robotwrist')
                if raw_rgb is not None:
                    bgr_frame = cv2.cvtColor(raw_rgb, cv2.COLOR_RGB2BGR)
                    bgr_frame = cv2.flip(bgr_frame, 0)
                    video_writer.write(bgr_frame)

            # Sample continuous policy actions stochastically
            action = agent.select_action(state, evaluate=False)
            
            # Formulate the targeted incremental spatial actions
            delta_xyz = action[:3] * max_translation_delta
            delta_euler = action[3:6] * max_rotation_delta
            gripper_action = action[6]
            
            target_xyz = eef_xyz + delta_xyz
            target_euler = current_euler + delta_euler
            target_quat = R.from_euler('xyz', target_euler).as_quat()
            
            target_pose = np.concatenate([target_xyz, target_quat])
            
            try:
                target_joints, residual = env.ik_solver_6dof(target_pose, site_name=site_name)
                env.robot_get(target_joints, gripper_action)
                env.simulate_scene(target_joints, gripper_action)
            except (np.linalg.LinAlgError, ValueError):
                continue
            
            # Fetch the next state
            next_state, live_cube_pos, live_cube_quat, next_eef_xyz, next_eef_quat = get_geometric_state(env, site_id, cube_body_id, jaw_qpos_adr)
            
            # Process closest cube structural symmetry mapping matrices
            aligned_cube_quat = aligner.get_closest_symmetry(live_cube_quat, next_eef_quat)
            
            # Compute time-optimized multi-phase rewards
            spatial_error = np.linalg.norm(next_state[:3])
            current_jaw_pos = next_state[-1]
            reward = compute_time_optimized_multiphase_reward(
                live_cube_pos, live_cube_quat, next_eef_xyz, next_eef_quat,
                aligned_cube_quat, current_jaw_pos, cube_init_pos, cube_init_quat,
                current_step=step, max_steps=max_steps_per_episode
            )
            
            # Task evaluation termination checks
            z_lift_delta = live_cube_pos[2] - cube_init_pos[2]
            done = bool(z_lift_delta > 0.05)  # Terminate if successfully lifted 5 cm
            
            # --- VISION HEAD DATA ACQUISITION PASSTHROUGH ---
            if step % 5 == 0:
                img_name = f"sample_{visual_record_index:05d}_edge.png"
                processed_bgr = env.Cam_color_corrected()
                gray_frame = cv2.cvtColor(processed_bgr, cv2.COLOR_BGR2GRAY)
                cv2.imwrite(os.path.join(vision_dump_dir, img_name), gray_frame)
                
                noisy_xy = env.cubexy + np.random.uniform(-0.03, 0.03, size=2)
                
                meta_record = {
                    "image_file": img_name,
                    "input_noisy_xy": noisy_xy.tolist(),
                    "label_relative_xyz_quat": np.concatenate([next_state[:3], next_eef_quat]).tolist()
                }
                with open(metadata_filepath, "a") as f_meta:
                    f_meta.write(json.dumps(meta_record) + "\n")
                visual_record_index += 1
            
            buffer.push(state, action, reward, next_state, done)
            
            # Update variables for the next step execution pass
            state = next_state
            eef_xyz = next_eef_xyz
            current_quat = next_eef_quat
            current_euler = target_euler
            
            episode_reward += reward
            
            if len(buffer) > batch_size:
                agent.train_step(buffer, batch_size)
                
            if done:
                print(f"[Success] Object lifted securely at step {step}!")
                break
                
        if video_writer is not None:
            video_writer.release()

        print(f"Episode: {episode:03d} | Total Accumulated Reward: {episode_reward:.4f}")
        
        # Backup weights checkpoint tracking models sequentially
        if (episode + 1) % 50 == 0:
            torch.save(agent.actor.state_dict(), os.path.join(checkpoint_dir, f"sac_actor_ep{episode+1:03d}.pth"))
            torch.save(agent.critic.state_dict(), os.path.join(checkpoint_dir, f"sac_critic_ep{episode+1:03d}.pth"))

if __name__ == "__main__":
    main_training_pipeline()