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

name = 'smallerbatch_'
def compute_time_optimized_multiphase_reward(
    true_cube_pos, true_cube_quat, current_eef_pos, current_eef_quat,
    init_ee_pos_shifted, env,
    current_jaw_position, cube_initial_pos, cube_initial_quat, aligned_cube_quat, 
    time
):
    # get orientation of gripper in world cts
    rotation_matrix = R.from_quat(current_eef_quat).as_matrix()
    # define offsets
    tip_offset_distance = 0.01
    tip_offset_jaw = 0.03
    # eef_pos is already set to fingertip
    y_axis = rotation_matrix @ np.array([0, 1, 0]) # points toward fingertip (world coords)
    jaw_axis = rotation_matrix @ np.array([0, 0, 1]) # points inside the jaw (world coords)
    # shifted fingetip coordinates (world)
    fingertip_pos = current_eef_pos - (y_axis * tip_offset_distance) + (jaw_axis*tip_offset_jaw)
    
    distance_to_cube = np.linalg.norm(true_cube_pos - fingertip_pos)
    at_cube_intensity = np.exp(-(distance_to_cube / 0.04)**2)
    
    # shift gripper position dynamically such that approaches from wrong side are penalized
    shifted_gripper_pos = fingertip_pos + (jaw_axis * distance_to_cube**3) # moves the shifted position inside the jaw
    # approach with closed jaw penalty
    jaw_closed_penalty = 5 * current_jaw_position * (1 - at_cube_intensity)
    
    # tracking error
    tracking_error = np.linalg.norm(true_cube_pos - shifted_gripper_pos)

    # exponential tunnel reward. Is positive as tracking error -> 0
    # calculates the normal deviation from the direct approach vector for the 
    # dynamically shifted position.
    direction_to_cube = true_cube_pos - init_ee_pos_shifted # world coords
    normed_opt_dir = direction_to_cube/(np.linalg.norm(direction_to_cube)+1e-8)
    current_vec = shifted_gripper_pos - init_ee_pos_shifted
    t = np.dot(current_vec, normed_opt_dir)
    t_clamped = np.clip(t, 0.0, np.linalg.norm(direction_to_cube))
    normal_vec = current_vec - (t_clamped * normed_opt_dir)
    normal_deviation = np.linalg.norm(normal_vec)
    # penalty from leaving optimal approach vector
    penalty_tunnel = - normal_deviation
    
    # approach reward
    clamped_track_err = np.clip(tracking_error, 0.0, 0.15)
    penalty_approach = -5.0 * (np.exp(1 * clamped_track_err) - 1)
    reward_approach = -20*tracking_error
    
    #orientation error and vertical end effector biad
    tilt_error = -y_axis[2] # finger axis would be pointing down, and be always negative when correctly aligned
    dot_prod = np.clip(np.abs(np.sum(aligned_cube_quat * current_eef_quat)), 0.0, 1.0)
    theta_error = 2.0 * np.arccos(dot_prod)
    reward_orientation = -0.1 * theta_error + 0.2*tilt_error
    
    # calculate actuator forces
    actuator_forces = env.data.actuator_force.copy()
    arm_forces = actuator_forces[:5]
    jaw_force = actuator_forces[5]
    # Penalize arm torques normally, but jaw torque only very slightly (5% of its squared value)
    penalty_force = -0.001 * (np.sum(np.square(arm_forces)) + 0.05 * np.square(jaw_force))
    
    reward_grasp = 2 * (1.74533 - current_jaw_position) * at_cube_intensity
    
    # Lifting Validation
    reward_lift = 0.0
    cube_roll_penalty = 0.0
    z_delta = true_cube_pos[2] - cube_initial_pos[2]
    if z_delta < 0.0:
        cube_negz_penalty = np.clip(-2000.0 * abs(z_delta), -50.0, 0.0)
    else:
        cube_negz_penalty = 0.0
    
    xy_drift = np.linalg.norm(true_cube_pos[:2] - cube_initial_pos[:2])
    cube_xy_penalty = -50.0 * xy_drift
    
    if z_delta > 0.003:
        reward_lift += 100.0 * z_delta
        euler_angles = np.abs((R.from_quat(cube_initial_quat).inv() * R.from_quat(true_cube_quat)).as_euler('xyz', degrees=True))
        tilt_x = np.min([euler_angles[0] % 90, 90 - (euler_angles[0] % 90)])
        tilt_y = np.min([euler_angles[1] % 90, 90 - (euler_angles[1] % 90)])
        cube_roll_penalty = -0.05 * (tilt_x + tilt_y)

    time_penalty = -0.01*time
    
    '''print(
        f"reward_approach {reward_approach} \n"
        f"jaw_closed_penalty {jaw_closed_penalty} \n"
        f"reward_grasp {reward_grasp} \n"
        f"reward_lift {reward_lift} \n"
        f"reward_orientation {reward_orientation} \n"
        f"cube_roll_penalty {cube_roll_penalty} \n"
        f"time_penalty {time_penalty} \n"
        f"penalty_tunnel {penalty_tunnel} \n"
        f"cube_xy_penalty {cube_xy_penalty} \n"
        f"penalty_approach {penalty_approach} \n \n"
        "========================================"
    )'''
    return (reward_approach + jaw_closed_penalty + reward_grasp + reward_lift + reward_orientation
            + cube_roll_penalty + time_penalty + penalty_tunnel + cube_xy_penalty + penalty_approach + cube_negz_penalty + penalty_force)




# =============================================================================
# 4. DATA EXTRACTION LAYER
# =============================================================================
def get_geometric_state(env: Environment, site_id, cube_body_id, jaw_qpos_adr, aligner):
    """Compiles a 7D relative state representation [rel_xyz, rel_euler, jaw_pos]"""
    mujoco.mj_forward(env.model, env.data)
    cube_xyz = env.data.xpos[cube_body_id].copy()
    cube_xmat = env.data.xmat[cube_body_id].reshape(3, 3)
    cube_quat_scipy = R.from_matrix(cube_xmat).as_quat()
    
    eef_xyz = env.data.site_xpos[site_id].copy()
    eef_xmat = env.data.site_xmat[site_id].reshape(3, 3)
    
    # Translate MuJoCo's [w, x, y, z] to SciPy's [x, y, z, w]
    mj_quat = np.zeros(4)
    mujoco.mju_mat2Quat(mj_quat, eef_xmat.flatten())
    eef_quat_scipy = np.array([mj_quat[1], mj_quat[2], mj_quat[3], mj_quat[0]])
    
    # 1. Compute relative translation vector
    rel_xyz = cube_xyz - eef_xyz
    
    # 2. Find the closest cube symmetry and calculate relative orientation angles
    aligned_cube_quat = aligner.get_closest_symmetry(cube_quat_scipy, eef_quat_scipy)
    rel_rotation = R.from_quat(eef_quat_scipy).inv() * R.from_quat(aligned_cube_quat)
    rel_euler = rel_rotation.as_euler('xyz') # 3 dimensional relative tracking error
    
    current_jaw_pos = env.data.qpos[jaw_qpos_adr]
    
    # New 7D State vector configuration
    state = np.concatenate([rel_xyz, rel_euler, [current_jaw_pos]])
    return state, cube_xyz, cube_quat_scipy, eef_xyz, eef_quat_scipy, aligned_cube_quat


# =============================================================================
# 5. INTEGRATED MAIN TRAINING PIPELINE
# =============================================================================
def main_training_pipeline():
    env = Environment(render_scene=False, render_roboteye=False)
    
    # Enforce native object attribute registrations
    site_name = "robotgripper"
    site_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_SITE, site_name)
    jaw_qpos_adr = env.model.joint("robot6").qposadr[0]
    
    agent = SACAgent(state_dim=7, action_dim=7)
    buffer = ReplayBuffer(capacity=100000)
    aligner = SymmetricCubeAligner()
    
    # Initialize workspace Directories
    video_dir, checkpoint_dir, vision_dump_dir = "./videos", "./checkpoints", "./collected_data"
    for folder in [video_dir, checkpoint_dir, vision_dump_dir]:
        os.makedirs(folder, exist_ok=True)
        
    metadata_filepath = os.path.join(vision_dump_dir, "metadata.jsonl")
    
    total_episodes = 1000
    max_steps_per_episode = 160
    batch_size = 64
    
    max_translation_delta = 0.005  # 1.5 cm step limit
    max_rotation_delta = 0.03    # ~3 degrees step limit
    visual_record_index = 40000

    print("[Training] Launching training loops...")

    for episode in range(total_episodes):
        record_this_episode = (episode == 0) or ((episode + 1) % 50 == 0)
        video_writer = None
        
        

        env.reset_scene(randomize=["lights", "cubes"])
        # env.robot_get(env.after_scan, -1)
        color = np.random.choice(env.colors)
        #print('[color] ', color)
        cube_body_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, color+"_cube_body")
        env.find_xy(color)
        try:
            env.robot_set(env.after_scan, -1)
            env.simulate_scene(env.after_scan, -1)
            env.getclose_to_cube(radius=0.03, gripper_action=1.74533)
            env.simulate_scene(env.data.qpos[jaw_qpos_adr - 5 : jaw_qpos_adr], 1.74533)
        except:
            print('initial cube unreachable')
            continue
        # env.getclose_to_cube(radius=0.05)  # Drop down onto upper staging hemisphere
        if record_this_episode:
            video_path = os.path.join(video_dir, name+f"episode_{episode:03d}.mp4")
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            video_writer = cv2.VideoWriter(video_path, fourcc, 25.0, (640, 480))
            print(color)
        # Capture baseline anchor configurations for this episode's lifting checks
        state, cube_init_pos, cube_init_quat, eef_xyz, eef_quat, _ = get_geometric_state(
            env, site_id, cube_body_id, jaw_qpos_adr, aligner
        )

        init_matrix = R.from_quat(eef_quat).as_matrix()
        init_jaw_axis = init_matrix @ np.array([1, 0, 0])
        init_dist_to_cube = np.linalg.norm(cube_init_pos - eef_xyz)
        init_ee_pos_shifted = eef_xyz + (init_jaw_axis * init_dist_to_cube**3)
        
        episode_reward = 0
        time_elapsed = 0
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
            current_rot = R.from_quat(eef_quat)
            delta_rot = R.from_euler('xyz', delta_euler)
            target_quat = (current_rot * delta_rot).as_quat()
            
            target_pose = np.concatenate([target_xyz, target_quat])
            
            try:
                target_joints, residual = env.ik_solver_6dof(target_pose, site_name=site_name)
                num_cycles = 5
                env.simulate_scene(target_joints, gripper_action, num_cycles = num_cycles)
            except (np.linalg.LinAlgError, ValueError):
                print('cube unreachable')
                break
            
            # CLEAN FIX: Only call this ONCE per step, passing the aligner directly inside
            # UNPACK ALIGNED QUAT: Replaces the trailing underscore with the symmetry variable
            next_state, live_cube_pos, live_cube_quat, next_eef_xyz, next_eef_quat, aligned_cube_quat = get_geometric_state(
                env, site_id, cube_body_id, jaw_qpos_adr, aligner
            )
            time_elapsed += num_cycles * 0.04
            # Compute time-optimized multi-phase rewards (no orientation matrix needed here anymore!)
            current_jaw_pos = next_state[-1]
            reward = compute_time_optimized_multiphase_reward(
                live_cube_pos, live_cube_quat, next_eef_xyz, next_eef_quat,
                init_ee_pos_shifted, env,
                current_jaw_pos, cube_init_pos, cube_init_quat, aligned_cube_quat,
                time_elapsed
            )
            
            # Task evaluation termination checks
            z_lift_delta = live_cube_pos[2] - cube_init_pos[2]
            done = bool(z_lift_delta > 0.05)
            
            # --- VISION HEAD DATA ACQUISITION PASSTHROUGH ---
            if False:#step % 200 == 0:
                img_name = f"sample_{visual_record_index:05d}_edge.png"
                preprocessed_gray = env.Cam_preprocessed()
                cv2.imwrite(os.path.join(vision_dump_dir, img_name), preprocessed_gray)
                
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
            eef_quat = next_eef_quat
            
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
            torch.save(agent.actor.state_dict(), os.path.join(checkpoint_dir, name+f"sac_actor_{episode+1:03d}.pth"))
            torch.save(agent.critic.state_dict(), os.path.join(checkpoint_dir, name+f"sac_critic_{episode+1:03d}.pth"))

if __name__ == "__main__":
    main_training_pipeline()