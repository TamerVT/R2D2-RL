# -*- coding: utf-8 -*-
"""
Trajectory Planner Training Loop

Trains a SAC agent that receives the noisy relative cube position at a
trajectory node and predicts 10 new waypoints.  During training every node
along the current trajectory is used as a potential starting snapshot: the
environment is rewound to that node, the network predicts a trajectory, the
simulation is advanced through it, and the cumulative reward is stored in the
replay buffer.  After all snapshots have been evaluated a random entry-point
is chosen as the new main trajectory and the loop continues until the
per-episode simulation time limit is reached.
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
import mujoco
from scipy.spatial.transform import Rotation as R

from env.Environment import Environment, NodeAlignedTrajectory
from SAC_Gripper_control import SymmetricCubeAligner, ReplayBuffer, SACAgent

from tqdm import tqdm

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =============================================================================
# REWARD FUNCTION
# =============================================================================
def compute_environment_aware_reward(
    env, true_cube_pos, true_cube_quat, current_eef_pos, current_eef_quat,
    init_ee_pos_shifted, current_jaw_position, cube_initial_pos,
    cube_initial_quat, aligned_cube_quat, time_elapsed,
):
    """Dense hybrid reward with environment-aware kinematic residuals."""
    rotation_matrix = R.from_quat(current_eef_quat).as_matrix()
    y_axis = rotation_matrix @ np.array([0, 1, 0])
    jaw_axis = rotation_matrix @ np.array([0, 0, 1])

    fingertip_pos = current_eef_pos - (y_axis * 0.01) + (jaw_axis * 0.03)
    distance_to_cube = np.linalg.norm(true_cube_pos - fingertip_pos)
    at_cube_intensity = np.exp(-(distance_to_cube / 0.04) ** 2)

    shifted_gripper_pos = fingertip_pos + (jaw_axis * distance_to_cube ** 3)
    jaw_closed_penalty = 5 * current_jaw_position * (1 - at_cube_intensity)
    tracking_error = np.linalg.norm(true_cube_pos - shifted_gripper_pos)

    direction_to_cube = true_cube_pos - init_ee_pos_shifted
    normed_opt_dir = direction_to_cube / (np.linalg.norm(direction_to_cube) + 1e-8)
    current_vec = shifted_gripper_pos - init_ee_pos_shifted
    t_proj = np.dot(current_vec, normed_opt_dir)
    t_clamped = np.clip(t_proj, 0.0, np.linalg.norm(direction_to_cube))
    normal_deviation = np.linalg.norm(current_vec - (t_clamped * normed_opt_dir))

    penalty_tunnel = -normal_deviation
    penalty_approach = -5.0 * (np.exp(1 * np.clip(tracking_error, 0.0, 0.15)) - 1)
    reward_approach = -20 * tracking_error

    tilt_error = -y_axis[2]
    dot_prod = np.clip(np.abs(np.sum(aligned_cube_quat * current_eef_quat)), 0.0, 1.0)
    theta_error = 2.0 * np.arccos(dot_prod)
    reward_orientation = -0.1 * theta_error + 0.2 * tilt_error

    actuator_torques = env.data.qfrc_actuator[:-1].copy()
    penalty_force = -0.001 * np.sum(np.square(actuator_torques))

    reward_grasp = 2 * (1.74533 - current_jaw_position) * at_cube_intensity

    reward_lift = 0.0
    cube_roll_penalty = 0.0
    z_delta = true_cube_pos[2] - cube_initial_pos[2]
    cube_negz_penalty = (
        np.clip(-2000.0 * abs(z_delta), -50.0, 0.0) if z_delta < 0.0 else 0.0
    )
    cube_xy_penalty = -50.0 * np.linalg.norm(true_cube_pos[:2] - cube_initial_pos[:2])

    if z_delta > 0.003:
        reward_lift += 100.0 * z_delta
        euler_angles = np.abs(
            (R.from_quat(cube_initial_quat).inv() * R.from_quat(true_cube_quat))
            .as_euler("xyz", degrees=True)
        )
        tilt_x = np.min([euler_angles[0] % 90, 90 - (euler_angles[0] % 90)])
        tilt_y = np.min([euler_angles[1] % 90, 90 - (euler_angles[1] % 90)])
        cube_roll_penalty = -0.05 * (tilt_x + tilt_y)

    time_penalty = -0.01 * time_elapsed

    return (
        reward_approach + jaw_closed_penalty + reward_grasp + reward_lift
        + reward_orientation + cube_roll_penalty + time_penalty + penalty_tunnel
        + cube_xy_penalty + penalty_approach + cube_negz_penalty + penalty_force
    )


# =============================================================================
# STATE EXTRACTION
# =============================================================================
def get_geometric_state(env, site_id, cube_body_id, jaw_qpos_adr, aligner):
    """Compiles a 7-D relative state: [rel_xyz(3), rel_euler(3), jaw_pos(1)].

    The cube quaternion is first aligned to the closest cubic symmetry of the
    end-effector orientation so that the Euler deltas are always minimal.
    """
    cube_xyz = env.data.xpos[cube_body_id].copy()
    cube_quat_scipy = R.from_matrix(
        env.data.xmat[cube_body_id].reshape(3, 3)
    ).as_quat()

    eef_xyz = env.data.site_xpos[site_id].copy()
    mj_quat = np.zeros(4)
    mujoco.mju_mat2Quat(mj_quat, env.data.site_xmat[site_id].flatten())
    eef_quat_scipy = np.array([mj_quat[1], mj_quat[2], mj_quat[3], mj_quat[0]])

    rel_xyz = cube_xyz - eef_xyz
    aligned_cube_quat = aligner.get_closest_symmetry(cube_quat_scipy, eef_quat_scipy)
    rel_rotation = R.from_quat(eef_quat_scipy).inv() * R.from_quat(aligned_cube_quat)
    rel_euler = rel_rotation.as_euler("xyz")

    current_jaw_pos = env.data.qpos[jaw_qpos_adr]
    state = np.concatenate([rel_xyz, rel_euler, [current_jaw_pos]])
    return state, cube_xyz, cube_quat_scipy, eef_xyz, eef_quat_scipy, aligned_cube_quat


# =============================================================================
# TRAJECTORY PROCESSING HELPERS
# =============================================================================
MAX_TRANSLATION_DELTA = 0.005   # metres per waypoint delta
MAX_ROTATION_DELTA    = 0.03    # radians per waypoint delta  (~1.7°)
MAX_GRIPPER_DELTA     = 0.2     # jaw position units per waypoint delta


def add_observation_noise(state, pos_noise_std=0.01, rot_noise_std=0.02):
    """Synthetic noise simulating visual-head prediction errors.

    Position noise  ≈ ±1 cm   (1-sigma)
    Rotation noise  ≈ ±1.15°  (1-sigma)
    Jaw position is proprioceptive and left clean.
    """
    noisy = state.copy()
    noisy[:3] += np.random.normal(0, pos_noise_std, size=3)
    noisy[3:6] += np.random.normal(0, rot_noise_std, size=3)
    return noisy


def scale_trajectory_action(raw_action_70d):
    """Scale tanh-squashed 70-D action to physical per-waypoint deltas."""
    traj = raw_action_70d.reshape(10, 7).copy()
    traj[:, :3]  *= MAX_TRANSLATION_DELTA
    traj[:, 3:6] *= MAX_ROTATION_DELTA
    traj[:, 6]   *= MAX_GRIPPER_DELTA
    return traj


def decode_trajectory_waypoints(base_state, scaled_deltas):
    """Cumulative-sum the per-waypoint deltas into absolute waypoints."""
    cumulative = np.cumsum(scaled_deltas, axis=0)
    waypoints = (base_state + cumulative).astype(np.float32)
    # Clip gripper values to the physical joint range
    waypoints[:, 6] = np.clip(waypoints[:, 6], 0.0, 1.74533)
    return waypoints


def simulate_trajectory_segment(env, traj_manager, site_id, site_name,
                                dt, steps_per_segment):
    """Advance the simulation through one trajectory segment (0.2 s).

    Returns True when an IK failure prevents further stepping.
    """
    for _ in range(steps_per_segment):
        target = traj_manager.step(dt)

        # Current EEF state for target reconstruction
        current_eef_xyz = env.data.site_xpos[site_id].copy()
        mj_quat = np.zeros(4)
        mujoco.mju_mat2Quat(mj_quat, env.data.site_xmat[site_id].flatten())
        current_eef_quat = np.array(
            [mj_quat[1], mj_quat[2], mj_quat[3], mj_quat[0]]
        )

        target_xyz = current_eef_xyz + target[:3]
        target_quat = (
            R.from_quat(current_eef_quat) * R.from_euler("xyz", target[3:6])
        ).as_quat()
        gripper_target = float(np.clip(target[6], 0.0, 1.74533))
        target_pose = np.concatenate([target_xyz, target_quat])

        try:
            target_joints, _ = env.ik_solver_6dof(target_pose, site_name=site_name)
            env.simulate_scene(target_joints, gripper_target, num_cycles=1)
        except (np.linalg.LinAlgError, ValueError):
            return True          # IK failure
    return False                 # success


# =============================================================================
# MAIN TRAINING PIPELINE
# =============================================================================
def main_training_loop():
    env = Environment(render_scene=False, render_roboteye=False)
    aligner = SymmetricCubeAligner()

    site_name = "robotgripper"
    site_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_SITE, site_name)
    jaw_qpos_adr = env.model.joint("robot6").qposadr[0]

    agent = SACAgent(state_dim=7, action_dim=70)
    buffer = ReplayBuffer(capacity=100000)

    checkpoint_dir = "./checkpoints"
    os.makedirs(checkpoint_dir, exist_ok=True)

    total_episodes = 500
    batch_size = 64
    time_limit = 32.0              # seconds of simulated time per episode

    trajectory_steps = 10
    segment_duration = 0.2         # seconds per trajectory segment
    dt = 0.04                      # policy timestep (25 Hz)
    steps_per_segment = int(segment_duration / dt)   # 5

    print("[Training] Launching trajectory planner training loop...")

    for episode in range(total_episodes):
        # ======================== EPISODE SETUP ========================
        print(f'[Training] Starting Episode {episode}')
        env.reset_scene(randomize=["lights", "cubes"])
        color = np.random.choice(env.colors)
        cube_body_id = mujoco.mj_name2id(
            env.model, mujoco.mjtObj.mjOBJ_BODY, color + "_cube_body"
        )
        env.find_xy(color)

        try:
            env.robot_set(env.after_scan, -1)
            env.simulate_scene(env.after_scan, -1, num_cycles=1)
            env.getclose_to_cube(radius=0.03, gripper_action=1.74533)
        except Exception:
            continue

        # Capture initial geometric state
        current_state, cube_init_pos, cube_init_quat, eef_xyz, eef_quat, _ = (
            get_geometric_state(env, site_id, cube_body_id, jaw_qpos_adr, aligner)
        )

        # Episode-constant reward anchors
        init_matrix = R.from_quat(eef_quat).as_matrix()
        init_jaw_axis = init_matrix @ np.array([1, 0, 0])
        init_dist_to_cube = np.linalg.norm(cube_init_pos - eef_xyz)
        init_ee_pos_shifted = eef_xyz + (init_jaw_axis * init_dist_to_cube ** 3)

        # --- Initial trajectory from (untrained) network ---
        noisy_state = add_observation_noise(current_state)
        raw_action = agent.select_action(noisy_state, evaluate=False)
        scaled_deltas = scale_trajectory_action(raw_action)
        current_waypoints = decode_trajectory_waypoints(current_state, scaled_deltas)

        sim_time = 0.0
        episode_done = False
        episode_reward = 0.0

        # Initialize the progress bar tracking sim_time up to time_limit
        pbar = tqdm(initial=sim_time, total=time_limit, desc=f"Episode {episode:03d}", unit="s")

        # ======================== MAIN LOOP ========================
        while sim_time < time_limit and not episode_done:
            # Cache the simulation time before this iteration updates it
            prev_sim_time = sim_time

            # ========== PHASE 1: simulate current trajectory, collect snapshots ==========
            traj_manager = NodeAlignedTrajectory()
            traj_manager.reset(current_state)
            traj_manager.current_waypoints = current_waypoints.copy()
            traj_manager._fit_next_regular_segment()

            snapshots = []
            phase1_failed = False

            for node_idx in range(trajectory_steps):
                ik_failed = simulate_trajectory_segment(
                    env, traj_manager, site_id, site_name, dt, steps_per_segment,
                )
                if ik_failed:
                    phase1_failed = True
                    break

                # Snapshot AFTER this segment (robot is now at node boundary)
                snapshot_physics = env.get_snapshot()
                snap_state, snap_cube_pos, _, _, _, _ = get_geometric_state(
                    env, site_id, cube_body_id, jaw_qpos_adr, aligner,
                )
                node_sim_time = sim_time + (node_idx + 1) * segment_duration

                snapshots.append({
                    "physics": snapshot_physics,
                    "state":   snap_state.copy(),
                    "sim_time": node_sim_time,
                })

                # Check done (cube lifted)
                if snap_cube_pos[2] - cube_init_pos[2] > 0.05:
                    episode_done = True
                    break

            if phase1_failed or len(snapshots) == 0:
                break
            if episode_done:
                break

            # ========== PHASE 2: evaluate network prediction at each snapshot ==========
            evaluated = []

            if len(snapshots) > 0:
                # 1. Batch observation and network prediction
                noisy_states = [add_observation_noise(snap["state"]) for snap in snapshots]
                batch_noisy_states = np.array(noisy_states)
                batch_raw_actions = agent.select_action_batch(batch_noisy_states, evaluate=False)

                for i, snap in enumerate(snapshots):
                    # Rewind environment to this node
                    env.reset_state(snap["physics"])

                    noisy_snap_state = batch_noisy_states[i]
                    snap_raw_action = batch_raw_actions[i]

                    # Network predicts a 10-waypoint trajectory from this node
                    snap_scaled_deltas = scale_trajectory_action(snap_raw_action)
                    snap_waypoints = decode_trajectory_waypoints(
                        snap["state"], snap_scaled_deltas,
                    )

                # Set up an evaluation trajectory manager
                eval_traj = NodeAlignedTrajectory()
                eval_traj.reset(snap["state"])
                eval_traj.current_waypoints = snap_waypoints.copy()
                eval_traj._fit_next_regular_segment()

                # Simulate predicted trajectory and accumulate reward
                cumulative_reward = 0.0
                eval_done = False

                for pred_node in range(trajectory_steps):
                    ik_failed = simulate_trajectory_segment(
                        env, eval_traj, site_id, site_name, dt, steps_per_segment,
                    )
                    if ik_failed:
                        break

                    eval_state, eval_cube_pos, eval_cube_quat, eval_eef_xyz, \
                        eval_eef_quat, eval_aligned = get_geometric_state(
                            env, site_id, cube_body_id, jaw_qpos_adr, aligner,
                        )
                    eval_time = snap["sim_time"] + (pred_node + 1) * segment_duration

                    step_reward = compute_environment_aware_reward(
                        env, eval_cube_pos, eval_cube_quat,
                        eval_eef_xyz, eval_eef_quat,
                        init_ee_pos_shifted, eval_state[-1],
                        cube_init_pos, cube_init_quat,
                        eval_aligned, eval_time,
                    )
                    cumulative_reward += step_reward

                    if eval_cube_pos[2] - cube_init_pos[2] > 0.05:
                        eval_done = True
                        break

                # Final state for the replay-buffer transition
                final_state, _, _, _, _, _ = get_geometric_state(
                    env, site_id, cube_body_id, jaw_qpos_adr, aligner,
                )

                buffer.push(
                    noisy_snap_state, snap_raw_action,
                    cumulative_reward, final_state, eval_done,
                )
                episode_reward += cumulative_reward

                evaluated.append({
                    "snapshot":  snap,
                    "waypoints": snap_waypoints,
                })

            # ========== PHASE 3: pick random entry-point as new main trajectory ==========
            if len(evaluated) == 0:
                break

            chosen = random.choice(evaluated)
            env.reset_state(chosen["snapshot"]["physics"])

            current_state    = chosen["snapshot"]["state"].copy()
            current_waypoints = chosen["waypoints"].copy()
            sim_time          = chosen["snapshot"]["sim_time"]

            # Calculate time delta and update the progress bar metrics
            time_advanced = sim_time - prev_sim_time
            pbar.update(time_advanced)
            pbar.set_postfix({
                "reward": f"{episode_reward:.2f}",
                "buffer": len(buffer)
            })

            # ========== PHASE 4: train from replay buffer ==========
            if len(buffer) > batch_size:
                for _ in range(min(len(snapshots), 10)):
                    agent.train_step(buffer, batch_size)

        # Always close the progress bar cleanly when the loop breaks or finishes
        pbar.close()

        # ======================== EPISODE COMPLETE ========================
        print(
            f"Episode {episode:03d} | "
            f"Reward: {episode_reward:.4f} | "
            f"Sim Time: {sim_time:.2f}s | "
            f"Buffer: {len(buffer)}"
        )

        if (episode + 1) % 50 == 0:
            torch.save(
                agent.actor.state_dict(),
                os.path.join(checkpoint_dir, f"traj_actor_{episode + 1:03d}.pth"),
            )
            torch.save(
                agent.critic.state_dict(),
                os.path.join(checkpoint_dir, f"traj_critic_{episode + 1:03d}.pth"),
            )
            print(f"[Checkpoint] Saved at episode {episode + 1}")


if __name__ == "__main__":
    main_training_loop()