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
import multiprocessing

from env.Environment import Environment, NodeAlignedTrajectory
from SAC_Gripper_control import SymmetricCubeAligner, ReplayBuffer, SACAgent

from tqdm import tqdm

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =============================================================================
# REWARD FUNCTION
# =============================================================================
def compute_environment_aware_reward(
    env, true_cube_pos, true_cube_quat, current_eef_pos, current_eef_quat,
    init_eef_pos, init_curve_p1, current_jaw_position, cube_initial_pos,
    cube_initial_quat, aligned_cube_quat, time_elapsed,
):
    """Dense hybrid reward with environment-aware kinematic residuals."""
    rotation_matrix = R.from_quat(current_eef_quat).as_matrix()
    y_axis = rotation_matrix @ np.array([0, 1, 0])
    jaw_axis = rotation_matrix @ np.array([0, 0, 1])

    # 1. Pre-computations & Target Grasp Offset
    fingertip_offset = (jaw_axis * 0.03) - (y_axis * 0.01)
    target_grasp_pos = true_cube_pos - fingertip_offset
    distance_to_target = np.linalg.norm(current_eef_pos - target_grasp_pos)

    # Gaussian At-Cube Intensity
    at_cube_intensity = np.exp(-(distance_to_target / 0.04) ** 2)

    # 2. Straight Approach Tunnel & Pull (Gated by distance)
    p0 = init_eef_pos
    p2 = target_grasp_pos
    
    # Sample 10 points along straight line segment
    t = np.linspace(0, 1, 10).reshape(-1, 1)
    line_points = (1-t) * p0 + t * p2
    
    # Minimum distance to the line (normal deviation)
    dists_to_line = np.linalg.norm(line_points - current_eef_pos, axis=1)
    normal_deviation = np.min(dists_to_line)
    
    raw_reward_approach = -20.0 * distance_to_target - 100.0 * (np.clip(distance_to_target, 0.0, 0.15) ** 2)
    
    # Clip normal_deviation to 0.25 to prevent quadratic explosion 
    # when the untrained network randomly flails the arm away from the table.
    raw_penalty_tunnel = -50.0 * (np.clip(normal_deviation, 0.0, 0.25) ** 2)
    
    # Keep approach variables active even when near the cube to maintain a strong positioning gradient
    bundled_approach = raw_reward_approach + raw_penalty_tunnel

    # 3. Gripper Control (Exponentially Gated)
    penalty_jaw_closed = -2.0 * (1.74533 - current_jaw_position) * (1.0 - at_cube_intensity)
    reward_grasp = 2.0 * (1.74533 - current_jaw_position) * at_cube_intensity

    # 4. Orientation & Alignment (Gated by at_cube_intensity)
    reward_upright = 1.0 * np.dot(y_axis, [0, 0, -1]) * at_cube_intensity
    
    dot_prod = np.clip(np.abs(np.sum(aligned_cube_quat * current_eef_quat)), 0.0, 1.0)
    theta_error = 2.0 * np.arccos(dot_prod)
    reward_align = -1.0 * theta_error * at_cube_intensity

    # 5. Lift Constraints & Penalties
    z_delta = true_cube_pos[2] - cube_initial_pos[2]
    reward_lift = 0.0
    cube_roll_penalty = 0.0
    cube_xy_distance = np.linalg.norm(true_cube_pos[:2] - cube_initial_pos[:2])
    cube_xy_penalty = 0.0
    if z_delta <= 0.003:
        if cube_xy_distance > 0.01:
            cube_xy_penalty = -10.0 * (cube_xy_distance - 0.01)

    if z_delta > 0.003:
        reward_lift = 500.0 * z_delta
        euler_angles = np.abs(
            (R.from_quat(cube_initial_quat).inv() * R.from_quat(true_cube_quat))
            .as_euler("xyz", degrees=True)
        )
        tilt_x = np.min([euler_angles[0] % 90, 90 - (euler_angles[0] % 90)])
        tilt_y = np.min([euler_angles[1] % 90, 90 - (euler_angles[1] % 90)])
        cube_roll_penalty = -0.05 * (tilt_x + tilt_y)
    sucess_reward = 0.0
    if z_delta > 0.05:
        sucess_reward += 250.0

    # 6. Global Penalties
    actuator_torques = env.data.qfrc_actuator[:-1].copy()
    penalty_force = -0.001 * np.sum(np.square(actuator_torques))
    penalty_time = -0.01 * time_elapsed

    total_reward = (
        bundled_approach + penalty_jaw_closed + reward_grasp +
        reward_upright + reward_align + cube_xy_penalty + cube_roll_penalty +
        reward_lift + penalty_force + penalty_time + sucess_reward
    )
    components = {
        "approach": bundled_approach,
        "jaw_closed": penalty_jaw_closed,
        "grasp": reward_grasp,
        "upright": reward_upright,
        "align": reward_align,
        "cube_xy": cube_xy_penalty,
        "cube_roll": cube_roll_penalty,
        "lift": reward_lift,
        "force": penalty_force,
        "time": penalty_time,
        "success": sucess_reward,
    }
    return total_reward, components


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
MAX_TRANSLATION_DELTA = 0.002   # metres per waypoint delta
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


def scale_trajectory_action(raw_action_21d):
    """Scale tanh-squashed 21-D action to physical per-waypoint deltas."""
    traj = raw_action_21d.reshape(3, 7).copy()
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
                                dt, steps_per_segment, cube_body_id):
    """Advance the simulation through one trajectory segment (0.2 s).

    Returns True when an IK failure prevents further stepping.
    """
    # Capture reference cube pose at the beginning of the 0.2s segment
    cube_xyz_ref = env.data.xpos[cube_body_id].copy()
    cube_quat_ref = R.from_matrix(env.data.xmat[cube_body_id].reshape(3, 3)).as_quat()

    for _ in range(steps_per_segment):
        target = traj_manager.step(dt)

        # Reconstruct absolute target using the segment-start cube pose
        rel_rotation = R.from_euler("xyz", target[3:6])
        target_xyz = cube_xyz_ref - target[:3]
        target_quat = (R.from_quat(cube_quat_ref) * rel_rotation.inv()).as_quat()
        gripper_target = float(np.clip(target[6], 0.0, 1.74533))
        target_pose = np.concatenate([target_xyz, target_quat])

        try:
            target_joints, _ = env.ik_solver_6dof(target_pose, site_name=site_name)
            env.simulate_scene(target_joints, gripper_target, num_cycles=1)
        except (np.linalg.LinAlgError, ValueError):
            return True          # IK failure
    return False                 # success


# =============================================================================
# MULTIPROCESSING SIMULATION WORKERS
# =============================================================================
worker_env = None
worker_aligner = None
worker_site_id = None
worker_jaw_qpos_adr = None

def init_worker():
    global worker_env, worker_aligner, worker_site_id, worker_jaw_qpos_adr
    from env.Environment import Environment
    from Models.SAC_Gripper_control import SymmetricCubeAligner
    import mujoco
    worker_env = Environment(render_scene=False, render_roboteye=False)
    worker_aligner = SymmetricCubeAligner()
    worker_site_id = mujoco.mj_name2id(worker_env.model, mujoco.mjtObj.mjOBJ_SITE, "robotgripper")
    worker_jaw_qpos_adr = worker_env.model.joint("robot6").qposadr[0]

def simulate_trajectory_task(args):
    (
        snap_state,
        snapshot_physics,
        snap_waypoints,
        snap_sim_time,
        init_eef_pos,
        init_curve_p1,
        cube_init_pos,
        cube_init_quat,
        cube_body_id,
        site_name,
        dt,
        steps_per_segment,
        trajectory_steps,
        segment_duration
    ) = args

    global worker_env, worker_aligner, worker_site_id, worker_jaw_qpos_adr
    if worker_env is None:
        init_worker()

    worker_env.reset_state(snapshot_physics)

    eval_traj = NodeAlignedTrajectory()
    eval_traj.reset(snap_state)
    eval_traj.current_waypoints = snap_waypoints.copy()
    eval_traj._fit_next_regular_segment()

    cumulative_reward = 0.0
    cumulative_components = {
        "approach": 0.0,
        "jaw_closed": 0.0,
        "grasp": 0.0,
        "upright": 0.0,
        "align": 0.0,
        "cube_xy": 0.0,
        "cube_roll": 0.0,
        "lift": 0.0,
        "force": 0.0,
        "time": 0.0,
        "success": 0.0,
    }
    eval_done = False

    for pred_node in range(trajectory_steps):
        ik_failed = simulate_trajectory_segment(
            worker_env, eval_traj, worker_site_id, site_name, dt, steps_per_segment, cube_body_id,
        )
        if ik_failed:
            break

        eval_state, eval_cube_pos, eval_cube_quat, eval_eef_xyz, \
            eval_eef_quat, eval_aligned = get_geometric_state(
                worker_env, worker_site_id, cube_body_id, worker_jaw_qpos_adr, worker_aligner,
            )
        eval_time = snap_sim_time + (pred_node + 1) * segment_duration

        step_reward, step_components = compute_environment_aware_reward(
            worker_env, eval_cube_pos, eval_cube_quat,
            eval_eef_xyz, eval_eef_quat,
            init_eef_pos, init_curve_p1, eval_state[-1],
            cube_init_pos, cube_init_quat,
            eval_aligned, eval_time,
        )
        cumulative_reward += step_reward
        for k, v in step_components.items():
            cumulative_components[k] += v

        if eval_cube_pos[2] - cube_init_pos[2] > 0.05:
            eval_done = True
            break

    final_state, _, _, _, _, _ = get_geometric_state(
        worker_env, worker_site_id, cube_body_id, worker_jaw_qpos_adr, worker_aligner,
    )

    return cumulative_reward, cumulative_components, final_state, eval_done


# =============================================================================
# MAIN TRAINING PIPELINE
# =============================================================================
def main_training_loop():
    env = Environment(render_scene=False, render_roboteye=False)
    aligner = SymmetricCubeAligner()

    site_name = "robotgripper"
    site_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_SITE, site_name)
    jaw_qpos_adr = env.model.joint("robot6").qposadr[0]

    agent = SACAgent(state_dim=7, action_dim=21)
    buffer = ReplayBuffer(capacity=100000)

    checkpoint_dir = "./checkpoints"
    os.makedirs(checkpoint_dir, exist_ok=True)

    total_episodes = 500
    batch_size = 256
    time_limit = 32.0              # seconds of simulated time per episode

    trajectory_steps = 3
    segment_duration = 0.5         # seconds per trajectory segment
    dt = 0.04                      # policy timestep (25 Hz)
    steps_per_segment = int(round(segment_duration / dt))   # 12 steps (0.48 seconds total per segment)

    print("[Training] Launching trajectory planner training loop...")

    # Initialize persistent CPU simulation pool
    num_workers = 8
    print(f"[Training] Initializing simulation pool with {num_workers} processes...")
    pool = multiprocessing.Pool(processes=num_workers, initializer=init_worker)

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
            env.setclose_to_cube(radius=0.03, gripper_action=1.74533)
        except Exception:
            continue

        # Capture initial geometric state
        current_state, cube_init_pos, cube_init_quat, eef_xyz, eef_quat, _ = (
            get_geometric_state(env, site_id, cube_body_id, jaw_qpos_adr, aligner)
        )

        # Episode-constant reward anchors
        init_eef_pos = eef_xyz.copy()
        
        init_rot_matrix = R.from_quat(eef_quat).as_matrix()
        init_neg_z = init_rot_matrix @ np.array([0, 0, -1])
        init_pos_y = init_rot_matrix @ np.array([0, 1, 0])
        
        # Precompute Bezier control point P1 (1cm out in -Z and +Y)
        init_curve_p1 = init_eef_pos + (init_neg_z * 0.01) + (init_pos_y * 0.01)

        # --- Initial trajectory from (untrained) network ---
        noisy_state = add_observation_noise(current_state)
        raw_action = agent.select_action(noisy_state, evaluate=False)
        scaled_deltas = scale_trajectory_action(raw_action)
        current_waypoints = decode_trajectory_waypoints(current_state, scaled_deltas)

        sim_time = 0.0
        episode_done = False
        episode_reward = 0.0
        episode_components_history = []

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
                    env, traj_manager, site_id, site_name, dt, steps_per_segment, cube_body_id,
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
            evaluated_by_snap = [[] for _ in range(len(snapshots))]

            if len(snapshots) > 0:
                # 1. Batch observation and network prediction
                # Sample 5 trajectories per snapshot (reduced from 50)
                num_samples = 5
                flat_snapshots = []
                noisy_states = []
                for snap in snapshots:
                    for _ in range(num_samples):
                        flat_snapshots.append(snap)
                        noisy_states.append(add_observation_noise(snap["state"]))
                
                batch_noisy_states = np.array(noisy_states)
                batch_raw_actions = agent.select_action_batch(batch_noisy_states, evaluate=False)

                # Prepare task args for parallel simulation
                tasks = []
                for idx, snap in enumerate(flat_snapshots):
                    snap_raw_action = batch_raw_actions[idx]
                    snap_scaled_deltas = scale_trajectory_action(snap_raw_action)
                    snap_waypoints = decode_trajectory_waypoints(
                        snap["state"], snap_scaled_deltas,
                    )
                    
                    task_args = (
                        snap["state"],
                        snap["physics"],
                        snap_waypoints,
                        snap["sim_time"],
                        init_eef_pos,
                        init_curve_p1,
                        cube_init_pos,
                        cube_init_quat,
                        cube_body_id,
                        site_name,
                        dt,
                        steps_per_segment,
                        trajectory_steps,
                        segment_duration
                    )
                    tasks.append((snap_waypoints, task_args))

                # Dispatch simulation tasks in parallel
                sim_results = pool.map(simulate_trajectory_task, [t[1] for t in tasks])

                for idx, (cumulative_reward, cumulative_components, final_state, eval_done) in enumerate(sim_results):
                    snap_idx = idx // num_samples
                    snap = flat_snapshots[idx]
                    
                    noisy_snap_state = batch_noisy_states[idx]
                    snap_raw_action = batch_raw_actions[idx]
                    snap_waypoints = tasks[idx][0]

                    buffer.push(
                        noisy_snap_state, snap_raw_action,
                        cumulative_reward, final_state, eval_done,
                    )

                    evaluated_by_snap[snap_idx].append({
                        "snapshot":  snap,
                        "waypoints": snap_waypoints,
                        "reward":    cumulative_reward,
                        "components": cumulative_components,
                    })

            # ========== PHASE 3: pick random entry-point as new main trajectory ==========
            has_evaluated = any(len(candidates) > 0 for candidates in evaluated_by_snap)
            if not has_evaluated:
                break

            valid_snap_indices = [i for i, candidates in enumerate(evaluated_by_snap) if len(candidates) > 0]
            if len(valid_snap_indices) == 0:
                break
            
            chosen_snap_idx = random.choice(valid_snap_indices)
            candidates = evaluated_by_snap[chosen_snap_idx]

            # Pick the best performing candidate trajectory for that snapshot
            chosen = max(candidates, key=lambda x: x["reward"])
            env.reset_state(chosen["snapshot"]["physics"])

            current_state    = chosen["snapshot"]["state"].copy()
            current_waypoints = chosen["waypoints"].copy()
            sim_time          = chosen["snapshot"]["sim_time"]
            episode_reward   += chosen["reward"]
            episode_components_history.append(chosen["components"])

            # Calculate time delta and update the progress bar metrics
            time_advanced = sim_time - prev_sim_time
            pbar.update(time_advanced)
            pbar.set_postfix({
                "reward": f"{episode_reward:.2f}",
                "buffer": len(buffer)
            })

            # ========== PHASE 4: train from replay buffer ==========
            if len(buffer) > batch_size:
                for _ in range(48):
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

        if len(episode_components_history) > 0:
            print("-" * 65)
            print(f"Reward Component Breakdown for Episode {episode:03d}:")
            print(f"{'Component':<15} | {'Accumulated':<12} | {'Max Segment':<12} | {'Mean Segment':<12}")
            print("-" * 65)
            keys = [
                "approach", "jaw_closed", "grasp", "upright", "align",
                "cube_xy", "cube_roll", "lift", "force", "time", "success"
            ]
            for k in keys:
                vals = [comp[k] for comp in episode_components_history]
                accumulated = sum(vals)
                max_val = max(vals)
                mean_val = np.mean(vals)
                print(f"{k:<15} | {accumulated:>12.4f} | {max_val:>12.4f} | {mean_val:>12.4f}")
            print("-" * 65)

        if (episode + 1) % 5 == 0:
            torch.save(
                agent.actor.state_dict(),
                os.path.join(checkpoint_dir, f"traj_actor_{episode + 1:03d}.pth"),
            )
            torch.save(
                agent.critic.state_dict(),
                os.path.join(checkpoint_dir, f"traj_critic_{episode + 1:03d}.pth"),
            )
            print(f"[Checkpoint] Saved at episode {episode + 1}")

    print("[Training] Shutting down simulation pool...")
    pool.close()
    pool.join()
    print("[Training] Pool shut down complete.")


if __name__ == "__main__":
    main_training_loop()