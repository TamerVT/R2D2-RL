# -*- coding: utf-8 -*-
"""
Trajectory Planner Training Loop

Trains a SAC agent that receives a noisy 7-D relative observation at a
trajectory node and predicts 3 new waypoints (21-D action).  During each
training loop iteration the current best trajectory is executed in the main
environment and a snapshot (physics state + geometric state) is captured at
each of the 3 waypoint boundaries.  The network is then queried at every
snapshot to generate candidate actions; those candidates are simulated in
parallel worker processes and the resulting (noisy_state, action,
cumulative_reward, noisy_next_state, done) tuples are pushed to the replay
buffer.  After all candidates are evaluated the globally best (snapshot,
action) pair is selected greedily as the new main trajectory, advancing the
simulation forward through the episode.  SAC gradient updates are performed
after every planning iteration.

Key design decisions:
- Both state AND next_state in the buffer are noisy observations so that the
  Bellman target is internally consistent.
- gamma = 0.97 ≈ 0.99^3 because each buffer entry spans a full 3-segment
  (1.5 s) trajectory, not a single time-step.
- target_entropy = -0.5 * action_dim to prevent premature entropy collapse.
- Greedy snapshot selection ensures monotone within-episode progress.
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
import glob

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
    cube_initial_quat, aligned_cube_quat, time_elapsed, fixed_target_grasp_pos,
):
    """Dense hybrid reward with environment-aware kinematic residuals."""
    rotation_matrix = R.from_quat(current_eef_quat).as_matrix()
    y_axis = rotation_matrix @ np.array([0, 1, 0])
    jaw_axis = rotation_matrix @ np.array([0, 0, 1])

    # 1. Pre-computations & Target Grasp Offset
    # Use fixed_target_grasp_pos (computed once at episode start) for approach/tunnel
    # so the target doesn't shift with gripper orientation during exploration.
    distance_to_target = np.linalg.norm(current_eef_pos - fixed_target_grasp_pos)

    # Gaussian At-Cube Intensity
    at_cube_intensity = np.exp(-(distance_to_target / 0.04) ** 2)

    # 2. Straight Approach Tunnel & Pull (Gated by distance)
    p0 = init_eef_pos
    p2 = fixed_target_grasp_pos
    
    # Calculate normal deviation from the straight approach axis (p0 to p2)
    v = p2 - p0
    v_norm = np.linalg.norm(v)
    if v_norm > 1e-8:
        v_hat = v / v_norm
        w = current_eef_pos - p0
        normal_deviation = np.linalg.norm(w - np.dot(w, v_hat) * v_hat)
    else:
        normal_deviation = np.linalg.norm(current_eef_pos - p0)
    
    raw_reward_approach = -20.0 * distance_to_target - 100.0 * (np.clip(distance_to_target, 0.0, 0.15) ** 2)
    
    # Clip normal_deviation to 0.25 to prevent quadratic explosion 
    # when the untrained network randomly flails the arm away from the table.
    raw_penalty_tunnel = -50.0 * (np.clip(normal_deviation, 0.0, 0.25) ** 2)
    
    # [FIX] The network's 7D state only knows the current relative distance to the cube.
    # It has no memory of `init_eef_pos` (where it started the episode).
    # Therefore, the "tunnel" is completely invisible to the agent. Penalizing it for
    # leaving an invisible tunnel creates massive, unexplainable variance.
    # The `distance_to_target` penalty already encourages the shortest path (a straight line).
    raw_penalty_tunnel = 0.0
    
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
    mujoco.mj_forward(env.model, env.data)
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
MAX_TRANSLATION_DELTA = 0.01    # metres per waypoint delta
MAX_ROTATION_DELTA    = 0.1     # radians per waypoint delta
MAX_GRIPPER_DELTA     = 0.2     # jaw position units per waypoint delta


def add_observation_noise(state, pos_noise_std=0.005, rot_noise_std=0.002):
    """Synthetic noise simulating visual-head prediction errors.

    Position noise  ≈ ±1 mm   (1-sigma)
    Rotation noise  ≈ ±0.1°  (1-sigma)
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
        segment_duration,
        fixed_target_grasp_pos,
    ) = args

    global worker_env, worker_aligner, worker_site_id, worker_jaw_qpos_adr
    if worker_env is None:
        init_worker()

    worker_env.reset_state(snapshot_physics)

    eval_traj = NodeAlignedTrajectory(trajectory_steps=trajectory_steps, segment_duration=segment_duration)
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
            eval_aligned, eval_time, fixed_target_grasp_pos,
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

    # Search for latest compatible checkpoint to resume training
    start_episode = 0
    min_buffer_size = 10000
    
    actor_files = glob.glob(os.path.join(checkpoint_dir, "traj_actor_*.pth"))
    if actor_files:
        # Sort files by episode number in descending order
        def get_episode_num(filepath):
            try:
                filename = os.path.basename(filepath)
                return int(filename.split("_")[-1].split(".")[0])
            except Exception:
                return -1
        actor_files.sort(key=get_episode_num, reverse=True)
        
        # Find the highest compatible checkpoint
        for filepath in actor_files:
            ep = get_episode_num(filepath)
            critic_path = os.path.join(checkpoint_dir, f"traj_critic_{ep:03d}.pth")
            if os.path.exists(critic_path):
                try:
                    state_dict = torch.load(filepath, map_location="cpu")
                    compatible = True
                    for k, v in state_dict.items():
                        if k in agent.actor.state_dict():
                            if list(v.shape) != list(agent.actor.state_dict()[k].shape):
                                compatible = False
                                break
                        else:
                            compatible = False
                            break
                    
                    if compatible:
                        agent.actor.load_state_dict(torch.load(filepath, map_location=device))
                        agent.critic.load_state_dict(torch.load(critic_path, map_location=device))
                        agent.critic_target.load_state_dict(torch.load(critic_path, map_location=device))
                        start_episode = ep
                        min_buffer_size = 1000 # Start training quickly since the model is pre-trained
                        print(f"[Training] Resuming training from episode {start_episode} using checkpoint {filepath}")
                        break
                except Exception as e:
                    print(f"[Training] Mismatch or error loading {filepath}: {e}")
                    continue

    if start_episode == 0:
        print("[Training] No compatible checkpoint found. Starting training from scratch.")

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

    for episode in range(start_episode, total_episodes):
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
        init_jaw_axis = init_rot_matrix @ np.array([0, 0, 1])
        init_y_axis = init_rot_matrix @ np.array([0, 1, 0])
        
        # Fixed target grasp position using the initial gripper orientation.
        # This prevents the approach target from shifting as the gripper rotates.
        init_fingertip_offset = (init_jaw_axis * 0.03) - (init_y_axis * 0.01)
        fixed_target_grasp_pos = cube_init_pos - init_fingertip_offset
        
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
        episode_components = {}
        train_metrics = []

        # Initialize the progress bar tracking sim_time up to time_limit
        pbar = tqdm(initial=sim_time, total=time_limit, desc=f"Episode {episode:03d}", unit="s")

        # ======================== MAIN LOOP ========================
        while sim_time < time_limit and not episode_done:
            # Cache the simulation time before this iteration updates it
            prev_sim_time = sim_time

            # ========== PHASE 1: simulate current trajectory, collect snapshots ==========
            traj_manager = NodeAlignedTrajectory(trajectory_steps=trajectory_steps, segment_duration=segment_duration)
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

                # --- NEW: Calculate the ACTUAL physical reward experienced by the environment ---
                physical_state, phys_cube_pos, phys_cube_quat, phys_eef_xyz, \
                    phys_eef_quat, phys_aligned = get_geometric_state(
                        env, site_id, cube_body_id, jaw_qpos_adr, aligner,
                    )
                phys_sim_time = sim_time + (node_idx + 1) * segment_duration
                
                phys_step_reward, phys_step_components = compute_environment_aware_reward(
                    env, phys_cube_pos, phys_cube_quat,
                    phys_eef_xyz, phys_eef_quat,
                    init_eef_pos, init_curve_p1, physical_state[-1],
                    cube_init_pos, cube_init_quat,
                    phys_aligned, phys_sim_time, fixed_target_grasp_pos,
                )
                episode_reward += phys_step_reward
                episode_components_history.append(phys_step_components)
                for k, v in phys_step_components.items():
                    episode_components[k] = episode_components.get(k, 0.0) + v
                # -----------------------------------------------------------------------------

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
                        segment_duration,
                        fixed_target_grasp_pos,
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

                    # The state stored in the buffer is a noisy observation (noisy_snap_state).
                    # next_state must also be noisy so both sides of the Bellman target
                    # come from the same distribution.  Storing clean final_state while
                    # state is noisy causes the critic to learn from two different
                    # distributions, making Q-value estimates unstable.
                    noisy_final_state = add_observation_noise(final_state)
                    buffer.push(
                        noisy_snap_state, snap_raw_action,
                        cumulative_reward, noisy_final_state, eval_done,
                    )

                    evaluated_by_snap[snap_idx].append({
                        "snapshot":  snap,
                        "waypoints": snap_waypoints,
                        "reward":    cumulative_reward,
                        "components": cumulative_components,
                    })

            # ========== PHASE 3: advance from the globally best snapshot+action ==========
            # Flatten all candidates across all snapshots and pick the one with max reward.
            # This ensures the main trajectory always makes forward progress rather than
            # randomly restarting from an earlier snapshot.
            best_candidate = None
            best_reward = -np.inf
            for snap_i, candidates in enumerate(evaluated_by_snap):
                for cand in candidates:
                    if cand["reward"] > best_reward:
                        best_reward = cand["reward"]
                        best_candidate = cand

            if best_candidate is None:
                # All candidates failed (e.g. IK failures in workers) — end episode
                break

            chosen = best_candidate
            env.reset_state(chosen["snapshot"]["physics"])

            current_state    = chosen["snapshot"]["state"].copy()
            current_waypoints = chosen["waypoints"].copy()
            # The snapshot records the sim_time at which it was captured (after
            # Phase 1 segments).  The chosen candidate ALSO simulated trajectory_steps
            # segments forward from that snapshot.  To avoid time going backward when
            # greedy selection picks an early snapshot, we advance sim_time by the
            # full trajectory duration from whatever snapshot was chosen.
            sim_time = chosen["snapshot"]["sim_time"] + trajectory_steps * segment_duration

            # Calculate time delta and update the progress bar metrics
            time_advanced = sim_time - prev_sim_time
            pbar.update(time_advanced)
            pbar.set_postfix({
                "reward": f"{episode_reward:.2f}",
                "buffer": len(buffer)
            })

            # ========== PHASE 4: train from replay buffer ==========
            if len(buffer) > min_buffer_size:
                for _ in range(48):
                    metrics = agent.train_step(buffer, batch_size)
                    if metrics is not None:
                        train_metrics.append(metrics)
                if len(train_metrics) > 0:
                    agent.update_target_network()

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
            # Total reward per segment (sum of all components)
            totals = [sum(comp[k] for k in keys) for comp in episode_components_history]
            print(f"{'TOTAL':<15} | {sum(totals):>12.4f} | {max(totals):>12.4f} | {np.mean(totals):>12.4f}")
            print("-" * 65)

        # Print neural network health diagnostics (only when training is active)
        if len(train_metrics) > 0:
            avg_critic = np.mean([m["critic_loss"] for m in train_metrics])
            avg_actor = np.mean([m["actor_loss"] for m in train_metrics])
            final_alpha = train_metrics[-1]["alpha"]
            avg_q = np.mean([m["mean_q"] for m in train_metrics])
            print(
                f"[NN Health] Critic Loss: {avg_critic:.4f} | "
                f"Actor Loss: {avg_actor:.4f} | "
                f"Alpha: {final_alpha:.6f} | "
                f"Mean Q: {avg_q:.4f}"
            )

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