# -*- coding: utf-8 -*-
"""
Reward Function for Trajectory Planner.
"""

import numpy as np
from scipy.spatial.transform import Rotation as R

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

    # Gaussian At-Cube Intensity (Narrow: 5mm for grasping, Wide: 4cm for alignment)
    intensity_narrow = np.exp(-(distance_to_target / 0.005) ** 2)
    intensity_wide   = np.exp(-(distance_to_target / 0.04) ** 2)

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
    
    raw_reward_approach = -150.0 * distance_to_target - 500.0 * (np.clip(distance_to_target, 0.0, 0.15) ** 2)
    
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
 
    # 3. Gripper Control (Exponentially Gated by narrow 5mm envelope)
    penalty_jaw_closed = -2.0 * (1.74533 - current_jaw_position) * (1.0 - intensity_narrow)
    reward_grasp = 20.0 * (1.74533 - current_jaw_position) * intensity_narrow
 
    # 4. Orientation & Alignment (Ungated to prevent hover traps and maintain continuous gradient)
    reward_upright = 1.0 * np.dot(y_axis, [0, 0, -1])
    
    dot_prod = np.clip(np.abs(np.sum(aligned_cube_quat * current_eef_quat)), 0.0, 1.0)
    theta_error = 2.0 * np.arccos(dot_prod)
    reward_align = -1.0 * theta_error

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
    actuator_forces = env.data.actuator_force.copy()
    arm_forces = actuator_forces[:5]
    jaw_force = actuator_forces[5]
    # Penalize arm torques normally, but jaw torque only very slightly (5% of its squared value)
    penalty_force = -0.001 * (np.sum(np.square(arm_forces)) + 0.05 * np.square(jaw_force))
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
