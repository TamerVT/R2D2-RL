# -*- coding: utf-8 -*-
"""
Reward Function for Direct-Action PPO.
"""

import numpy as np
from scipy.spatial.transform import Rotation as R


# Precompute the 24 unique rotational symmetries of a cube
_STEPS = [0, 90, 180, 270]
_SYM_QUATS = []
_SEEN = set()
for _x in _STEPS:
    for _y in _STEPS:
        for _z in _STEPS:
            _r = R.from_euler('xyz', [_x, _y, _z], degrees=True)
            _q = _r.as_quat()
            _q_key = tuple(np.round(_q, decimals=4))
            if _q_key not in _SEEN:
                _SEEN.add(_q_key)
                _SYM_QUATS.append(_q)
_SYM_QUATS = np.array(_SYM_QUATS)
_SYM_ROTATIONS = R.from_quat(_SYM_QUATS)


def get_closest_symmetry(q_cube, q_target):
    """
    Finds the cube symmetry mapping that minimizes the angular error 
    relative to the target orientation in a vectorized manner.
    """
    r_cube = R.from_quat(q_cube)
    # Perform vectorized multiplication (broadcasting 1 x 24 rotations)
    r_candidates = r_cube * _SYM_ROTATIONS
    q_candidates = r_candidates.as_quat()
    
    # Compute dot products with q_target in a vectorized way
    dot_products = np.abs(np.sum(q_candidates * q_target, axis=1))
    best_idx = np.argmax(dot_products)
    
    return q_candidates[best_idx]



def get_local_target_error(cube_pos, aligned_cube_quat, eef_pos, eef_quat, half_side=0.01):
    """
    Calculates the relative position and rotation error in the end-effector's frame.
    
    Returns:
        delta_pos_ee: (3,) np.ndarray [dx, dy, dz] in the end-effector frame.
        delta_euler_ee: (3,) np.ndarray [d_roll, d_pitch, d_yaw] in the end-effector frame.
    """
    # 1. Project the local -z axis of the aligned cube into WCS
    r_aligned_cube = R.from_quat(aligned_cube_quat)
    local_z_in_wcs = r_aligned_cube.apply(np.array([0.0, 0.0, -1.0]))
    
    # Move 0.01 (half_side) along that axis to get the target position in WCS
    target_pos_wcs = cube_pos + (half_side * local_z_in_wcs)
    
    # 2. Get the relative position delta in WCS
    delta_pos_wcs = target_pos_wcs - eef_pos
    
    # 3. Project the WCS position delta onto the End Effector's local frame
    rotation_matrix = R.from_quat(eef_quat).as_matrix()
    delta_pos_ee = rotation_matrix.T @ delta_pos_wcs
    
    # 4. Get the orientation difference in the End Effector's local frame
    r_eef = R.from_quat(eef_quat)
    rel_rot = r_eef.inv() * r_aligned_cube
    delta_euler_ee = rel_rot.as_euler('xyz')
    
    return delta_pos_ee, delta_euler_ee



def compute_reward(
    env,
    cube_pos,
    cube_quat,
    eef_pos,
    eef_quat,
    jaw_position,
    cube_init_pos,
    cube_init_quat,
    time_elapsed,
):
    """Simplified reward function for direct 7-D actions."""
    # 1. Orientation axes
    rotation_matrix = R.from_quat(eef_quat).as_matrix()
    finger_axis = rotation_matrix @ np.array([0.0, 1.0, 0.0])  # gripper approach direction
    jaw_axis = rotation_matrix @ np.array([0.0, 0.0, 1.0]) # jaw spread direction

    # We receive the current state of the cube position in world coordinates. The first thing
    # we need to do is to align that cube with our gripper, which means rotating the cube's
    # frame to match the gripper's frame as closesly as possible. We have the function
    # aligner.get_closest_symmetry(cube_quat_scipy, eef_quat_scipy) which returns
    # a phantom cube which is rotated but has the same position. Since the end effector
    # position / state is the fingertip of the end effector, we need to add an offset to
    # the target position to account for the distance of the cube's center and its border.
    # But because the cube is already aligned (i.e. the cube is always approached from its 
    # negative z - axis), we can hardcode this directly. Since the aligned cube is in world
    # coordinates, we just shift its absolute position in the -z direction by half of the side
    # length of the cube.

    # Align the cube's reference frame:
    aligned_cube_quat = get_closest_symmetry(cube_quat, eef_quat)
    # compute the deltas in the end effector frame 
    delta_pos_ee, delta_euler_ee = get_local_target_error(
        cube_pos, aligned_cube_quat, 
        eef_pos, eef_quat, half_side=0.01
    )

    dist_to_target = np.linalg.norm(delta_pos_ee)

    # Gaussian at-cube intensity. a wide gate and a accurate gate.
    intensity_wide = np.exp(-(dist_to_target/0.02)**2)
    intensity_narrow = np.exp(-(dist_to_target / 0.001) ** 2)


    # Approach components. one linear + 1 quadratic. Quadratic will be large
    # far away from the object, pulling the agent to the object. linear will be
    # large close to the object, giving a fine control. 
    approach = -10.0 * dist_to_target
    approach_sq = -10.0 * (dist_to_target) ** 2

    # Gripper Control
    jaw_closed = -0.5 * (1.74533 - jaw_position) * (1.0 - intensity_wide)
    grasp = 0.5 * (1.74533 - jaw_position) * intensity_wide
    grasp += 5.0 * (1.74533 - jaw_position) * intensity_narrow

    # Orientation components
    upright = 0.2 * np.dot(finger_axis, [0.0, 0.0, -1.0])

    align = -0.1 * np.linalg.norm(delta_euler_ee)
    align *= 5.0 * intensity_wide # penalize misalignment once the ee gets closer to the cube

    # Lift constraints & penalties
    z_delta = cube_pos[2] - cube_init_pos[2]
    intensity_lift = np.exp(-(max(0.0, z_delta) / 0.018) ** 2)
    cube_xy_distance = np.linalg.norm(cube_pos[:2] - cube_init_pos[:2])
    cube_xy = -5.0 * max(0.0, cube_xy_distance - 0.01)

    # Calculate cube tilt relative to initial orientation (in degrees)
    euler_angles = np.abs(
        (R.from_quat(cube_init_quat).inv() * R.from_quat(cube_quat))
        .as_euler("xyz", degrees=True)
    )
    tilt_x = np.min([euler_angles[0] % 90, 90 - (euler_angles[0] % 90)])
    tilt_y = np.min([euler_angles[1] % 90, 90 - (euler_angles[1] % 90)])
    cube_roll = -0.02 * (tilt_x + tilt_y) * intensity_lift

    lift = 0.2 * max(0.0, z_delta) + 10.0 * (1.0 - intensity_lift)
    success = 0.0

    if z_delta > 0.018:
        lift = 20.0 * z_delta

    if z_delta > 0.05:
        success = 30.0

    # Global Penalties
    actuator_torques = env.data.qfrc_actuator[:-1].copy()
    force = -0.0005 * np.sum(np.square(actuator_torques))
    time_pen = -0.005 * time_elapsed

    total_reward = (
        approach + approach_sq + jaw_closed + grasp + upright + align +
        cube_xy + cube_roll + lift + success + force + time_pen
    )

    components = {
        "approach": approach + approach_sq,
        "jaw_closed": jaw_closed,
        "grasp": grasp,
        "upright": upright,
        "align": align,
        "cube_xy": cube_xy,
        "cube_roll": cube_roll,
        "lift": lift,
        "force": force,
        "time": time_pen,
        "success": success,
    }

    return total_reward, components
