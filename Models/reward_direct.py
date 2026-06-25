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



def get_local_target_error(cube_pos, aligned_cube_quat, eef_pos, eef_quat, half_side=0.01, y_offset=-0.001):
    """
    Calculates the relative position and rotation error in the end-effector's frame.
    
    Returns:
        delta_pos_ee: (3,) np.ndarray [dx, dy, dz] in the end-effector frame.
        delta_rotvec_ee: (3,) np.ndarray [rx, ry, rz] in the end-effector frame.
    """
    # 1. Project the local -z axis and y axis of the aligned cube into WCS
    r_aligned_cube = R.from_quat(aligned_cube_quat)
    local_z_in_wcs = r_aligned_cube.apply(np.array([0.0, 0.0, -1.0]))
    local_y_in_wcs = r_aligned_cube.apply(np.array([0.0, 1.0, 0.0]))
    
    # Move along those axes to get the target position in WCS
    target_pos_wcs = cube_pos + (half_side * local_z_in_wcs) + (y_offset * local_y_in_wcs)
    
    # 2. Get the relative position delta in WCS
    delta_pos_wcs = target_pos_wcs - eef_pos
    
    # 3. Project the WCS position delta onto the End Effector's local frame
    rotation_matrix = R.from_quat(eef_quat).as_matrix()
    delta_pos_ee = rotation_matrix.T @ delta_pos_wcs
    
    # 4. Get the orientation difference in the End Effector's local frame
    r_eef = R.from_quat(eef_quat)
    rel_rot = r_eef.inv() * r_aligned_cube
    delta_rotvec_ee = rel_rot.as_rotvec()
    
    return delta_pos_ee, delta_rotvec_ee

def check_cube_contacts(env):
    """
    Checks if there are active contacts between any cube geom and either
    the static fingertip or the moving jaw fingertip.
    
    Returns:
        is_jaw_contact (bool): True if the moving jaw fingertip is touching a cube.
        is_finger_contact (bool): True if the static fingertip is touching a cube.
    """
    import mujoco
    
    is_finger_contact = False
    is_jaw_contact = False
    
    for i in range(env.data.ncon):
        con = env.data.contact[i]
        
        g1_name = mujoco.mj_id2name(env.model, mujoco.mjtObj.mjOBJ_GEOM, con.geom1) or ""
        g2_name = mujoco.mj_id2name(env.model, mujoco.mjtObj.mjOBJ_GEOM, con.geom2) or ""
        
        g1_is_cube = "cube" in g1_name.lower()
        g2_is_cube = "cube" in g2_name.lower()
        
        if g1_is_cube or g2_is_cube:
            other_geom_name = g2_name if g1_is_cube else g1_name
            other_geom_name_lower = other_geom_name.lower()
            if "static_fingertip" in other_geom_name_lower:
                is_finger_contact = True
            elif "moving_fingertip" in other_geom_name_lower:
                is_jaw_contact = True
                
    return is_jaw_contact, is_finger_contact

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
    old_jaw_pos = None,
    ik_residual = None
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
    delta_pos_ee, delta_rotvec_ee = get_local_target_error(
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
    jaw_closed = -0.02 * (1.74533 - jaw_position) * (1.0 - intensity_wide)

    # calculate the grasp reward as delta from old position, but then gate it with cube intensities
    if old_jaw_pos is not None:
        grasp_delta = old_jaw_pos - jaw_position
        if grasp_delta < 0.0:
            grasp_delta *= 3.0  # penalize opening more heavily than rewarding closing
    else:
        grasp_delta = 0.0
    grasp = 0.5 * grasp_delta * intensity_wide
    grasp += 5.0 * grasp_delta * intensity_narrow
    grasp *= 8.0
    grasp += 5.0 * (1.74533 - jaw_position) * intensity_narrow

    jaw_contact, finger_contact = check_cube_contacts(env)
    # Orientation components
    upright = 0.02 * np.dot(finger_axis, [0.0, 0.0, -1.0])

    align = -2.0 * np.linalg.norm(delta_rotvec_ee)
    align *= 0.08

    # Lift constraints & penalties
    z_delta = cube_pos[2] - cube_init_pos[2]
    if z_delta < 0.0:
        z_delta *= 3.0
    intensity_lift = np.exp(-(z_delta / 0.018) ** 2)
    cube_xy_distance = np.linalg.norm(cube_pos[:2] - cube_init_pos[:2])
    cube_xy = -5.0 * max(0.0, cube_xy_distance - 0.01)**2*(1.0 - intensity_lift)

    # Calculate cube tilt relative to initial orientation (in degrees)
    euler_angles = np.abs(
        (R.from_quat(cube_init_quat).inv() * R.from_quat(cube_quat))
        .as_euler("xyz", degrees=True)
    )
    tilt_x = np.min([euler_angles[0] % 90, 90 - (euler_angles[0] % 90)])
    tilt_y = np.min([euler_angles[1] % 90, 90 - (euler_angles[1] % 90)])
    cube_roll = -0.02 * (tilt_x + tilt_y) * intensity_lift

    lift = 0.2 * max(0.0, z_delta) + 1.0 * (1.0 - intensity_lift)
    success = 0.0

    if z_delta > 0.018:
        lift += 2.0 * z_delta
    if z_delta > 0.05:
        success += 1000.0

    # Global Penalties
    actuator_forces = env.data.actuator_force.copy()
    arm_forces = actuator_forces[:5]
    jaw_force = actuator_forces[5]
    # Penalize arm torques normally, but jaw torque only very slightly
    penalty_force = -0.001 * (np.sum(np.square(arm_forces)) + 0.05 * np.square(jaw_force))
    penalty_time = -1.0 * time_elapsed

    # Unreachable state penalty (Action Tracking Penalty)
    action_penalty = 0.0
    if ik_residual is not None:
        trans_error = ik_residual.get("position_error_m", 0.0)
        rot_error = ik_residual.get("rotation_error_rad", 0.0)
        
        # Only penalize gross unreachable states (e.g. outside workspace)
        # The 5-DOF arm cannot perfectly track arbitrary 6D poses, so small IK residuals are guaranteed.
        # We add a deadzone so we don't punish the network for the arm's kinematic deficiency.
        if trans_error > 0.01:
            action_penalty -= 150.0 * (trans_error - 0.01)
        if rot_error > 0.2:
            action_penalty -= 15.0 * (rot_error - 0.2)

    grasp += 0.5 if jaw_contact and finger_contact and jaw_force < - 0.5 else 0.0
    total_reward = (
        approach + approach_sq +
        jaw_closed +
        grasp +
        upright +
        align +
        lift + success +
        cube_xy + cube_roll +
        penalty_time + penalty_force +
        action_penalty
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
        "force": penalty_force,
        "time": penalty_time,
        "success": success,
        "action_penalty": action_penalty
    }
    return total_reward, components
