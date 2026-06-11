# env/light_utils.py
import time
import numpy as np
import mujoco
from pathlib import Path
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

def randomize_lights_method(self, n_lights: int = 3):
    """Procedural domain randomization for scene lighting.
    
    Hardcodes visual variation parameters to prevent configuration bloat.
    """
    m = self.model
    d = self.data
    rng = np.random.default_rng()

    if m.nlight == 0:
        print("[randomize_lights] WARNING: Model has 0 lights. Nothing to randomize.")
        return

    # 1) Hardcoded Domain Randomization Boundaries
    radius_xy = (0.2, 1.2)
    height = (0.5, 2.0)
    diffuse_range = (0.5, 0.7)
    ambient_range = (0.02, 0.08)
    specular_range = (0.2, 0.4)
    target = (0.0, 0.0, 0.0)
    allow_spotlights = True

    # 2) Disable default headlight to let custom shadows look rich
    if hasattr(m, "vis") and hasattr(m.vis, "headlight"):
        m.vis.headlight.active = 0
        m.vis.headlight.ambient[:] = 0.0
        m.vis.headlight.diffuse[:] = 0.0

    # 3) Turn off all previous light memory allocations
    m.light_active[:] = 0

    # 4) Select subset of lights to shuffle
    n = min(n_lights, m.nlight)
    idxs = np.arange(m.nlight)
    rng.shuffle(idxs)
    idxs = idxs[:n]

    tgt = np.array(target, dtype=float)

    # Realistic color profiles
    color_profiles = [
        np.array([1.0, 0.95, 0.88]), # Soft Warm Sunlight
        np.array([0.85, 0.92, 1.0]), # Cool Skylight / Laboratory LED
        np.array([1.0, 0.80, 0.50]), # Heavy Tungsten / Halogen
    ]

    for i in idxs:
        # Position Sampling (Cylindrical Coordinates)
        r = rng.uniform(*radius_xy)
        ang = rng.uniform(0, 2 * np.pi)
        pos = np.array([r * np.cos(ang), r * np.sin(ang), rng.uniform(*height)], dtype=float)

        # Vector pointing at center workspace target
        direction = (tgt - pos)
        direction /= (np.linalg.norm(direction) + 1e-8)
        direction += rng.uniform(-0.05, 0.05, size=3) # Slight asymmetric perturbation
        direction /= np.linalg.norm(direction)

        # Color Jitter and Scale Sampling
        if rng.random() < 0.15:
            base_color = rng.uniform(0.4, 1.0, size=3)
        else:
            base_color = rng.choice(color_profiles)
        
        color_jitter = rng.uniform(0.8, 1.2, size=3)
        final_color = np.clip(base_color * color_jitter, 0.0, 1.0)

        diffuse_scale = rng.uniform(*diffuse_range)
        ambient_scale = rng.uniform(*ambient_range)
        specular_scale = rng.uniform(*specular_range)

        # Assign values directly to MuJoCo structural memory blocks
        m.light_pos[i] = pos
        m.light_dir[i] = direction
        m.light_diffuse[i] = diffuse_scale * final_color
        m.light_ambient[i] = ambient_scale * final_color
        m.light_specular[i] = specular_scale * final_color
        m.light_active[i] = 1
        m.light_castshadow[i] = 1 if rng.random() < 0.85 else 0

        # Type Selection (Directional vs Point vs Spotlight)
        light_type_roll = rng.random()
        if light_type_roll < 0.35:
            m.light_directional[i] = 1
        elif light_type_roll < 0.70 or not allow_spotlights:
            m.light_directional[i] = 0
            m.light_attenuation[i] = np.array([1.0, rng.uniform(0.5, 2.0), rng.uniform(0.2, 1.5)])
            m.light_cutoff[i] = 180.0
        else:
            m.light_directional[i] = 0
            m.light_attenuation[i] = np.array([1.0, rng.uniform(0.2, 1.0), 0.0])
            m.light_cutoff[i] = rng.uniform(15.0, 45.0)
            m.light_exponent[i] = rng.uniform(5.0, 40.0)

    # Synchronize tracking matrices before any rendering pipeline reads
    mujoco.mj_forward(m, d)
    

def ik_solver_6dof_method(
    self,
    target_pose,
    target_vel=None,
    site_name="robotgripper",
    max_iter=60,
    tol=0.005,
    control_dt=0.02,
    velocity_weight=1.0,
):
    """
    Iterative 5-DoF IK with velocity-aware lookahead for the SO-101 robot arm.
    Handles 6-DoF targets via a Damped Least Squares compromise.

    target_pose:
        [x, y, z, qx, qy, qz, qw]
    target_vel:
        Optional trajectory derivative: [vx, vy, vz, qx_dot, qy_dot, qz_dot, qw_dot]
    """
    site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, site_name)
    target_pose = np.asarray(target_pose, dtype=float)

    target_xyz = target_pose[:3].copy()
    target_quat = target_pose[3:7].copy()

    # Normalize target quaternion
    quat_norm = np.linalg.norm(target_quat)
    if quat_norm > 1e-8:
        target_quat /= quat_norm

    # ------------------------------------------------------------------
    # 1. Velocity-Aware Lookahead Calculations
    # ------------------------------------------------------------------
    if target_vel is not None:
        target_vel = np.asarray(target_vel, dtype=float)
        target_xyz_dot = target_vel[:3]
        target_quat_dot = target_vel[3:7]

        lookahead_xyz = target_xyz + velocity_weight * target_xyz_dot * control_dt
        lookahead_quat = target_quat + velocity_weight * target_quat_dot * control_dt

        lookahead_quat_norm = np.linalg.norm(lookahead_quat)
        if lookahead_quat_norm > 1e-8:
            lookahead_quat /= lookahead_quat_norm
        else:
            lookahead_quat = target_quat.copy()
    else:
        lookahead_xyz = target_xyz.copy()
        lookahead_quat = target_quat.copy()

    # ------------------------------------------------------------------
    # 2. CRITICAL FIX: Convert [qx, qy, qz, qw] to MuJoCo [qw, qx, qy, qz]
    # ------------------------------------------------------------------
    target_quat_mj = np.array([target_quat[3], target_quat[0], target_quat[1], target_quat[2]])
    lookahead_quat_mj = np.array([lookahead_quat[3], lookahead_quat[0], lookahead_quat[1], lookahead_quat[2]])

    # ------------------------------------------------------------------
    # 3. Setup Joint Indexing for 5-DoF (robot1 to robot5)
    # ------------------------------------------------------------------
    try:
        jaw_dof_adr = self.model.joint("robot6").dofadr[0]
        dof_start = jaw_dof_adr - 5
        jaw_qpos_adr = self.model.joint("robot6").qposadr[0]
        start = jaw_qpos_adr - 5
    except Exception:
        dof_start = getattr(self, "arm_dof_start", 36)
        start = getattr(self, "arm_qpos_start", 42)

    original_qpos = self.data.qpos.copy()
    original_qvel = self.data.qvel.copy()
    current_q = original_qpos[start : start + 5].copy()

    # Fetch physical XML limits for joints robot1-robot5
    joint_ranges = np.zeros((5, 2))
    for i in range(5):
        jnt_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"robot{i + 1}")
        joint_ranges[i] = self.model.jnt_range[jnt_id]

    # ------------------------------------------------------------------
    # 4. Balancing Weights
    # ------------------------------------------------------------------
    # For a 5-DoF robot, these weights dictate how much you prioritize 
    # positional accuracy vs orientation alignment.
    pos_weight = 1.0
    rot_weight = 0.05  # Lowered drastically so it doesn't sacrifice position to fix unactuated rotation errors
    damping = 0.1     # Prevents matrix singularities at joint boundaries

    # ------------------------------------------------------------------
    # 5. Optimization Loop
    # ------------------------------------------------------------------
    best_q = current_q.copy()
    best_error = float('inf')

    for step in range(max_iter):
        self.data.qpos[start : start + 5] = current_q
        mujoco.mj_fwdPosition(self.model, self.data)

        current_xyz = self.data.site_xpos[site_id].copy()
        current_quat_mj = np.zeros(4)
        site_xmat = self.data.site_xmat[site_id].reshape(3, 3)
        mujoco.mju_mat2Quat(current_quat_mj, site_xmat.flatten())

        # Subtraction errors calculated relative to lookahead tracking targets
        pos_error = lookahead_xyz - current_xyz
        rot_error = np.zeros(3)
        mujoco.mju_subQuat(rot_error, lookahead_quat_mj, current_quat_mj)

        # Monitor convergence to actual coordinates
        true_pos_error = target_xyz - current_xyz
        true_pos_norm = np.linalg.norm(true_pos_error)
        true_rot_norm = np.linalg.norm(rot_error)

        # Track the configuration with the minimum combined tracking error
        current_error = true_pos_norm + 0.01 * true_rot_norm
        if current_error < best_error:
            best_error = current_error
            best_q = current_q.copy()

        # Exit when the positional standard tolerance is successfully cleared.
        if true_pos_norm < tol:
            break

        # Slicing Jacobians for 5 active arm joints
        jac_translate = np.zeros((3, self.model.nv))
        jac_rotate = np.zeros((3, self.model.nv))
        mujoco.mj_jacSite(self.model, self.data, jac_translate, jac_rotate, site_id)

        J_pos = jac_translate[:, dof_start : dof_start + 5]
        J_rot = jac_rotate[:, dof_start : dof_start + 5]

        # Upright regularization: pull local Y-axis towards [0, 0, -1]
        y_eef = site_xmat[:, 1]
        y_cross = np.array([
            [0.0, -y_eef[2], y_eef[1]],
            [y_eef[2], 0.0, -y_eef[0]],
            [-y_eef[1], y_eef[0], 0.0]
        ])
        J_upright = -y_cross @ J_rot
        upright_err = np.array([0.0, 0.0, -1.0]) - y_eef
        upright_weight = 0.05

        weighted_deltas = np.concatenate([
            pos_error * pos_weight,
            rot_error * rot_weight,
            upright_err * upright_weight,
        ])

        J_weighted = np.vstack([
            J_pos * pos_weight,
            J_rot * rot_weight,
            J_upright * upright_weight,
        ])

        # Mathematical System Solving via Damped Least Squares
        lhs = J_weighted.T @ J_weighted + damping * np.eye(5)
        rhs = J_weighted.T @ weighted_deltas

        try:
            delta_q = np.linalg.solve(lhs, rhs)
        except np.linalg.LinAlgError:
            delta_q = np.linalg.pinv(lhs) @ rhs

        # Scale down step jumps to avoid erratic arm oscillations
        max_delta = 0.15
        delta_norm = np.linalg.norm(delta_q)
        if delta_norm > max_delta:
            delta_q *= max_delta / (delta_norm + 1e-8)

        current_q += delta_q
        current_q = np.clip(current_q, joint_ranges[:, 0], joint_ranges[:, 1])

    # Enforce best configuration found
    current_q = best_q

    # ------------------------------------------------------------------
    # 6. Final Evaluation & Cleanup
    # ------------------------------------------------------------------
    self.data.qpos[start : start + 5] = current_q
    mujoco.mj_fwdPosition(self.model, self.data)

    final_xyz = self.data.site_xpos[site_id].copy()
    final_xmat = self.data.site_xmat[site_id].reshape(3, 3)
    final_quat_mj = np.zeros(4)
    mujoco.mju_mat2Quat(final_quat_mj, final_xmat.flatten())

    residual_pos_vector = target_xyz - final_xyz
    residual_rot_vector = np.zeros(3)
    mujoco.mju_subQuat(residual_rot_vector, target_quat_mj, final_quat_mj)

    residual = {
        "position_error_m": float(np.linalg.norm(residual_pos_vector)),
        "rotation_error_rad": float(np.linalg.norm(residual_rot_vector)),
    }

    # Reset simulator back to original operational state
    self.data.qpos[:] = original_qpos
    self.data.qvel[:] = original_qvel
    mujoco.mj_forward(self.model, self.data)

    return current_q, residual