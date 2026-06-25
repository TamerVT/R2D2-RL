# -*- coding: utf-8 -*-
"""
Created on Thu May 21 18:58:56 2026

@author: felix
"""
import sys
import mujoco
import numpy as np
import copy
import cv2
from scipy.spatial.transform import Rotation as R
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))
from env.UTIL_env import randomize_lights_method, ik_solver_6dof_method
from env.UTIL_cube import randomize_cube_positions_method
from env.calibrate_colors import detect_all
from env.UTIL_vision import findxy_backend
from env.env_factory import build_so101_env
from env.UTIL_grabber import (
    load_actor_method, 
    load_vision_method, 
    get_rel_cube_state_direct,
    execute_action
)

class Environment:
    def __init__(self, render_scene = False, render_roboteye = False):
        # 1. Bind core MuJoCo C-pointers to the instance
        self.model, self.data = build_so101_env()
        
        # 2. Configure temporal tracking (Frequencies to explicit timesteps)
        self.policy_hz = 25                                # Neural network step rate (0.04s)
        self.model.opt.timestep = 1.0 / 1250               # Fixed internal physics rate (0.0008s -> 1250 Hz)
        self.substeps = int((1.0 / self.policy_hz) / self.model.opt.timestep) # Exactly 50 steps
        
        # position of robot while its searching for colors
        self.pos_searching = np.array([0.0, -0.5, 0.2, 1.6, 0.0, 1.7])
        # 3. Handle placeholders
        self.renderer = None
        self.viewer = None
        self._video_frames = []
        self.recording = False
        self.reset_data_snapshot  = None
        self.after_scan = np.array([ 0.0, -1.6, 0.8, 1.6,  0.0])
        
        # visual processing
        self.calib_solors = None
        self.salt_pepper_prob = 0.002
        self.gaussian_noise_sigma = 0.015
        self.colors=["red", "orange", "yellow", "green", "blue", "purple"]
        self.colorcalib = None

        if render_scene or render_roboteye:
            self.viewer = mujoco.viewer.launch_passive(self.model, self.data)
            self.viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_ACTUATOR] = 1
            
            # If roboteye is specified, lock the viewport onto that camera id
            if render_roboteye:
                cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, 'robotwrist') # hardcoded, do not change xml's!
                if cam_id != -1:
                    self.viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
                    self.viewer.cam.fixedcamid = cam_id
        
        # current active cube
        self.cube_color = None
        self.cubexy = None
        self.actor = None
        self.cubefinder = None
          
    def randomize_background(self, low=0.3, high=0.7, seed=None):
        import numpy as np
        rng = np.random.default_rng(seed)
        if not hasattr(self.model, "tex_rgb"):
            return
        # overwrite entire texture buffer
        self.model.tex_rgb[:] = rng.uniform(low, high, size=self.model.tex_rgb.shape)
        
    def make_renderer(self, width=640, height=480):
        self.renderer = mujoco.Renderer(self.model, height, width)
        return self.renderer

    def render_camera(self, camera_name = 'robotwrist'):
        """Captures a raw RGB frame from a specified camera in the scene graph."""
        if self.renderer is None:
            self.make_renderer()
        cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
            
        if cam_id == -1:
            available_cams = [self.model.camera(i).name for i in range(self.model.ncam)]
            print("Camera not found. Avialable Cameras:", available_cams)
            return None
        # Synchronize renderer with current dynamic system state
        self.renderer.update_scene(self.data, camera=cam_id)
        return np.asarray(self.renderer.render())
    
    def randomize_lights(self, n_lights = 3):
        randomize_lights_method(self, n_lights)
        
    def randomize_cube_pos(self):
        randomize_cube_positions_method(self)
        
    def get_rel_cube_state(self, initial_xy):
        """Gets the relative cube position and orientation in the end-effector frame."""
        site_name = "robotgripper"
        site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, site_name)
        
        # Identify the cube closest to the target initial scan position to disambiguate
        closest_body_id = -1
        min_dist = float('inf')
        for i in range(self.model.nbody):
            body_name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, i)
            if body_name and "cube" in body_name.lower():
                body_pos = self.data.xpos[i]
                dist = np.linalg.norm(body_pos[:2] - initial_xy[:2])
                if dist < min_dist:
                    min_dist = dist
                    closest_body_id = i
                    
        if closest_body_id == -1:
            raise ValueError(f"No cube body found near scanning position {initial_xy}.")
            
        # Capture raw poses from MuJoCo
        mujoco.mj_forward(self.model, self.data)
        cube_xyz = self.data.xpos[closest_body_id].copy()
        cube_quat_scipy = R.from_matrix(self.data.xmat[closest_body_id].reshape(3, 3)).as_quat()
        
        eef_xyz = self.data.site_xpos[site_id].copy()
        mj_quat = np.zeros(4)
        mujoco.mju_mat2Quat(mj_quat, self.data.site_xmat[site_id].flatten())
        eef_quat_scipy = np.array([mj_quat[1], mj_quat[2], mj_quat[3], mj_quat[0]])
        
        # Compute aligned symmetry and target errors via the concise wrapper
        return get_rel_cube_state_direct(cube_xyz, cube_quat_scipy, eef_xyz, eef_quat_scipy)

    def grab_cube(self, initial_xy, type_actor='direct'):
        if self.actor is None:
            self.actor = load_actor_method(type_actor)
        if self.cubefinder is None:
            self.cubefinder = load_vision_method()
            
        # Identify the cube we are tracking based on initial_xy
        closest_body_id = -1
        min_dist = float('inf')
        for i in range(self.model.nbody):
            body_name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, i)
            if body_name and "cube" in body_name.lower():
                body_pos = self.data.xpos[i]
                dist = np.linalg.norm(body_pos[:2] - initial_xy[:2])
                if dist < min_dist:
                    min_dist = dist
                    closest_body_id = i
                    
        if closest_body_id == -1:
            raise ValueError(f"No cube body found near scanning position {initial_xy}.")
            
        init_z = self.data.xpos[closest_body_id][2].copy()
        jaw_qpos_adr = self.model.joint("robot6").qposadr[0]
        
        t_max = 32
        dt = 0.2
        steps = int(t_max / dt)
        
        site_name = "robotgripper"
        site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, site_name)
        
        print(f"[grab_cube] Commencing direct action grab for cube near {initial_xy}...")
        
        for step in range(steps):
            # 1. Infer relative position using vision (passing the tracking coordinates)
            cubevec = self.cubefinder.get_state(self, initial_xy)
            
            # Check success (cube was successfully lifted by 5cm)
            current_z = self.data.xpos[closest_body_id][2]
            if current_z - init_z > 0.05:
                print(f"[grab_cube] Success! Cube lifted by {(current_z - init_z)*100:.2f} cm.")
                return True
                
            # 2. Get actions from the actor
            current_jaw_pos = self.data.qpos[jaw_qpos_adr]
            state = np.concatenate([cubevec, [current_jaw_pos]])
            action = self.actor.get_action(state)
            
            # 3. Simulate the robot
            eef_xyz = self.data.site_xpos[site_id].copy()
            mj_quat = np.zeros(4)
            mujoco.mju_mat2Quat(mj_quat, self.data.site_xmat[site_id].flatten())
            eef_quat = np.array([mj_quat[1], mj_quat[2], mj_quat[3], mj_quat[0]])
            
            try:
                execute_action(self, action, eef_xyz, eef_quat, site_name)
            except (np.linalg.LinAlgError, ValueError) as e:
                print(f"[grab_cube] IK Solver Failed: {e}")
                break
                
        # Final success check after loop
        current_z = self.data.xpos[closest_body_id][2]
        if current_z - init_z > 0.05:
            return True
            
        print("[grab_cube] Failure: Cube could not be lifted.")
        return False
        
    def simulate_scene(self, joint_action, gripper_action, num_cycles = None):
        # advances sim 0.04s
        self.data.ctrl[:5] = joint_action
        self.data.ctrl[5] = gripper_action
        # 2. Run the high-speed physics loop directly via the MuJoCo C engine
        if num_cycles is not None:
            numc = num_cycles
        else:
            numc = 1
        for _ in range(numc):
            for _ in range(self.substeps):
                mujoco.mj_step(self.model, self.data)
                
                # If an onscreen passive viewer handle is active, sync it frame-by-frame
                if self.viewer is not None:
                    self.viewer.sync()
                    
                # If recording, hook up offscreen video capture pipeline here
                if self.recording:
                    # self._video_frames.append(self.render_camera("robotwrist"))
                    pass
                
        # 3. Return the clean observation dict at the 25 Hz policy mark
        return # self._get_obs()
    
    def reset_scene(self, randomize = False):
        # randomize is a list 
        if randomize is not None:
            if "lights" in randomize:
                self.randomize_lights()
                
            if "cubes" in randomize:
                self.randomize_cube_pos()
                
        mujoco.mj_forward(self.model, self.data)
    
    def run_chromatic_calibration(self, frame_bgr=None):
        if frame_bgr is None:
            raw_rgb = self.render_camera(camera_name='robotwrist')
            if raw_rgb is None:
                raise RuntimeError("Cannot calibrate: Failed to render camera stream.")
            frame_bgr = cv2.cvtColor(raw_rgb, cv2.COLOR_RGB2BGR)
            frame_bgr = cv2.flip(frame_bgr, 0)
        IDEAL_TARGETS = {
            "red":    [255, 0, 0],
            "green":  [0, 255, 0],
            "blue":   [0, 0, 255],
            "orange": [255, 127, 0],
            "yellow": [255, 255, 0],
            "purple": [127, 0, 255]
        }
        detections = detect_all(frame_bgr)
        source_colors = []
        target_colors = []
        
        # 2. Gather pairs of what the camera sees vs. what it SHOULD see
        for label, centroid, r, g, b in detections:
            if label in IDEAL_TARGETS:
                source_colors.append([r, g, b])
                target_colors.append(IDEAL_TARGETS[label])

        # Default fallback: Identity matrix if calibration fails or cubes are missing
        self.color_correction_matrix = np.array([[1, 0, 0, 0],
                                                 [0, 1, 0, 0],
                                                 [0, 0, 1, 0]], dtype=np.float32)

        # 3. Solve for the transformation matrix using Least-Squares regression
        if len(source_colors) >= 3: # We need at least 3 colors to calculate a reliable 3D skew
            # Construct design matrix [R, G, B, 1] to handle offsets cleanly
            X = np.hstack([np.array(source_colors), np.ones((len(source_colors), 1))])
            Y = np.array(target_colors)
            
            # Solve: X * M^T = Y  =>  M^T = pinv(X) * Y
            M_T, _, _, _ = np.linalg.lstsq(X, Y, rcond=None)
            self.color_correction_matrix = M_T.T
            print("[Calibration] Color standardization matrix successfully computed!")
        else:
            print("[Warning] Too few cubes detected for calibration mapping. Using raw pass-through.") 
        self.colorcalib = detections
        return detections
    
    
    
    
    def cubes_set_pos_calib(self):
        """Forces all workspace cubes into a tight, deterministic grid layout 
        directly within the camera's overhead search frame for flawless calibration.
        """
        print("[Env] Setting up dedicated visual calibration grid for cubes...")
        
        # 1. Define a list of safe, high-visibility 3D coordinates (X, Y, Z)
        # These coordinates are right in front of the arm's base, clear of shadows
        calibration_grid = [
            np.array([ 0.10, -0.05, 0.02], dtype=np.float32),  # Center Front
            np.array([ 0.12, -0.05, 0.02], dtype=np.float32),  # Left Flank
            np.array([ 0.14, -0.05, 0.02], dtype=np.float32),  # Right Flank
            np.array([ 0.16, -0.05, 0.02], dtype=np.float32),  # Rear Left
            np.array([ 0.18, -0.05, 0.02], dtype=np.float32),  # Rear Right
            np.array([ 0.20, -0.05, 0.02], dtype=np.float32),
        ]
        
        # 2. Iterate through the cubes defined in your MuJoCo model
        # We look for bodies or joints matching your cube naming convention
        cube_count = 0
        for i in range(self.model.nbody):
            body_name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, i)
            
            # Match names like "cube_red", "cube_blue", "red_cube", etc.
            if body_name and "cube" in body_name.lower():
                if cube_count >= len(calibration_grid):
                    break
                    
                target_pos = calibration_grid[cube_count]
                
                # Look up the freejoint ID for this specific cube body
                # Freejoints have 7 DoF in qpos (3 for 3D translation, 4 for quaternion rotation)
                jnt_adr = self.model.body_jntadr[i]
                if jnt_adr != -1 and self.model.jnt_type[jnt_adr] == mujoco.mjtJoint.mjJNT_FREE:
                    qpos_adr = self.model.jnt_qposadr[jnt_adr]
                    
                    # Force the 3D position coordinates
                    self.data.qpos[qpos_adr : qpos_adr + 3] = target_pos
                    
                    # Force a neutral, unrotated quaternion orientation
                    self.data.qpos[qpos_adr + 3 : qpos_adr + 7] = np.array([1.0, 0.0, 0.0, 0.0])
                    
                    cube_count += 1

        # 3. Flush coordinates through the forward kinematics engine to update the scene graph
        mujoco.mj_forward(self.model, self.data)
        
        if self.viewer is not None:
            self.viewer.sync()
            
            
    def find_xy(self, color):
        # gets the robot into a default position, looks at the plane and
        # infers xy coordinates of given cube
        # if color not in self.colors:
        #     print('Invalid Color')
        #     return None
        # print(self.pos_searching)
        # self.robot_get(self.pos_searching[:5], self.pos_searching[5])
        # if self.colorcalib == False:
        #     self.colorcalib = self.run_chromatic_calibration()
        # self.cubexy = findxy_backend(self, color)
        self.robot_get(self.after_scan, 1.74533)
        body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, color+'_cube_body')
        ground_truth_xyz = self.data.xpos[body_id].copy()
        if False:
            return False
        self.cubexy = ground_truth_xyz[:2]
        return True

    def find_bowl(self):
        """Mocks finding a bowl and stores its coordinates."""
        # For now, we hardcode the bowl coordinates as a placeholder.
        # In the future, this could be extracted from a bowl XML object or vision.
        self.bowlxy = np.array([0.15, 0.2]) # Example fixed coordinates
        
    def getclose_to_cube(self, radius=0.03, gripper_action=-1.0, tolerance=0.003):
        """Places the gripper close to the cube directly from above, pointing straight down,
        holding the wrist roll axis completely frozen to optimize pure 3D positioning.
        """
        if self.cubexy is None:
            raise ValueError("Cannot approach cube; self.cubexy is None. Run find_xy first.")

        cube_center = np.array([self.cubexy[0], self.cubexy[1], 0.01], dtype=np.float32)
        gripper_site_name = "robotgripper" 
        site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, gripper_site_name)

        # Place directly above the cube
        target_pos = cube_center + np.array([0.0, 0.0, radius], dtype=np.float32)

        candidate_joints, spatial_error = self.ik_solver_4dof_locked_roll(
            target_pos, 
            site_name=gripper_site_name
        )

        if spatial_error > 0.015:
            raise RuntimeError(f"Approach Optimization failed: Target position {target_pos} is unreachable (error: {spatial_error:.4f}).")

        # Deploy targets to tracking loop
        self.robot_get(candidate_joints, gripper_action)
        for _ in range(20):
            self.simulate_scene(candidate_joints, gripper_action)
            current_xyz = self.data.site_xpos[site_id].copy()
            if np.linalg.norm(current_xyz - target_pos) <= tolerance:
                break
            
        final_xyz = self.data.site_xpos[site_id].copy()
        return final_xyz
        
    def robot_get(self, target_joint_angles, gripper_action, num_steps = None):
        """Directly commands the actuators to the target positions, letting the 

        internal position-servos handle the physical transition smoothly.
        """
        # 1. Cast target coordinates to the correct type
        target_joints = np.asarray(target_joint_angles, dtype=np.float32)
        
        current_physical_joints = self.data.qpos[42:47].copy()
        joint_error = np.max(np.abs(target_joints - current_physical_joints))
        joint_error += abs(gripper_action - self.data.qpos[47])
        max_steps = 20
        step = 0
        force_full = False
        if num_steps is not None:
            max_steps = num_steps
            force_full = True
        while (force_full or (joint_error > 0.01)) and step < max_steps:
            self.simulate_scene(target_joints, gripper_action)
            joint_error = np.max(np.abs(target_joints - self.data.qpos[42:47]))
            joint_error += np.abs(gripper_action - self.data.qpos[47])
            step+=1
        return step
        
    def set_reset_state(self):
        # sets the reset state
        mujoco.mj_forward(self.model, self.data)
        self.reset_model_snapshot = copy.deepcopy(self.model)
        self.reset_data_snapshot = copy.deepcopy(self.data)

    def get_snapshot(self):
        """Captures the current physics state as a lightweight snapshot dict.
        Use with reset_state(snapshot) to restore the environment to this exact state.
        """
        return {
            'qpos': self.data.qpos.copy(),
            'qvel': self.data.qvel.copy(),
            'ctrl': self.data.ctrl.copy(),
            'time': self.data.time,
        }

    def reset_state(self, snapshot=None):
        """Restores the physics state from a snapshot.

        If snapshot is None, restores from the stored baseline (set via set_reset_state).
        If snapshot is a dict (from get_snapshot), restores qpos/qvel/ctrl/time.
        """
        if snapshot is None:
            if self.reset_data_snapshot is None:
                raise RuntimeError("Cannot reset; no baseline snapshot has been set via set_reset_state().")
            self.model = copy.deepcopy(self.reset_model_snapshot)
            self.data = copy.deepcopy(self.reset_data_snapshot)
        else:
            self.data.qpos[:] = snapshot['qpos']
            self.data.qvel[:] = snapshot['qvel']
            self.data.ctrl[:] = snapshot['ctrl']
            self.data.time = snapshot['time']

        mujoco.mj_forward(self.model, self.data)

        if self.viewer is not None:
            self.viewer.sync()
    
    def robot_set(self, target_joint_angles, gripper_action):
        """Instantly teleports the robot's arm joints and jaw to target positions 
        without running physical simulation steps, resetting actuators to prevent snapping.
        """
        try:
            jaw_qpos_adr = self.model.joint("robot6").qposadr[0]
            start = jaw_qpos_adr - 5
        except Exception:
            start = 42
            jaw_qpos_adr = 47
            
        # 1. Force state memory coordinates instantly
        self.data.qpos[start : start + 5] = target_joint_angles
        self.data.qpos[jaw_qpos_adr] = gripper_action
        
        # 2. CRITICAL: Sync actuator targets to match the new position.
        # This prevents the motors from snapping backward on the first step.
        self.data.ctrl[:5] = target_joint_angles
        self.data.ctrl[5] = gripper_action
        
        # 3. Flush coordinates through forward kinematics tree
        mujoco.mj_forward(self.model, self.data)
        
        if self.viewer is not None:
            self.viewer.sync()

    def setclose_to_cube(self, radius=0.03, gripper_action=1.74533):
        """Places the gripper close to the cube directly from above, pointing straight down,
        then teleports the robot there instantly.
        """
        if self.cubexy is None:
            raise ValueError("Cannot approach cube; self.cubexy is None. Run find_xy first.")

        cube_center = np.array([self.cubexy[0], self.cubexy[1], 0.01], dtype=np.float32)
        gripper_site_name = "robotgripper" 
        site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, gripper_site_name)

        # Place directly above the cube
        target_pos = cube_center + np.array([0.0, 0.0, radius], dtype=np.float32)

        candidate_joints, spatial_error = self.ik_solver_4dof_locked_roll(
            target_pos, 
            site_name=gripper_site_name
        )

        if spatial_error > 0.015:
            raise RuntimeError(f"Approach Optimization failed: Target position {target_pos} is unreachable (error: {spatial_error:.4f}).")

        # Teleport instantly via our new method instead of running simulation steps
        self.robot_set(candidate_joints, gripper_action)
            
        final_xyz = self.data.site_xpos[site_id].copy()
        # print(f"[Approach Success] Gripper instantly set to position: {final_xyz}")
        
        return final_xyz
    
    
    def ik_solver_4dof_locked_roll(self, target_xyz, site_name="robotgripper", max_iter=60, tol=0.002):
        """Computes joint angles to reach a target 3D position using only the 
        first 4 joints (robot1-robot4), keeping the robot5 roll axis frozen at 0.
        """
        site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, site_name)
        
        try:
            jaw_dof_adr = self.model.joint("robot6").dofadr[0]
            dof_start = jaw_dof_adr - 5
            jaw_qpos_adr = self.model.joint("robot6").qposadr[0]
            start = jaw_qpos_adr - 5
        except Exception:
            dof_start = 36
            start = 42
            
        original_qpos = self.data.qpos.copy()
        current_q = original_qpos[start : start + 5].copy()
        
        # Fetch physical ranges for only the first 4 active joints
        joint_ranges = np.zeros((4, 2))
        for i in range(4):
            jnt_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"robot{i+1}")
            joint_ranges[i] = self.model.jnt_range[jnt_id]
            
        damping = 0.02
        
        for step in range(max_iter):
            # Enforce the locked rotation: robot5 (index 4) is frozen dead at 0.0
            current_q[4] = 0.0
            
            self.data.qpos[start : start + 5] = current_q
            mujoco.mj_fwdPosition(self.model, self.data)
            
            current_xyz = self.data.site_xpos[site_id].copy()
            pos_error = target_xyz - current_xyz
            
            # If the gripper site hits the 3D target point within millimeter tolerance, stop
            if np.linalg.norm(pos_error) < tol:
                break
                
            # Extract standard translational Jacobian
            jac_translate = np.zeros((3, self.model.nv))
            jac_rotate    = np.zeros((3, self.model.nv))
            mujoco.mj_jacSite(self.model, self.data, jac_translate, jac_rotate, site_id)
            
            # CRITICAL SLICE: Extract only the first 4 columns (robot1, robot2, robot3, robot4)
            J_pos = jac_translate[:, dof_start : dof_start + 4]
            J_rot = jac_rotate[:, dof_start : dof_start + 4]
            
            # Upright regularization: pull local Y-axis towards [0, 0, -1]
            site_xmat = self.data.site_xmat[site_id].reshape(3, 3)
            y_eef = site_xmat[:, 1]
            y_cross = np.array([
                [0.0, -y_eef[2], y_eef[1]],
                [y_eef[2], 0.0, -y_eef[0]],
                [-y_eef[1], y_eef[0], 0.0]
            ])
            J_upright = -y_cross @ J_rot
            upright_err = np.array([0.0, 0.0, -1.0]) - y_eef
            upright_weight = 0.3
            pos_weight = 1.0
            
            J_weighted = np.vstack([
                J_pos * pos_weight,
                J_upright * upright_weight
            ])
            weighted_deltas = np.concatenate([
                pos_error * pos_weight,
                upright_err * upright_weight
            ])
            
            # Solve using Damped Least Squares
            lhs = J_weighted.T @ J_weighted + damping * np.eye(4)
            rhs = J_weighted.T @ weighted_deltas
            
            try:
                delta_q = np.linalg.solve(lhs, rhs)
            except np.linalg.LinAlgError:
                delta_q = np.linalg.pinv(lhs) @ rhs
            
            # Update only the 4 active positioning joints
            current_q[:4] += delta_q
            current_q[:4] = np.clip(current_q[:4], joint_ranges[:, 0], joint_ranges[:, 1])

        # Force final lock validation
        current_q[4] = 0.0

        # Calculate true final positioning error
        self.data.qpos[start : start + 5] = current_q
        mujoco.mj_fwdPosition(self.model, self.data)
        final_xyz = self.data.site_xpos[site_id].copy()
        spatial_error = float(np.linalg.norm(target_xyz - final_xyz))

        self.data.qpos[:] = original_qpos
        mujoco.mj_forward(self.model, self.data)
        
        return current_q, spatial_error
    
    def ik_solver_6dof(self, target_pose, site_name="robotgripper", max_iter=60, tol=0.005):
        current_q, residual = ik_solver_6dof_method(
            self,
            target_pose,
            target_vel=None,
            site_name=site_name,
            max_iter=max_iter,
            tol=tol,
            control_dt=0.02,
        )
        return current_q, residual
        
    def record_video(self):
        # records a video until the next reset
        self._video_frames = []  # Clear any old recordings
        self.recording = True
        print("[Video] Recording engaged. Frames will be captured until the next scene reset.")
        
    def Cam_color_corrected(self):
        # preprocesses the image before passing to NN for better abstraction
        # 1. Fetch the raw RGB array from the scene graph
        raw_rgb = self.render_camera(camera_name='robotwrist')
        if raw_rgb is None:
            raise RuntimeError("Failed to render camera stream.")
            
        # 2. Convert from standard OpenGL RGB to OpenCV BGR and flip vertically
        frame_bgr = cv2.cvtColor(raw_rgb, cv2.COLOR_RGB2BGR)
        frame_bgr = cv2.flip(frame_bgr, 0)

        # 3. If no calibration has been run yet, return the clean BGR frame
        if not self.colorcalib:
            return frame_bgr
            
        # 4. Perform the color balance step
        frame_lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(frame_lab)
        
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l_corrected = clahe.apply(l)
        
        corrected_lab = cv2.merge((l_corrected, a, b))
        return cv2.cvtColor(corrected_lab, cv2.COLOR_LAB2BGR)
        
    def Cam_preprocessed(self) -> np.ndarray:
        """Processes the live camera stream into an edge-emphasized grayscale uint8 
        matrix that retains partial structural remnants of the original scene.
        """
        # 1. Fetch color-stabilized BGR frame and convert to single-channel grayscale
        stabilized_bgr = self.Cam_color_corrected()
        gray_frame = cv2.cvtColor(stabilized_bgr, cv2.COLOR_BGR2GRAY)
        
        # 2. Downsample resolution to a standard compact square size for performance
        resized = cv2.resize(gray_frame, (128, 128), interpolation=cv2.INTER_AREA)
        
        # 3. Compute structural outlines using Canny edge detection
        # Thresholds 50 and 150 isolate prominent boundaries cleanly
        edges = cv2.Canny(resized, 50, 150)
        
        # 4. Blend outlines back over the base image
        # alpha=0.7 keeps the "remains", beta=0.3 highlights the edges
        blended_base = cv2.addWeighted(resized, 0.7, edges, 0.3, 0)
        
        # 5. Standardize integer intensities to float ranges [0.0, 1.0] for noise loops
        normalized = blended_base.astype(np.float32) / 255.0
        rng = np.random.default_rng()
            
        # A. Add Gaussian (grainy) noise
        if self.gaussian_noise_sigma > 0:
            gauss = rng.normal(0, self.gaussian_noise_sigma, normalized.shape).astype(np.float32)
            normalized = np.clip(normalized + gauss, 0.0, 1.0)
        
        # B. Add Salt and Pepper (black & white bool) noise
        if self.salt_pepper_prob > 0:
            noise_mask = rng.random(normalized.shape)
            
            # Wherever the value is less than half the probability, force pixel to Black (0.0)
            normalized[noise_mask < (self.salt_pepper_prob / 2.0)] = 0.0
            
            # Wherever the value is between half and full probability, force pixel to White (1.0)
            normalized[(noise_mask >= (self.salt_pepper_prob / 2.0)) & (noise_mask < self.salt_pepper_prob)] = 1.0

        # 6. Re-scale back to a native uint8 format [0, 255] as requested
        final_uint8_image = (normalized * 255.0).astype(np.uint8)
        return final_uint8_image
        

class NodeAlignedTrajectory:
    """A minimal trajectory generator supporting 5-waypoint prediction,
    25Hz step intervals, and overlapping linear blending.
    """
    def __init__(self, state_dim=7):
        self.history_points = 2
        self.future_points = 2
        self.total_nodes = self.history_points + self.future_points + 1 # 5 total
        self.state_dim = int(state_dim)
        self.node_duration = 0.8  # 0.8 seconds between nodes
        
        self.waypoints = np.zeros((self.total_nodes, self.state_dim), dtype=np.float32)
        self.old_waypoints = np.zeros((self.total_nodes, self.state_dim), dtype=np.float32)
        
        self.active_idx = 0
        self.time_since_node = 0.0
        self.current_state = np.zeros(self.state_dim, dtype=np.float32)

        self.is_blending = False
        self.blend_alpha = 0.0

    def reset(self, initial_state):
        self.current_state = np.asarray(initial_state, dtype=np.float32).copy()
        self.waypoints = np.tile(self.current_state, (self.total_nodes, 1))
        self.active_idx = 0
        self.time_since_node = 0.0
        self.is_blending = False

    def get_snapshot(self):
        """Returns the full 5-waypoint buffer for inference at the exact middle node (index 2)."""
        return self.waypoints.copy()

    def get_waypoints(self):
        """Returns current waypoints to feed into the reward function."""
        return self.waypoints.copy()

    def update_trajectory(self, new_waypoints):
        """Swaps to the new 5 predicted nodes and initiates a smooth blend."""
        self.old_waypoints = self.waypoints.copy()
        self.waypoints = np.asarray(new_waypoints, dtype=np.float32).copy()
        
        # Shift the index back by 2. The new history (nodes 0, 1) 
        # corresponds temporally to the old future (nodes 2, 3 or 3, 4).
        self.active_idx = max(0, self.active_idx - 2)
        self.is_blending = True
        self.blend_alpha = 0.0

    def step(self, dt):
        """Advances the state (e.g. called at 25Hz -> dt=0.04s)."""
        self.time_since_node += dt
        if self.time_since_node >= self.node_duration:
            self.time_since_node -= self.node_duration
            self.active_idx = min(self.active_idx + 1, self.total_nodes - 1)

        idx1 = self.active_idx
        idx2 = min(idx1 + 1, self.total_nodes - 1)
        segment_alpha = np.clip(self.time_since_node / self.node_duration, 0.0, 1.0)
        
        # Base linear interpolation on the active trajectory
        new_state = self.waypoints[idx1] * (1 - segment_alpha) + self.waypoints[idx2] * segment_alpha
        
        if self.is_blending:
            # Linearly interpolate between old nodes (idx+2) and new nodes (idx)
            old_idx1 = min(idx1 + 2, self.total_nodes - 1)
            old_idx2 = min(idx2 + 2, self.total_nodes - 1)
            old_state = self.old_waypoints[old_idx1] * (1 - segment_alpha) + self.old_waypoints[old_idx2] * segment_alpha
            
            # Fade over the course of one node duration
            self.blend_alpha += dt / self.node_duration
            fade = np.clip(self.blend_alpha, 0.0, 1.0)
            
            self.current_state = old_state * (1 - fade) + new_state * fade
            
            if fade >= 1.0:
                self.is_blending = False
        else:
            self.current_state = new_state
            
        return self.current_state.copy()


if __name__ == "__main__":
    import time
    
    env = Environment(render_scene=True, render_roboteye=False)
    
    if env.viewer is None:
        print("Viewer failed to launch. Exiting.")
        sys.exit(1)
        
    try:
        jaw_qpos_adr = env.model.joint("robot6").qposadr[0]
        start_idx = jaw_qpos_adr - 5
    except Exception:
        start_idx = 42

    print("Starting interactive GUI control loop.")
    print("Hold Ctrl + Left Click/Right Click to drag the robot or cube in the viewer.")
    print("Use the 'Actuators' panel in the GUI to control joint position sliders.")
    print("Press Ctrl+C in the terminal to exit.")

    try:
        # 1. Reset scene and randomize lights/cubes once at start
        print("\n--- Resetting Scene & Teleporting Robot to a Random Cube ---")
        while True:
            env.reset_scene(randomize=["cubes"])
            color = np.random.choice(env.colors)
            print(f"Target Cube Color: {color}")
            env.find_xy(color)
            try:
                env.robot_set(env.after_scan, -1)
                env.simulate_scene(env.after_scan, -1, num_cycles=1)
                env.setclose_to_cube(radius=0.03, gripper_action=1.74533)
                break
            except RuntimeError as e:
                print(f"Approach placement failed: {e}. Retrying reset...")
                continue
                
        # 2. Initialize actuator control targets to the current teleported state
        # so the robot holds its position and the GUI sliders match the robot's state
        env.data.ctrl[:5] = env.data.qpos[start_idx : start_idx + 5]
        env.data.ctrl[5] = 1.74533 # fully open gripper
        
        # 3. Run physics loop indefinitely at 50 Hz visual sync
        update_hz = 50
        substeps_per_update = int((1.0 / update_hz) / env.model.opt.timestep) # 25 substeps
        sleep_time = 1.0 / update_hz # 0.02s
        
        while env.viewer.is_running():
            # Step physics substeps
            for _ in range(substeps_per_update):
                mujoco.mj_step(env.model, env.data)
            
            # Sync viewer
            env.viewer.sync()
            
            # Control loop speed to match real-time
            time.sleep(sleep_time)
                
    except KeyboardInterrupt:
        print("\nInteractive loop stopped by user.")

    