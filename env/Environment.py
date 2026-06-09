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
        
        body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, color+'_cube_body')
        ground_truth_xyz = self.data.xpos[body_id].copy()
        
        self.cubexy = ground_truth_xyz[:2]


    def getclose_to_cube(self, radius=0.03, gripper_action=-1.0):
        """Finds the optimal pre-grasp pose on a 5cm upper hemisphere around the cube,
        holding the wrist roll axis completely frozen to optimize pure 3D positioning.
        """
        if self.cubexy is None:
            raise ValueError("Cannot approach cube; self.cubexy is None. Run find_xy first.")

        cube_center = np.array([self.cubexy[0], self.cubexy[1], 0.01], dtype=np.float32)
        
        gripper_site_name = "robotgripper" 
        site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, gripper_site_name)

        best_joint_angles = None
        min_cost = float('inf')
        
        try:
            jaw_qpos_adr = self.model.joint("robot6").qposadr[0]
            start = jaw_qpos_adr - 5
        except Exception:
            start = 42
        
        original_qpos = self.data.qpos.copy()
        current_joints = original_qpos[start : start + 5].copy()

        # Define grid search angles across the upper hemisphere dome
        azimuth_samples = np.linspace(0, 2 * np.pi, 16)
        elevation_samples = np.linspace(0.4, np.pi / 2, 5)

        # print("[Approach Optimization] Running 4-DoF search with locked roll axis...")

        for theta in azimuth_samples:
            for phi in elevation_samples:
                # Calculate the 3D target coordinate on the 5cm shell
                dx = radius * np.cos(theta) * np.sin(phi)
                dy = radius * np.sin(theta) * np.sin(phi)
                dz = radius * np.cos(phi)
                candidate_pos = cube_center + np.array([dx, dy, dz], dtype=np.float32)
                
                try:
                    self.data.qpos[:] = original_qpos
                    mujoco.mj_forward(self.model, self.data)

                    # Solve positioning using only the legal 4-DoF chain
                    candidate_joints, spatial_error = self.ik_solver_4dof_locked_roll(
                        candidate_pos, 
                        site_name=gripper_site_name
                    )

                    # Filter unfeasible positions that the arm physically can't stretch to reach
                    if spatial_error > 0.015:
                        continue

                    # Selection Cost: Prioritize minimal joint travel from current posture
                    joint_delta = np.sum(np.abs(candidate_joints - current_joints))
                    total_cost = (spatial_error * 100.0) + joint_delta
                    
                    if total_cost < min_cost:
                        min_cost = total_cost
                        best_joint_angles = candidate_joints.copy()
                        
                except (np.linalg.LinAlgError, ValueError):
                    continue

        self.data.qpos[:] = original_qpos
        mujoco.mj_forward(self.model, self.data)

        if best_joint_angles is None:
            raise RuntimeError("Approach Optimization failed: No valid 4-DoF positions reached the hemisphere.")

        # print(f"[Approach Optimization] Target posture verified! Minimal Cost: {min_cost:.4f}")
        # print(f"Executing Configuration: {best_joint_angles}")
        
        # Deploy targets to tracking loop
        self.robot_get(best_joint_angles, gripper_action)
        for _ in range(20):
            self.simulate_scene(best_joint_angles, gripper_action)
            
        final_xyz = self.data.site_xpos[site_id].copy()
        # print(f"[Approach Success] Gripper deployed to position: {final_xyz}")
        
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
        """Finds the optimal pre-grasp pose on an upper hemisphere around the cube 
        using a pure kinematic search, then teleports the robot there instantly.
        """
        if self.cubexy is None:
            raise ValueError("Cannot approach cube; self.cubexy is None. Run find_xy first.")

        cube_center = np.array([self.cubexy[0], self.cubexy[1], 0.01], dtype=np.float32)
        
        gripper_site_name = "robotgripper" 
        site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, gripper_site_name)

        best_joint_angles = None
        min_cost = float('inf')
        
        try:
            jaw_qpos_adr = self.model.joint("robot6").qposadr[0]
            start = jaw_qpos_adr - 5
        except Exception:
            start = 42
        
        original_qpos = self.data.qpos.copy()
        current_joints = original_qpos[start : start + 5].copy()

        # Define grid search angles across the upper hemisphere dome
        azimuth_samples = np.linspace(0, 2 * np.pi, 16)
        elevation_samples = np.linspace(0.4, np.pi / 2, 5)

        # print("[Approach Optimization] Running kinematic search for instant placement...")

        for theta in azimuth_samples:
            for phi in elevation_samples:
                dx = radius * np.cos(theta) * np.sin(phi)
                dy = radius * np.sin(theta) * np.sin(phi)
                dz = radius * np.cos(phi)
                candidate_pos = cube_center + np.array([dx, dy, dz], dtype=np.float32)
                
                try:
                    self.data.qpos[:] = original_qpos
                    mujoco.mj_forward(self.model, self.data)

                    # Solve positioning using only the legal 4-DoF chain
                    candidate_joints, spatial_error = self.ik_solver_4dof_locked_roll(
                        candidate_pos, 
                        site_name=gripper_site_name
                    )

                    if spatial_error > 0.015:
                        continue

                    # Selection Cost: Prioritize minimal joint travel from current posture
                    joint_delta = np.sum(np.abs(candidate_joints - current_joints))
                    total_cost = (spatial_error * 100.0) + joint_delta
                    
                    if total_cost < min_cost:
                        min_cost = total_cost
                        best_joint_angles = candidate_joints.copy()
                        
                except (np.linalg.LinAlgError, ValueError):
                    continue

        self.data.qpos[:] = original_qpos
        mujoco.mj_forward(self.model, self.data)

        if best_joint_angles is None:
            raise RuntimeError("Approach Optimization failed: No valid positions found.")

        # print(f"[Approach Optimization] Target posture verified! Minimal Cost: {min_cost:.4f}")
        
        # Teleport instantly via our new method instead of running simulation steps
        self.robot_set(best_joint_angles, gripper_action)
            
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
    """A double-buffered trajectory generator that synchronizes asynchronous 
    neural network updates exactly at spline node boundaries.
    """
    def __init__(self, trajectory_steps=10, segment_duration=0.2, state_dim=7):
        self.trajectory_steps = int(trajectory_steps)
        self.state_dim = int(state_dim)
        self.segment_duration = float(segment_duration)
        
        # Memory Buffers
        self.current_waypoints = np.zeros((0, self.state_dim), dtype=np.float32)
        self.pending_waypoints = None
        self.pending_snapshot_index = None
        
        # Spline Storage (The Placeholder Memory)
        self.active_coeffs = None
        self.transition_coeffs = None
        
        # State Tracking
        self.active_index = 0
        self.time_since_segment_start = 0.0
        self.is_in_transition = False
        self.current_state = np.zeros(self.state_dim, dtype=np.float32)

    def reset(self, initial_state):
        """Initializes the trajectory tracking layout."""
        self.current_state = np.asarray(initial_state, dtype=np.float32).copy()
        self.current_waypoints = np.tile(self.current_state, (self.trajectory_steps, 1))
        self.pending_waypoints = None
        self.pending_snapshot_index = None
        self.active_coeffs = None
        self.transition_coeffs = None
        self.active_index = 0
        self.time_since_segment_start = 0.0
        self.is_in_transition = False
        self._fit_next_regular_segment()

    def get_snapshot_context(self):
        """Called right before triggering inference. Captures the exact node 
        index and coordinate boundary for the network's reference frame.
        """
        # If we are mid-segment, the 'next possible node' is active_index + 1
        if self.time_since_segment_start > 0.0 and self.active_index < len(self.current_waypoints) - 1:
            snap_idx = self.active_index + 1
        else:
            snap_idx = self.active_index

        snap_state = self.current_waypoints[snap_idx].copy()
        return snap_idx, snap_state

    def schedule_update(self, waypoint_deltas, snapshot_index):
        """Receives new predictions from the network thread/process and swaps instantly,
        initiating a transition segment from the current physical state.
        """
        waypoint_deltas = np.asarray(waypoint_deltas, dtype=np.float32).reshape(-1, self.state_dim)
        
        # Decode deltas relative to the exact historical snapshot node state
        base_state = self.current_waypoints[snapshot_index]
        cumulative = np.cumsum(waypoint_deltas, axis=0)
        new_waypoints = base_state + cumulative
        
        # 1. Capture the current physical state as the starting point of the transition
        old_segment_end = self.current_state.copy()
        
        # 2. Target the first node of the new trajectory
        target_new_index = 0
        new_target_node = new_waypoints[target_new_index].copy()
        
        # 3. Generate the linear transition bridge
        self.transition_coeffs = self._fit_transition_coefficients(old_segment_end, new_target_node)
        self.is_in_transition = True
        
        # 4. Swap the current buffer memory completely over to the new plan
        self.current_waypoints = new_waypoints
        self.active_index = target_new_index
        
        # 5. Reset segment clock to start the transition segment from 0
        self.time_since_segment_start = 0.0

    def _fit_spline_coefficients(self, start, end):
        """Computes standard boundary cubic Hermite coefficients over absolute segment duration."""
        Tau = max(self.segment_duration, 1e-6)
        delta = end - start
        
        coeffs = np.zeros((4, self.state_dim), dtype=np.float32)
        coeffs[0] = start
        coeffs[1] = np.zeros(self.state_dim, dtype=np.float32) # Target zero boundary velocity
        coeffs[2] = 3.0 * delta / (Tau ** 2)
        coeffs[3] = -2.0 * delta / (Tau ** 3)
        return coeffs

    def _fit_transition_coefficients(self, start, end):
        """Computes linear transition coefficients for the 0.2s bridge interval."""
        delta = end - start
        coeffs = np.zeros((2, self.state_dim), dtype=np.float32)
        coeffs[0] = start
        coeffs[1] = delta
        return coeffs

    def _fit_next_regular_segment(self):
        if self.active_index >= len(self.current_waypoints):
            self.active_coeffs = None
            return
            
        start = self.current_state.copy()
        end = self.current_waypoints[self.active_index]
        self.active_coeffs = self._fit_spline_coefficients(start, end)

    def step(self, dt):
        """Advances the high-frequency clock (0.04s loop). Synchronizes and 
        swaps buffers seamlessly at segment completions.
        """
        self.time_counter_advance = dt
        self.time_since_segment_start += dt
        Tau = self.segment_duration

        # --- NODE BOUNDARY ENCOUNTERED ---
        if self.time_since_segment_start >= Tau:
            self.time_since_segment_start -= Tau
            
            # If we were running a transition segment, it is now complete
            if self.is_in_transition:
                self.is_in_transition = False
                self.transition_coeffs = None
            else:
                # Normal operation: Advance to the next sequential node
                self.active_index = min(self.active_index + 1, len(self.current_waypoints) - 1)

            # Re-fit our tracking equations for the newly entered segment window
            self._fit_next_regular_segment()

        # --- EVALUATE ACTIVE SPLINE AT CURRENT TIME INTERCEPT ---
        t = self.time_since_segment_start
        
        if self.is_in_transition and self.transition_coeffs is not None:
            # Follow the linear transition bridge curve
            alpha = np.clip(t / max(Tau, 1e-6), 0.0, 1.0)
            self.current_state = self.transition_coeffs[0] + self.transition_coeffs[1] * alpha
        elif self.active_coeffs is not None:
            # Follow the active standard trajectory curve
            self.current_state = (
                self.active_coeffs[0] + 
                self.active_coeffs[1] * t + 
                self.active_coeffs[2] * (t ** 2) + 
                self.active_coeffs[3] * (t ** 3)
            )
        else:
            # Fallback safety hold
            if len(self.current_waypoints) > 0:
                self.current_state = self.current_waypoints[-1].copy()

        return self.current_state.copy()


if __name__ == "__main__":
    env = Environment(render_scene=True, render_roboteye=False)
    site_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_SITE, "robotgripper")
    eef_xmat = env.data.site_xmat[site_id].reshape(3, 3)

    x_axis_world = eef_xmat[:, 0]  # Local X projected into world coordinates
    y_axis_world = eef_xmat[:, 1]  # Local Y projected into world coordinates
    z_axis_world = eef_xmat[:, 2]  # Local Z projected into world coordinates
    
    input("Press enter to stop")

    