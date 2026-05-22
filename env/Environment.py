# -*- coding: utf-8 -*-
"""
Created on Thu May 21 18:58:56 2026

@author: felix
"""

from env_factory import build_so101_env
import mujoco
import numpy as np
import copy
import cv2

from Env_utils import randomize_lights_method
from Cube_utils import randomize_cube_positions_method
from calibrate_colors import detect_all
from vision_utils import findxy_backend

class Environment:
    def __init__(self, render_scene = False, render_roboteye = False):
        # 1. Bind core MuJoCo C-pointers to the instance
        self.model, self.data = build_so101_env()
        
        # 2. Configure temporal tracking (Frequencies to explicit timesteps)
        self.policy_hz = 25                                # Neural network step rate (0.04s)
        self.model.opt.timestep = 1.0 / 1250               # Fixed internal physics rate (0.0008s -> 1250 Hz)
        self.substeps = int((1.0 / self.policy_hz) / self.model.opt.timestep) # Exactly 50 steps
        
        # position of robot while its searching for colors
        self.pos_searching = np.array([0.0, -np.pi/2, 0.5, np.pi/2+0.2, 0.0, 3/2])
        # 3. Handle placeholders
        self.renderer = None
        self._video_frames = []
        self.recording = False
        self.reset_data_snapshot  = None
        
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
        
    def update_scene(self):
        ...
    
    def simulate_scene(self, joint_action, gripper_action):
        # advances sim 0.04s
        self.data.ctrl[:5] = joint_action
        self.data.ctrl[5] = gripper_action
        # 2. Run the high-speed physics loop directly via the MuJoCo C engine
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
    
    def run_chromatic_calibration(self, frame_bgr = None):
        # If no frame was passed, grab a fresh one from the live camera stream
        if frame_bgr is None:
            raw_rgb = self.render_camera(camera_name='robotwrist')
            if raw_rgb is None:
                raise RuntimeError("Cannot calibrate: Failed to render camera stream.")
            # Translate OpenGL layout to standard OpenCV BGR structure
            frame_bgr = cv2.cvtColor(raw_rgb, cv2.COLOR_RGB2BGR)
            frame_bgr = cv2.flip(frame_bgr, 0)
        detections = detect_all(frame_bgr)
        # Clear out old calibrations to prevent caching dead states
        self.colorcalib = {}
        # Re-map the detections list into a clean dictionary structure
        for label, centroid, r, g, b in detections:
            self.colorcalib[label] = {
                "centroid": centroid,
                "rgb": (r, g, b)
            }
        return self.colorcalib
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
                    print(f"  Placed '{body_name}' at calibration node: {target_pos}")

        # 3. Flush coordinates through the forward kinematics engine to update the scene graph
        mujoco.mj_forward(self.model, self.data)
        
        if self.viewer is not None:
            self.viewer.sync()
            
        print(f"[Env] Visual calibration layout completed. {cube_count} cubes arranged.")
    def find_xy(self, color):
        # gets the robot into a default position, looks at the plane and
        # infers xy coordinates of given cube
        if color not in self.colors:
            print('Invalid Color')
            return None
        print(self.pos_searching)
        self.robot_get(self.pos_searching[:5], self.pos_searching[5])
        if self.colorcalib == False:
            self.run_chromatic_calibration()
        self.cubexy = findxy_backend(self, color)
        
    def getclose_to_cube(self, approach_distance=0.05, gripper_action=-1.0):
        """Computes the target position 5 cm away from the cube and uses 

        the robot_get joint controller to execute a smooth approach.
        """
        if self.cubexy is None:
            raise ValueError("Cannot approach cube; self.cubexy is currently None. Run find_xy first.")

        gripper_site_name = "robotgripper"
        site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, gripper_site_name)
        
        # 1. Capture the current 3D position of the end-effector site
        current_xyz = self.data.site_xpos[site_id].copy()
        
        # 2. Define the exact 3D coordinate of the cube on the table surface (Z=0)
        cube_xyz = np.array([self.cubexy[0], self.cubexy[1], 0.0], dtype=np.float32)
        
        # 3. Compute the approach vector pointing from the gripper to the cube
        vector_to_cube = cube_xyz - current_xyz
        distance_to_cube = np.linalg.norm(vector_to_cube)
        
        if distance_to_cube == 0:
            raise ValueError("End-effector is already exactly at the cube's position.")
            
        unit_vector = vector_to_cube / distance_to_cube
        
        # 4. Find the final 3D target stopping coordinate (e.g., 5 cm away along the vector)
        target_xyz = cube_xyz - (unit_vector * approach_distance)
        
        # 5. Compute the total spatial delta needed to reach that point
        dx_dy_dz = target_xyz - current_xyz
        rotational_deltas = np.zeros(3, dtype=np.float32) # Enforce a level orientation
        spatial_deltas = np.concatenate([dx_dy_dz, rotational_deltas])
        
        # 6. Use Inverse Kinematics once to solve for the target joint posture
        target_arm_angles = self.ik_solver(spatial_deltas, site_name=gripper_site_name)
        
        # 7. Delegate execution to your position controller
        # This automatically interpolates the joint paths smoothly at a hardware-safe frequency
        self.robot_get(target_arm_angles, gripper_action)
        
        # Return the verified physical coordinate of the end-effector
        final_xyz = self.data.site_xpos[site_id].copy()
        return final_xyz
        
    def robot_get(self, target_joint_angles, gripper_action):
        """Smoothly guides the arm joints to target_joint_angles at the real-world 
        policy frequency (25 Hz) using your explicit simulate_scene signature.
        
        target_joint_angles: np.ndarray of shape (5,) for the position joints
        gripper_action: float value specifying the claw target (-1.0 to 1.0)
        """
        target_joints = np.asarray(target_joint_angles, dtype=np.float32)
        
        # Maximum rotational speed allowed per policy step (approx 0.75 rad/s)
        # This keeps the trajectory tracking realistic for real physical servos
        max_step_size = 0.03  
        
        # 1. Read the current configuration from memory
        current_joints = self.data.qpos[:5].copy()
        
        # Calculate the maximum angular distance any single axis has to travel
        max_displacement = np.max(np.abs(target_joints - current_joints))
        
        # If we are already practically at the target, execute and exit
        if max_displacement < 1e-3:
            self.simulate_scene(target_joints, gripper_action)
            return
            
        # 2. Compute the exact number of 25 Hz steps needed to arrive safely
        num_steps = int(np.ceil(max_displacement / max_step_size))
        num_steps = max(num_steps, 10)  # Enforce a smooth interpolation profile
        
        # Generate linear waypoint steps in joint space
        trajectory_setpoints = np.linspace(current_joints, target_joints, num_steps + 1)[1:]
        
        print(f"[Sim-to-Real Trajectory] Moving to target configuration at {self.policy_hz} Hz across {num_steps} steps...")
        
        # 3. Step through the trajectory waypoints sequentially
        for step in range(num_steps):
            # Pass the 5-DoF waypoint and the gripper action directly into your function!
            self.simulate_scene(trajectory_setpoints[step], gripper_action)
            
        # Verify the physical final state settles within your tolerance bounds
        final_physical_joints = self.data.qpos[:5].copy()
        error = np.max(np.abs(target_joints - final_physical_joints))
        print(f"[Trajectory Complete] Settle error: {error:.4f} rad.")
        
    def set_reset_state(self):
        # sets the reset state
        mujoco.mj_forward(self.model, self.data)
        self.reset_model_snapshot = copy.deepcopy(self.model)
        self.reset_data_snapshot = copy.deepcopy(self.data)
        
    def reset_state(self):
        # resets to exact same state
        if self.reset_data_snapshot is None:
            raise RuntimeError("Cannot reset; no baseline snapshot has been set via set_reset_state().")
            
        # Overwrite the live C memory blocks with our frozen snapshot tokens
        self.model = copy.deepcopy(self.reset_model_snapshot)
        self.data = copy.deepcopy(self.reset_data_snapshot)
        
        # Force a full lubrication pass through the kinematics pipeline
        mujoco.mj_forward(self.model, self.data)
        
        if self.viewer is not None:
            self.viewer.sync()
        return self._get_obs()
        
    def ik_solver(self, spatial_deltas, site_name = "robotgripper"):
        # 1. Look up our operational tracking site pointer inside the compiled XML tree
        site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, site_name)
        # 2. Allocate C-memory buffer blocks for full spatial math
        jac_translate = np.zeros((3, self.model.nv))
        jac_rotate    = np.zeros((3, self.model.nv))
        # Extract live translational and rotational Jacobians from physics memory
        mujoco.mj_jacSite(self.model, self.data, jac_translate, jac_rotate, site_id)
        # Stack translation and rotation to form the full 6xNV spatial Jacobian
        jac_full = np.vstack((jac_translate, jac_rotate))
        # 3. Isolate the first 5 columns matching your active position arm joints (excludes the jaw)
        J = jac_full[:, :5]
        # 4. Damped Least Squares (DLS) Pseudo-Inverse to handle singularities smoothly
        # Form: J_pinv = J.T * inv(J * J.T + lambda^2 * I)
        damping = 0.01
        J_pseudo_inverse = J.T @ np.linalg.inv(J @ J.T + damping * np.eye(6))
        # 5. Compute the required joint angle adjustments (dq = J_pinv * dx)
        joint_deltas = J_pseudo_inverse @ spatial_deltas
        # 6. Accumulate the updates onto the current physical joint state positions
        current_qpos = self.data.qpos[:5]
        target_qpos = current_qpos + joint_deltas
        return target_qpos
        
    def record_video(self):
        # records a video until the next reset
        self._video_frames = []  # Clear any old recordings
        self.recording = True
        print("[Video] Recording engaged. Frames will be captured until the next scene reset.")
        
    def Cam_color_correction(self):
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
        
    def Cam_preprocessing(self) -> np.ndarray:
        """Processes the live camera stream into an abstract, normalized 
        tensor ready for a neural network.
        """
        # 1. Get the color-stabilized BGR frame directly from our internal method
        stabilized_bgr = self.Cam_color_correction()
        # Convert standard color to single-channel black-and-white grayscale
        gray_frame = cv2.cvtColor(stabilized_bgr, cv2.COLOR_BGR2GRAY)
        
        # 2. Downsample resolution to a standard compact square size for performance
        resized = cv2.resize(gray_frame, (128, 128), interpolation=cv2.INTER_AREA)
        
        # 3. Standardize integer intensities to float ranges [0.0, 1.0]
        normalized = resized.astype(np.float32) / 255.0
        rng = np.random.default_rng()
            
        # A. Add Gaussian (grainy) noise
        if self.gaussian_noise_sigma > 0:
            gauss = rng.normal(0, self.gaussian_noise_sigma, normalized.shape).astype(np.float32)
            normalized = np.clip(normalized + gauss, 0.0, 1.0)
        
        # B. Add Salt and Pepper (black & white bool) noise
        if self.salt_pepper_prob > 0:
            # Create a matrix of random floats between 0 and 1
            noise_mask = rng.random(normalized.shape[:2])
            
            # Wherever the value is less than half the probability, force pixel to Black (0.0)
            normalized[noise_mask < (self.salt_pepper_prob / 2.0)] = 0.0
            
            # Wherever the value is between half and full probability, force pixel to White (1.0)
            normalized[(noise_mask >= (self.salt_pepper_prob / 2.0)) & (noise_mask < self.salt_pepper_prob)] = 1.0

        # 5. Transpose from standard image layout (H, W, C) to network tensor layout (C, H, W)
        tensor_ordered = np.transpose(normalized, (2, 0, 1))
        return tensor_ordered
        
    
if __name__ == "__main__":
    env = Environment(render_scene=True, render_roboteye=True)
    input("Press enter to stop")

    