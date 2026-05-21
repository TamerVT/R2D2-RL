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
        self.pos_searching = np.array([0.0, -np.pi/8, -np.pi/2+0.5, np.pi/2+0.2, 0.0, 3/2])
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
    
    def run_chromatic_calibration(self, frame_bgr):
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
        
    def getclose_to_cube(self):
        """Deterministically moves the end-effector along a linear path to a point

        exactly 5 cm away from the cube before the RL agent takes control.
        """
        gripper_site_name = "robotgripper"
        site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, gripper_site_name)
        # 1. Get the current 3D position of the end-effector site
        current_xyz = self.data.site_xpos[site_id].copy()
        # 2. Define the exact 3D coordinate of the cube target on the table surface (Z=0)
        cube_xyz = np.array([self.cube_xy[0], self.cube_xy[1], 0.0], dtype=np.float32)
        
        # 3. Calculate the directional approach vector from current position to the cube
        vector_to_cube = cube_xyz - current_xyz
        distance_to_cube = np.linalg.norm(vector_to_cube)
        if distance_to_cube == 0:
            raise ValueError("End-effector is already exactly at the cube's position.")
        unit_vector = vector_to_cube / distance_to_cube
        # 4. Compute the target stopping coordinate (5 cm away along that line)
        target_xyz = cube_xyz - (unit_vector * 0.05)
        # 5. Interpolate the path into small, numerically stable steps (e.g., 20 waypoints)
        num_steps = 20
        path_waypoints = np.linspace(current_xyz, target_xyz, num_steps + 1)[1:]
        
        # Keep the gripper level by enforcing zero rotational deltas
        rotational_deltas = np.zeros(3) 
        
        # 6. Step the robot along the linear path sequentially
        for waypoint in path_waypoints:
            # Re-verify live coordinates at the start of the sub-step
            live_xyz = self.data.site_xpos[site_id].copy()
            
            # Calculate the small, safe translational delta for this step
            dx_dy_dz = waypoint - live_xyz
            
            # Assemble the full 6-DoF delta vector expected by your internal IK solver
            spatial_deltas = np.concatenate([dx_dy_dz, rotational_deltas])
            
            # Solve for the 5 active arm joints natively inside the class
            target_arm_angles = self.ik_solver(spatial_deltas, site_name=gripper_site_name)
            
            # Build the 6-element actuator payload (keep the jaw jaw_command open at -1.0)
            joint_action = np.zeros(6)
            joint_action[:5] = target_arm_angles
            joint_action[5] = -1.0 
            
            gripper_action = 0
            
            # Write directly to simulation memory and advance the scene
            self.simulate_scene(joint_action, gripper_action)
            
        final_xyz = self.data.site_xpos[site_id].copy()
        return final_xyz
        
    def robot_get(self, target_joint_angles, gripper):
        """Smoothly guides the arm to target_joint_angles using an interpolated 

        trajectory profile combined with a discrete PID tracking loop.
        
        target_joint_angles: np.ndarray or list of shape (5,) for the position joints
        gripper: float value for the claw actuator channel (-1.0 to 1.0)
        """
        target_joints = np.asarray(target_joint_angles, dtype=np.float32)
        
        # 1. PID Tuning Coefficients for the 5 active positioning joints
        # Stiffer gains on base/shoulder joints to counteract structural gravity loads
        Kp = 0.1
        Ki = 0.01
        Kd = 0.0
        
        # Time step per policy iteration (policy_hz = 25 -> dt = 0.04s)
        dt = 1.0 / self.policy_hz  
        
        # Initialize historical error accumulation buffers
        integral = np.zeros(5, dtype=np.float32)
        last_error = np.zeros(5, dtype=np.float32)
        
        # Maximum rotational step size in radians per policy window to limit velocity
        max_step_size = 0.5
        
        # 2. Map out a smooth reference trajectory from current posture to the goal
        current_joints = self.data.qpos[:5].copy()
        max_displacement = np.max(np.abs(target_joints - current_joints))
        
        # Dynamically determine step iterations required based on safe speed limits
        num_steps = int(np.ceil(max_displacement / max_step_size))
        num_steps = max(num_steps, 20)   # Enforce at least 20 steps for tracking resolution
        num_steps = min(num_steps, 200)  # Cap upper bound to match your iteration limit
        
        # Generate the linear waypoint setpoints in joint space
        setpoints = np.linspace(current_joints, target_joints, num_steps + 1)[1:]
        
        print(f"[PID Trajectory] Tracking path over {num_steps} setpoint intervals...")
        
        # 3. Main Trajectory Tracking Control Loop
        for step in range(num_steps):
            current_setpoint = setpoints[step]
            
            # Read the live physical configuration from the simulation
            live_joints = self.data.qpos[:5].copy()
            
            # Calculate immediate tracking error against the moving waypoint
            error = current_setpoint - live_joints
            
            # Update Integral with Anti-Windup Clamping to avoid exponential error buildup
            integral += error * dt
            integral = np.clip(integral, -1.0, 1.0)
            
            # Compute Derivative (rate of change of tracking error)
            derivative = (error - last_error) / dt if step > 0 else np.zeros(5)
            last_error = error.copy()
            
            # Accumulate terms to find the optimized tracking adjustment
            pid_adjustment = (Kp * error) + (Ki * integral) + (Kd * derivative)
            next_arm_target = current_setpoint + pid_adjustment
            
            # Write to controller buffers and advance the simulation scene
            self.simulate_scene(next_arm_target, gripper)
            
        # 5. Final Trim Settle Loop (Ensures the arm hits the absolute goal within 0.001 rad)
        live_joints = self.data.qpos[:5].copy()
        final_error = target_joints - live_joints
        settle_ticks = 0
        
        while np.max(np.abs(final_error)) > 0.001 and settle_ticks < 50:
            live_joints = self.data.qpos[:5].copy()
            error = target_joints - live_joints
            
            integral += error * dt
            integral = np.clip(integral, -1.0, 1.0)
            derivative = (error - last_error) / dt
            last_error = error.copy()
            
            next_arm_target = target_joints + (Kp * error) + (Ki * integral) + (Kd * derivative)
            self.simulate_scene(next_arm_target, gripper)
            
            final_error = target_joints - self.data.qpos[:5]
            settle_ticks += 1
        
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

    