# env/vision_utils.py
import time
import numpy as np
import cv2
from calibrate_colors import detect_all

def findxy_backend(self, target_color: str, use_real_camera: bool = False) -> np.ndarray:
    """Closed-loop visual servoing tracking system. 
    Advances the simulation step-by-step to dynamically track and center a target cube.
    """
    FRAME_CENTER_X = 320
    FRAME_CENTER_Y = 240
    ALIGNMENT_THRESHOLD = 3   # Radii tolerance in pixels
    KP = 0.0003              # Proportional gain for small angular corrections

    cap = None
    if use_real_camera:
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        if not cap.isOpened():
            raise RuntimeError("Could not open video capture device for alignment.")
        for _ in range(5):
            cap.read()
    else:
        if getattr(self, 'renderer', None) is None:
            self.make_renderer()

    print(f"[Visual Servoing] Control loop engaged for target: '{target_color}'")
    
    try:
        aligned = False
        max_steps = 150
        step_count = 0

        while not aligned and step_count < max_steps:
            if use_real_camera:
                ret, frame = cap.read()
                if not ret:
                    continue
            else:
                # Capture the camera array usingnative method
                raw_rgb = self.Cam_color_corrected()
                if raw_rgb is None:
                    continue
                frame = cv2.cvtColor(raw_rgb, cv2.COLOR_RGB2BGR)
                frame = cv2.flip(frame, 0)

            detections = detect_all(frame)
            
            target_centroid = None
            for label, centroid, _, _, _ in detections:
                if label == target_color:
                    target_centroid = centroid
                    break

            # Handle target loss safely without crashing or freezing
            if target_centroid is None:
                step_count += 1
                print(f"  [Visual Servoing] Step {step_count}: Target '{target_color}' lost! Holding posture...")
                # Hold the current actuator targets stationary for one policy frame
                current_ctrl_targets = self.data.ctrl[:5].copy()
                self.simulate_scene(current_ctrl_targets, gripper_action=-1.0)
                continue

            cx, cy = target_centroid
            error_x = cx - FRAME_CENTER_X
            error_y = cy - FRAME_CENTER_Y

            # Check if target is centered within our pixel threshold
            if abs(error_x) <= ALIGNMENT_THRESHOLD and abs(error_y) <= ALIGNMENT_THRESHOLD:
                print(f"[Visual Servoing] Target centered successfully in {step_count} steps!")
                aligned = True
                break

            # 1. Read the clean physical joint angles currently in the scene
            next_joints = self.data.qpos[:5].copy()
            
            # 2. Compute small joint-space corrections based on screen errors
            # Base Pan (joint 0) corrects lateral X error
            next_joints[0] -= error_x * KP  
            # Shoulder Lift (joint 1) corrects vertical Y error
            next_joints[1] += error_y * KP  

            # 3. FIX: Bypass the blocking robot_get loop!
            # Directly pass the newly adjusted joint targets to the actuators.
            # This advances the physics simulation by exactly 0.04s, moving the arm smoothly
            # while keeping the script completely fluid and responsive.
            self.simulate_scene(next_joints, gripper_action=-1.0)
            
            step_count += 1
            
        if not aligned:
            raise RuntimeError(f"Visual servoing tracking failed to converge on '{target_color}'.")

        # Extract coordinates from the finalized scene graph
        wrist_id = self.model.body("robotwrist").id
        inferred_x = float(self.data.xpos[wrist_id][0])
        inferred_y = float(self.data.xpos[wrist_id][1])
        
        return np.array([inferred_x, inferred_y])

    finally:
        if cap is not None:
            cap.release()