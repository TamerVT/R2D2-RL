# -*- coding: utf-8 -*-
"""
Created on Thu May 21 22:55:03 2026

@author: Gamini 3.5 Flash, Prompted by FelixLupp
"""

# env/vision_utils.py
import time
import numpy as np
import cv2
from calibrate_colors import detect_all

def findxy_backend(self, target_color: str, use_real_camera: bool = False) -> np.ndarray:
    """Closed-loop visual servoing tracking system.
    
    Defaults to use_real_camera=False to use MuJoCo's internal synthetic camera.
    """
    FRAME_CENTER_X = 320
    FRAME_CENTER_Y = 240
    ALIGNMENT_THRESHOLD = 2  
    KP = 0.0005             

    cap = None
    renderer = None

    # Route pipeline based on execution target
    if use_real_camera:
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        if not cap.isOpened():
            raise RuntimeError("Could not open video capture device for alignment.")
        for _ in range(5):
            cap.read()
    else:
        # Use your environment's existing renderer if available, or make a quick one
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
                # Use your existing argument-free method!
                raw_rgb = self.render_camera(camera_name='robotwrist')
                if raw_rgb is None:
                    continue
                # Format OpenGL structure for OpenCV
                frame = cv2.cvtColor(raw_rgb, cv2.COLOR_RGB2BGR)
                frame = cv2.flip(frame, 0)

            # Detect features using your friend's deterministic module
            detections = detect_all(frame)
            
            target_centroid = None
            for label, centroid, _, _, _ in detections:
                if label == target_color:
                    target_centroid = centroid
                    break

            if target_centroid is None:
                step_count += 1
                continue

            cx, cy = target_centroid
            error_x = cx - FRAME_CENTER_X
            error_y = cy - FRAME_CENTER_Y

            if abs(error_x) <= ALIGNMENT_THRESHOLD and abs(error_y) <= ALIGNMENT_THRESHOLD:
                print(f"[Visual Servoing] Target centered successfully in {step_count} steps!")
                aligned = True
                break

            # Calculate adjustments
            current_action = np.array(self.data.ctrl[:])
            current_action[0] -= error_x * KP  # Base pan
            current_action[1] += error_y * KP  # Shoulder lift
            
            self.simulate_scene(current_action)
            step_count += 1
            
        if not aligned:
            raise RuntimeError(f"Visual servoing tracking failed to converge on '{target_color}'.")

        # Extract deterministic coordinate transformation mapping
        wrist_id = self.model.body("robotwrist").id
        inferred_x = float(self.data.xpos[wrist_id][0])
        inferred_y = float(self.data.xpos[wrist_id][1])
        
        return np.array([inferred_x, inferred_y])

    finally:
        if cap is not None:
            cap.release()