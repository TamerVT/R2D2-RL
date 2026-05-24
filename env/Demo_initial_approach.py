# -*- coding: utf-8 -*-
"""
Created on Thu May 21 23:15:42 2026

@author: felix
"""

import time
import numpy as np
from pathlib import Path
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))
from env.Environment import Environment

def run_ten_episode_demo():
    print("==========================================================")
    print("      INITIALIZING SO-101 DETERMINISTIC TARGET DEMO       ")
    print("==========================================================")
    
    # 1. Initialize the environment with active GUI tracking
    env = Environment(render_scene=True, render_roboteye=True)
    
    # Define our search target configurations
    TARGET_COLOR = "blue"
    #env.cubes_set_pos_calib()
    #env.robot_get(env.pos_searching[:5],env.pos_searching[5])
    #env.run_chromatic_calibration()
    
    # Give the passive graphics thread a quick window to load and scale
    time.sleep(1.0)
    
    try:
        for episode in range(10):
            print(f"\n--- Starting Evaluation Episode {episode + 1} / 10 ---")
            
            # 2. Reset the system state and scramble the physical cube blocks
            print("[Action] Scrambling cubes in random workspace configurations...")
            env.reset_scene(randomize=["cubes"])
            
            # 3. Elevate the arm to the look-down overhead camera perspective
            print("[Action] Deploying arm configuration to search pose view...")
            # Enforce a 6-DoF command structure (5 arm axes + 1 jaw actuator clamped open)
            search_action = np.zeros(5)
            search_action[:5] = env.pos_searching[:5]
            gripper = 1
            env.robot_get(search_action, gripper)
            time.sleep(0.5)
            
            # 4. Run the calibration step using the camera view matrix
            # This handles any live changes in ambient laboratory lighting conditions
            #print("[Vision] Capturing background properties for chromatic calibration...")
            #raw_rgb_frame = env.render_camera(camera_name="robotwrist")
            #if raw_rgb_frame is not None:
            #    # Transform the internal OpenGL buffer format for OpenCV conversion
            #    import cv2
            #    frame_bgr = cv2.cvtColor(raw_rgb_frame, cv2.COLOR_RGB2BGR)
            #    frame_bgr = cv2.flip(frame_bgr, 0)
            #    env.run_chromatic_calibration(frame_bgr)
            
            # 5. Engage the closed-loop visual servoing control loop
            print(f"[Control] Tracking centroid vector for target: '{TARGET_COLOR}'...")
            env.find_xy(TARGET_COLOR)
            env.robot_get(env.after_scan, -1)
            
            if env.cubexy is None:
                print(f"[Failure] Target color '{TARGET_COLOR}' could not be located in this episode.")
                continue
                
            print(f"[Success] Found target. Inferred XY Coordinates: {env.cubexy}")
            time.sleep(0.5)
            
            # 6. Smoothly trace a straight line towards the target coordinates
            print("[Kinematics] Executing linear approach vector path down to 5 cm...")
            start = 42
            final_ee_pos = env.getclose_to_cube()
            print(env.data.qpos[start : start + 5])
            print(f"[Checkpoint] Descent verified. Final EE coordinates: {final_ee_pos}")
            
            # Hold the position momentarily for visual inspection before scrambling again
            time.sleep(1.5)
            
    except KeyboardInterrupt:
        print("\nDemonstration processing loop manually halted by operator.")
    finally:
        print("\n==========================================================")
        print("                DEMONSTRATION RUN COMPLETE                ")
        print("==========================================================")

if __name__ == "__main__":
    run_ten_episode_demo()
