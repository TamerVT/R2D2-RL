# -*- coding: utf-8 -*-
"""
Created on Fri May 22 00:20:06 2026

@author: felix
"""

# tune_camera_pose.py
import time
import cv2
import mujoco
import mujoco.viewer
import numpy as np
from Environment import Environment

def interactive_camera_tuning():
    print("==========================================================")
    print("      SO-101 INTERACTIVE VIEWPORT TUNING UTILITY          ")
    print("==========================================================")
    print("Instructions:")
    print(" 1. Expand the 'Actuators' tab in the right-side GUI menu.")
    print(" 2. Move the sliders to position the arm over the workspace.")
    print(" 3. Watch the OpenCV window to see the camera's true perspective.")
    print(" 4. Press 'q' in the OpenCV window to lock and print the coordinates.")
    print("==========================================================")

    # 1. Initialize environment (forcing interactive overlays)
    env = Environment(render_scene=True)
    
    # Force the actuator visual flag to open the panel
    env.viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_ACTUATOR] = 1
    
    # Scramble cubes so you have a realistic layout to view
    env.reset_scene(randomize=["cubes"])
    
    try:
        while env.viewer.is_running():
            # A. Synchronize current motor sliders with the physics engine state
            # When you move a slider, MuJoCo writes it directly to self.data.ctrl
            mujoco.mj_step(env.model, env.data)
            env.viewer.sync()
            
            # B. Render the live offscreen camera matrix from the robot wrist view
            raw_rgb = env.render_camera(camera_name='robotwrist')
            if raw_rgb is not None:
                # Format OpenGL structure for OpenCV display
                frame_bgr = cv2.cvtColor(raw_rgb, cv2.COLOR_RGB2BGR)
                frame_bgr = cv2.flip(frame_bgr, 0)
                
                # Resize preview window slightly so it's clean on your monitor
                preview = cv2.resize(frame_bgr, (320, 240))
                cv2.imshow("Robot Wrist Camera View (Live)", preview)
            
            # C. Check if operator wants to save the current posture configuration
            if cv2.waitKey(1) & 0xFF == ord('q'):
                # Extract the exact coordinates from the controller buffer
                chosen_pose = np.array(env.data.ctrl[:5])
                
                print("\n==========================================================")
                print("         TARGET CAMERA POSE SEARCH VECTOR LOCKED          ")
                print("==========================================================")
                print(f"Copy this array directly into your self.pos_searching initialization:")
                print(f"np.array([{', '.join([f'{x:.4f}' for x in chosen_pose])}], dtype=np.float32)")
                print("==========================================================")
                break
                
            # Keep loop tracking synchronized to ease CPU core overhead
            time.sleep(0.01)
            
    finally:
        cv2.destroyAllWindows()
        env.viewer.close()

if __name__ == "__main__":
    interactive_camera_tuning()