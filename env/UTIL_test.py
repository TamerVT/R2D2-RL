# -*- coding: utf-8 -*-
"""
Created on Thu May 21 20:19:16 2026

@author: felix
"""
import numpy as np
import time
from Environment import Environment
import mujoco

def run_static_lighting_inspection():
    """Cycles through lighting profiles instantly without running the physics engine.
    
    This lets you evaluate if the color distributions, shadow shapes, and specular
    glare profiles look realistic.
    """
    print("Launching static lighting color inspection tool...")
    # Initialize the scene in free-camera mode
    env = Environment(render_scene=True, render_roboteye=None)
    
    # Define descriptive profiles to match the hardcoded indices in light_utils
    
    print("\nStarting Inspection: The scene will refresh every 1.5 seconds. Look at the shadows!")
    try:
        for episode in range(10):
            print(f"\n--- [Configuration {episode + 1}/10] ---")
            
            # 1. Reset variables to baseline position
            env.reset_scene(randomize=None)
            
            # 2. Mutate lighting parameters in place
            # (Pass debug=True to read out types, positions, and directions in the terminal)
            env.randomize_lights(n_lights=3)
            
            # 3. Force the interactive viewer window to sync its graphical state
            if env.viewer is not None:
                env.viewer.sync()
                
            # Pause to evaluate color saturation and glare distributions
            time.sleep(1)
            
        print("\nInspection complete.")
        input("Press [ENTER] to close the window...")
        
    except KeyboardInterrupt:
        print("\nSession halted early by user.")
    finally:
        if env.viewer is not None:
            env.viewer.close()

def test_cube_randomization():
    print("\nRunning hardcoded cube position verification loop...")
    env = Environment(render_scene=True, render_roboteye=None)
    
    try:
        for episode in range(10):
            print(f"Executing workspace configuration update {episode + 1}/10")
            
            # Pass the single string cleanly to trigger the randomization
            env.reset_scene(randomize="cubes")
                
            time.sleep(1.5)
            if env.viewer is not None:
                env.viewer.sync()
    except KeyboardInterrupt:
        print("\nTest execution interrupted by user.")
    except RuntimeError as e:
        print(f"\n[Generation Failure]: {e}")
    finally:
        if env.viewer is not None:
            env.viewer.close()
        print("Teardown complete.")



if __name__ == "__main__":
    test_cube_randomization()
    # run_static_lighting_inspection()