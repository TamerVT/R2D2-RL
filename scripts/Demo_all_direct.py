import time
import numpy as np
from pathlib import Path
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))
from env.Environment import Environment

def run_pick_and_place_demo():
    print("==========================================================")
    print("         PICK AND PLACE DEMO (DIRECT COORDINATES)         ")
    print("==========================================================")
    
    # 1. Initialize the environment with active GUI tracking
    env = Environment(render_scene=True, render_roboteye=True)
    
    # Let the GUI load
    time.sleep(1.0)
    
    TARGET_COLOR = "red"
    
    try:
        # 2. Reset the system state and scramble the physical cube blocks with a reachability check
        while True:
            try:
                print("[Action] Scrambling cubes and lights in random workspace configurations...")
                env.reset_scene(randomize=["cubes", "lights"])
                time.sleep(0.1)

                # 3. Find the cube and the bowl
                print(f"[Perception] Finding target: '{TARGET_COLOR}' cube and the bowl...")
                xy = env.find_xy(TARGET_COLOR)
                env.find_bowl()
                
                if not xy:
                    print(f"[Failure] Target color '{TARGET_COLOR}' could not be located. Retrying...")
                    continue
                
                # Dry-run the IK solver to verify reachability of both targets before executing movement
                cube_target_pos = np.array([env.cubexy[0], env.cubexy[1], 0.04], dtype=np.float32)
                _, cube_err = env.ik_solver_4dof_locked_roll(cube_target_pos, site_name="robotgripper")
                
                bowl_target_pos = np.array([env.bowlxy[0], env.bowlxy[1], 0.05], dtype=np.float32)
                _, bowl_err = env.ik_solver_4dof_locked_roll(bowl_target_pos, site_name="robotgripper")
                
                if cube_err > 0.015 or bowl_err > 0.015:
                    print(f"[Warning] Targets unreachable (cube error: {cube_err:.4f}, bowl error: {bowl_err:.4f}). Retrying reset...")
                    continue
                    
                print(f"[Success] Found target cube at: {env.cubexy}")
                print(f"[Success] Found bowl at: {env.bowlxy}")
                break
            except RuntimeError as e:
                print(f"[Warning] Setup failed (target unreachable): {e}. Retrying reset...")
                continue

        # 4. Approach the cube
        print("[Kinematics] Approaching the cube...")
        # Open gripper (1.74533 is fully open)
        env.getclose_to_cube(radius=0.03, gripper_action=1.74533, tolerance=0.003)
        
        # 5. Grab the cube using RL Grabber
        print(f"[RL Policy] Handing control to RL Agent via grab_cube...")
        grab_success = env.grab_cube(env.cubexy, type_actor="direct")
        
        if grab_success:
            print("[Success] RL Agent successfully grabbed and lifted the cube!")
            
            # 6. Move 5cm above the bowl using PID/IK
            print("[Kinematics] Moving to 5cm above the bowl...")
            target_bowl_pos = np.array([env.bowlxy[0], env.bowlxy[1], 0.05], dtype=np.float32)
            candidate_joints, spatial_error = env.ik_solver_4dof_locked_roll(
                target_bowl_pos, 
                site_name="robotgripper"
            )
            # Move to bowl keeping gripper closed (-1.0)
            env.robot_get(candidate_joints, -1.0)
            
            # 7. Release the jaw
            print("[Action] Releasing the cube into the bowl...")
            env.robot_get(candidate_joints, 1.74533)
        else:
            print("[Failure] RL Agent failed to grab or lift the cube.")
            
    except KeyboardInterrupt:
        print("\nDemonstration manually halted.")
    finally:
        print("\n==========================================================")
        print("                DEMONSTRATION RUN COMPLETE                ")
        print("==========================================================")

if __name__ == "__main__":
    run_pick_and_place_demo()
