# env/vision_utils.py
import numpy as np
import cv2
from pathlib import Path
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

# Import your friend's accurate detection and localization tools
from env.UTIL_vision_cube_detector import detect_colored_cubes
from env.UTIL_vision_multiview_cube_localizer import map_detections_to_table_candidates, cluster_multiview_candidates, WorkspaceBounds
from env.UTIL_vision_coordinate_transform import cube_table_xy_to_coarse_pregrasp_ee_xy

def findxy_backend(self, target_color: str, use_real_camera: bool = False) -> np.ndarray:
    """Multi-view analytical projection and clustering system.
    
    Replaces visual servoing by visiting static scanning poses, projecting 
    detections via homography, and fusing results for high accuracy.
    """
    if use_real_camera:
        raise NotImplementedError("Real-world camera pipeline is currently offline.")

    # Paths where calibration matrices live
    calibration_dir = Path("~/RL_Proj/calibration").expanduser()
    workspace_bounds = WorkspaceBounds()
    
    # Standard multi-view scanning joint targets
    scan_poses = {
        "center": np.array([ 0.0, -1.6, 0.8, 1.6,  0.0], dtype=np.float32),
        "left":   np.array([-0.4, -1.5, 0.7, 1.6,  0.2], dtype=np.float32),
        "right":  np.array([ 0.4, -1.5, 0.7, 1.6, -0.2], dtype=np.float32)
    }

    print(f"[Vision Backend] Engaging multi-view localization scan for: '{target_color}'")
    all_valid_candidates = []

    # Iterate through each vantage point
    for pose_name, joint_targets in scan_poses.items():
        # 1. Command the arm to travel to the static vantage point safely
        self.robot_get(joint_targets, gripper_action=-1.0)
        
        # 2. Grab the color-corrected frame from the environment
        image_rgb = self.Cam_color_corrected()
        if image_rgb is None:
            continue
            
        # 3. Load the corresponding 3x3 homography matrix for this pose
        homography_path = calibration_dir / f"homography_{pose_name}.npy"
        if not homography_path.exists():
            raise FileNotFoundError(f"Missing homography calibration file: {homography_path}")
        H_image_to_table = np.load(homography_path).astype(np.float64)

        # 4. Use their detector to find the target color candidates
        detections, _ = detect_colored_cubes(
            image_rgb,
            target_color=target_color
        )

        # 5. Transform pixels to table coordinates using their matrix mapping
        candidates = map_detections_to_table_candidates(
            pose_name=pose_name,
            detections=detections,
            H_image_to_table=H_image_to_table,
            workspace_bounds=workspace_bounds
        )

        # Collect only the points that land inside your workspace boundaries
        valid_candidates = [c for c in candidates if c["inside_workspace"]]
        all_valid_candidates.extend(valid_candidates)

    # 6. Fuse the viewpoints using their spatial clustering algorithms
    clusters = cluster_multiview_candidates(
        all_valid_candidates,
        cluster_radius_m=0.02
    )

    if not clusters:
        raise RuntimeError(f"Multi-view scan failed to localize a '{target_color}' cube.")

    # Extract the highest-confidence cluster center
    best_cluster = clusters[0]
    fused_table_xy = np.asarray(best_cluster["fused_xy"], dtype=np.float64)
    
    print(f"[Vision Backend] Target localized at Table X: {fused_table_xy[0]:.4f}, Y: {fused_table_xy[1]:.4f}")
    
    # Save the coordinates to the environment instance variable
    self.cubexy = fused_table_xy
    
    return self.cubexy