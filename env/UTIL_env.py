# env/light_utils.py
import time
import numpy as np
import mujoco
from pathlib import Path
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

def randomize_lights_method(self, n_lights: int = 3):
    """Procedural domain randomization for scene lighting.
    
    Hardcodes visual variation parameters to prevent configuration bloat.
    """
    m = self.model
    d = self.data
    rng = np.random.default_rng()

    if m.nlight == 0:
        print("[randomize_lights] WARNING: Model has 0 lights. Nothing to randomize.")
        return

    # 1) Hardcoded Domain Randomization Boundaries
    radius_xy = (0.2, 1.2)
    height = (0.5, 2.0)
    diffuse_range = (0.5, 0.7)
    ambient_range = (0.02, 0.08)
    specular_range = (0.2, 0.4)
    target = (0.0, 0.0, 0.0)
    allow_spotlights = True

    # 2) Disable default headlight to let custom shadows look rich
    if hasattr(m, "vis") and hasattr(m.vis, "headlight"):
        m.vis.headlight.active = 0
        m.vis.headlight.ambient[:] = 0.0
        m.vis.headlight.diffuse[:] = 0.0

    # 3) Turn off all previous light memory allocations
    m.light_active[:] = 0

    # 4) Select subset of lights to shuffle
    n = min(n_lights, m.nlight)
    idxs = np.arange(m.nlight)
    rng.shuffle(idxs)
    idxs = idxs[:n]

    tgt = np.array(target, dtype=float)

    # Realistic color profiles
    color_profiles = [
        np.array([1.0, 0.95, 0.88]), # Soft Warm Sunlight
        np.array([0.85, 0.92, 1.0]), # Cool Skylight / Laboratory LED
        np.array([1.0, 0.80, 0.50]), # Heavy Tungsten / Halogen
    ]

    for i in idxs:
        # Position Sampling (Cylindrical Coordinates)
        r = rng.uniform(*radius_xy)
        ang = rng.uniform(0, 2 * np.pi)
        pos = np.array([r * np.cos(ang), r * np.sin(ang), rng.uniform(*height)], dtype=float)

        # Vector pointing at center workspace target
        direction = (tgt - pos)
        direction /= (np.linalg.norm(direction) + 1e-8)
        direction += rng.uniform(-0.05, 0.05, size=3) # Slight asymmetric perturbation
        direction /= np.linalg.norm(direction)

        # Color Jitter and Scale Sampling
        if rng.random() < 0.15:
            base_color = rng.uniform(0.4, 1.0, size=3)
        else:
            base_color = rng.choice(color_profiles)
        
        color_jitter = rng.uniform(0.8, 1.2, size=3)
        final_color = np.clip(base_color * color_jitter, 0.0, 1.0)

        diffuse_scale = rng.uniform(*diffuse_range)
        ambient_scale = rng.uniform(*ambient_range)
        specular_scale = rng.uniform(*specular_range)

        # Assign values directly to MuJoCo structural memory blocks
        m.light_pos[i] = pos
        m.light_dir[i] = direction
        m.light_diffuse[i] = diffuse_scale * final_color
        m.light_ambient[i] = ambient_scale * final_color
        m.light_specular[i] = specular_scale * final_color
        m.light_active[i] = 1
        m.light_castshadow[i] = 1 if rng.random() < 0.85 else 0

        # Type Selection (Directional vs Point vs Spotlight)
        light_type_roll = rng.random()
        if light_type_roll < 0.35:
            m.light_directional[i] = 1
        elif light_type_roll < 0.70 or not allow_spotlights:
            m.light_directional[i] = 0
            m.light_attenuation[i] = np.array([1.0, rng.uniform(0.5, 2.0), rng.uniform(0.2, 1.5)])
            m.light_cutoff[i] = 180.0
        else:
            m.light_directional[i] = 0
            m.light_attenuation[i] = np.array([1.0, rng.uniform(0.2, 1.0), 0.0])
            m.light_cutoff[i] = rng.uniform(15.0, 45.0)
            m.light_exponent[i] = rng.uniform(5.0, 40.0)

    # Synchronize tracking matrices before any rendering pipeline reads
    mujoco.mj_forward(m, d)
    
