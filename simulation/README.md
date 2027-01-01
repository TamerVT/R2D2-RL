# Simulated pick-and-place

| Folder | What it does |
|---|---|
| `perception`, `estimation` | find colored cubes in the wrist image, project them onto the table, track each one with a Kalman filter |
| `planning`, `control` | waypoints for reaching, lifting, moving and releasing, and the controller that follows them |
| `runtime` | the state machine that runs a whole pick, including recovery when a cube is lost |
| `envs`, `configs`, `checkpoints` | the SO-101 scene, the reinforcement learning environment, its settings and a trained policy |
| `tests` | unit tests |

## Setup

The camera check and most tests run with Python 3.12 and `numpy pyyaml opencv-python scipy gymnasium mujoco==3.8.0`:

```bash
MUJOCO_GL=egl python simulation/scripts/validate_pixel_to_table.py --headless
python -m unittest discover -s simulation/tests -t simulation -p 'test_*.py'
```

The full pipeline uses [RobotControlStack](https://github.com/RobotControlStack/robot-control-stack) (Python 3.11, MuJoCo 3.2.6).
Clone it to `external/robot-control-stack`, apply [our patch](patches/README.md) and install it. Training also needs the
`pick-101` project in `external/pick-101`, because it reuses that project's reward functions. Tests that need either one are skipped without it.

```bash
# one cube, scripted grasp
MUJOCO_GL=egl python simulation/scripts/run_hybrid_eval_sim.py --no-use-pregrasp-regressor --save-images

# three cubes in a given order, grasp learned with SAC
MUJOCO_GL=egl python simulation/scripts/run_eval_sequence.py --no-use-pregrasp-regressor --save-images \
    --config simulation/configs/hybrid_control_rl/eval3.yaml \
    --pick101-policy simulation/checkpoints/sac_lift_1200000_steps.zip \
    --pick101-vec-normalize simulation/checkpoints/vec_normalize_1200000_steps.pkl
```
