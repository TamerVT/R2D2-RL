# Vision-guided pick-and-place with an SO-101 arm

An SO-101 robot arm with a **wrist-mounted camera** finds a colored cube, picks it up and puts it in a bowl. It works **in simulation (MuJoCo)**.
ETH Zurich, Robot Learning course project, 2026.

![Wrist camera view in simulation: the detector marks the target as it moves](docs/wrist_camera.gif)

*Wrist camera view in simulation. The small circle marks where the detector places the target.*

## How it works

```
wrist camera -> color detection -> pixel to table position -> Kalman filter per cube
             -> waypoint planner -> grasp -> lift, move, release
                       ^                         |
                       +-- lost the cube: back off and look again
```

- **Classical control** moves the arm between waypoints. Only the **grasp**, where contact matters, is meant to be learned (reinforcement learning, SAC).
- If the cube disappears from view, a state machine backs off and searches again.
- Camera pixels map to table positions with a **median error of 0.26 cm** in simulation (24 of 25 test positions gave an estimate).

| Part | Where | Status |
|---|---|---|
| Color detection, tracking, planning, state machine | `r2d2_rl/perception`, `estimation`, `planning`, `runtime` | works in simulation |
| Grasp in the demo on this branch | `r2d2_rl/runtime/rcs_sim_adapters.py` | scripted |
| SAC training for the grasp | `r2d2_rl/scripts/train_pick101_rcs_lift.py` | training code and a checkpoint; not used in the demo |
| Later learned-grasp experiments | branch `clean_restart` | separate code base |
| Real arm | | not part of this result |

## Run it

The camera check needs only Python 3.12, `numpy`, `pyyaml`, `opencv-python` and `mujoco==3.8.0`:

```bash
MUJOCO_GL=egl python r2d2_rl/scripts/validate_pixel_to_table.py --headless
```

The full pipeline runs on [RobotControlStack](https://github.com/RobotControlStack/robot-control-stack) (Python 3.11, MuJoCo 3.2.6):

```bash
MUJOCO_GL=egl python r2d2_rl/scripts/run_hybrid_eval_sim.py --save-images
python -m unittest discover -s r2d2_rl/tests -t r2d2_rl -p 'test_*.py'
```

More detail: [workspace overview](r2d2_rl/README.md), [wrist camera setup](SIM_WRIST_CAMERA_README.md), [design](r2d2_rl/docs/HYBRID_CONTROL_RL_TRAJECTORY_SPEC_REVISED.md).
The `hw*` folders are ETH course material that some scripts still import.

## Team

A team project; see the contributor list. Tamer van Teeffelen wrote the hybrid pipeline, the SAC trainer and the simulation setup.
