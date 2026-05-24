# `r2d2_rl/` — Project 3 workspace

All project-specific Python lives under `r2d2_rl/` so that the RCS source
tree (kept under `../external/robot-control-stack/`) doesn't shadow our
project modules.

## Layout

```
r2d2_rl/
├── README.md                  This file.
│
├── hybrid_control_rl/         YAML config loader (extends + deep_merge).
├── perception/                HSV color block detector.
├── estimation/                Pixel-to-table projection, block belief tracker.
├── planning/                  Hybrid waypoint planner (pregrasp/lift/transport/release).
├── control/                   RCS waypoint controller adapter
│                              + optional pregrasp joint regressor loader.
├── runtime/                   Hybrid task executor + RCS sim adapters.
├── envs/                      RCS Project 3 SO101 env + colored cubes.
│
├── rl/                        RL align_grasp policy (rebuilt from scratch).
│   ├── config.py              AlignGraspEnvConfig / SacTrainConfig dataclasses.
│   ├── cube_pose.py           Cube free-joint discovery + ground-truth pose.
│   ├── align_grasp_env.py     AlignGraspEnv (joint-space Gym env) + obs builder.
│   └── callbacks.py           SB3 success-rate callback.
│
├── calibration/               LeRobot SO-follower / SO-leader JSON calibration.
├── configs/hybrid_control_rl/ YAML configs (base + per-eval overrides).
├── scripts/                   Runtime entry points.
│   ├── run_hybrid_eval_sim.py        End-to-end Eval 1 in RCS sim.
│   ├── run_eval_sequence.py          Multi-goal Eval 2 / Eval 3 in RCS sim.
│   ├── train_align_grasp.py          SB3 SAC trainer for the RL align_grasp policy.
│   ├── eval_align_grasp.py           Standalone success-rate eval of a checkpoint.
│   ├── render_project3_screenshot.py Wrist + external view PNG.
│   ├── validate_pixel_to_table.py    Closed-loop projection accuracy.
│   ├── test_rcs_so101_sim.py         RCS env smoke test.
│   ├── test_wrist_camera_feed.py     Legacy MuJoCo wrist-cam demo.
│   ├── Cam_calibration.py            WIP camera intrinsic calibration.
│   ├── Cam_workflow.py               Color-detection prototype.
│   └── pid_control.py                HW2-style quintic-PID demo.
│
├── tests/                     Unit tests.
├── docs/                      Design docs (audit, revised spec, RCS overlap).
└── outputs/                   Curated artifacts + RL checkpoints.
```

## RL `align_grasp` policy

The contact-rich `align_grasp` phase is being rebuilt as a **state-based SAC**
policy (Stable-Baselines3). `AlignGraspEnv` wraps the real `Project3SO101Env`
scene: each episode snaps the arm above the cube (pregrasp regressor) and the
policy must descend, grasp, and lift it.

**The policy is joint-space.** RCS's SO-101 cartesian IK cannot move the arm in
XY (`ik_success=False` for any XY delta), so the env is created in
`ControlMode.JOINTS` and the action is `[dq1..dq5, gripper]`. This also makes
the policy yaw-aware for Stage 2 (gripper yaw is the `wrist_roll` joint).

```bash
# Train Stage 1 (fixed cube orientation):
MUJOCO_GL=egl python r2d2_rl/scripts/train_align_grasp.py \
    --output-dir r2d2_rl/outputs/align_grasp_sac_stage1 --total-timesteps 400000

# Evaluate a checkpoint (success rate over N episodes):
MUJOCO_GL=egl python r2d2_rl/scripts/eval_align_grasp.py \
    --checkpoint r2d2_rl/outputs/align_grasp_sac_stage1/final_model.zip --episodes 50

# Stage 2 (randomized cube yaw), warm-started from Stage 1:
MUJOCO_GL=egl python r2d2_rl/scripts/train_align_grasp.py --stage 2 \
    --warm-start r2d2_rl/outputs/align_grasp_sac_stage1/final_model.zip \
    --output-dir r2d2_rl/outputs/align_grasp_sac_stage2
```

The RL policy is wired into the full hybrid pipeline. Because RCS's SO-101
cartesian IK cannot do XY, the whole run uses a `ControlMode.JOINTS` env and a
joint-space controller (`control/joint_hybrid_controller.py`): the regressor
handles XY moves (approach, transport), `rcs.common.Pin` IK handles vertical
moves (lift):

```bash
MUJOCO_GL=egl python r2d2_rl/scripts/run_hybrid_eval_sim.py \
    --rl-align-grasp-checkpoint r2d2_rl/outputs/align_grasp_sac_stage1/final_model.zip \
    --save-images
```

Without `--rl-align-grasp-checkpoint` the runner uses the cartesian env + the
`ScriptedAlignGraspPolicy` placeholder, unchanged.

## Imports

The package boundary is `r2d2_rl/` itself. Scripts and tests add
`r2d2_rl/` to `sys.path` so legacy script imports stay flat:

```python
from estimation.pixel_to_table import PixelToTableProjector
from perception.color_block_detector import ColorBlockDetector
from planning.hybrid_waypoint_planner import HybridWaypointPlanner
from runtime.hybrid_task_executor import HybridTaskExecutor
```

Package-style imports also work from the repository root, e.g.
`from r2d2_rl.rl.sac import SACAgent`.

- Scripts: `Path(__file__).resolve().parents[2]` is the repo root, and
  `r2d2_rl/` is inserted into `sys.path` at the top of each script.
- Tests: `r2d2_rl/tests/__init__.py` inserts the repo root and `r2d2_rl/`
  into `sys.path`, and exposes `BASE_CONFIG_PATH` for config-loading tests.
- Repo-root `../conftest.py` does the same for any pytest-based runs.

## Running things

From the repo root (`project3/`), with the `lerobot-p3-rcs` conda env active:

```bash
# Full pipeline end-to-end (Eval 1):
MUJOCO_GL=egl python r2d2_rl/scripts/run_hybrid_eval_sim.py --save-images

# Multi-goal Eval 2 / Eval 3:
MUJOCO_GL=egl python r2d2_rl/scripts/run_eval_sequence.py \
    --config r2d2_rl/configs/hybrid_control_rl/eval3.yaml --save-images

# Wrist + external screenshot:
MUJOCO_GL=egl python r2d2_rl/scripts/render_project3_screenshot.py --external-view

# Pixel-to-table validation (legacy lerobot-p3 env):
conda activate lerobot-p3
MUJOCO_GL=egl python r2d2_rl/scripts/validate_pixel_to_table.py --headless

# Tests (works in both envs):
python -m unittest discover -s r2d2_rl/tests -p 'test_*.py'
```

The hybrid sim uses the patched SO101 `robotwrist` camera and 2 cm cube
assets. Its approach phase uses the pregrasp xy->joint regressor by default;
pass `--no-use-pregrasp-regressor` for legacy Cartesian waypoint debugging.

Without an RL checkpoint the `align_grasp` phase uses `ScriptedAlignGraspPolicy`
(`runtime/rcs_sim_adapters.py`), a placeholder that moves to the belief mean and
closes the gripper. With `--rl-align-grasp-checkpoint` the trained SAC policy
(`runtime/rl_align_grasp_policy.py`) runs instead — see the **RL `align_grasp`
policy** section above.
