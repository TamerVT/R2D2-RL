# Project 3 demo runbook

End-to-end commands for Eval 1 / 2 / 3 in the RCS SO-101 sim. Every command
assumes:

- Working directory: `project3/`
- Conda env active: `conda activate lerobot-p3-rcs`
- `MUJOCO_GL=egl` exported (or prefixed inline as below)

## 0. Pre-flight (one-time, already done; here for reference)

```bash
# Unzip pregrasp regressor (already in r2d2_rl/outputs/pregrasp_regressor/best_pregrasp_mlp.pt)
unzip -j -o p3_required_sim_training_artifacts.zip \
      'project3_modular/outputs/pregrasp_regressor/best_pregrasp_mlp.pt' \
      -d r2d2_rl/outputs/pregrasp_regressor/

# Apply the RCS SO-101 patch (wrist camera + black robot + gray table).
# external/ is git-ignored, so a fresh RCS clone MUST be patched or the env
# fails ("fixed camera id outside valid range"). See r2d2_rl/patches/README.md.
( cd external/robot-control-stack \
  && git apply --check ../../r2d2_rl/patches/rcs_so101_project3.patch \
  && git apply         ../../r2d2_rl/patches/rcs_so101_project3.patch )

# All 55 unit tests should pass before any demo:
MUJOCO_GL=egl python -m unittest discover -s r2d2_rl/tests -p 'test_*.py'
```

## 1. Train the policy

> **The RL `align_grasp` policy has been removed and is being rebuilt from
> scratch.** The training scripts (BC warm-start + SAC) and the learned-policy
> adapters no longer exist. Until the new RL pipeline lands, every eval below
> runs on the classical `ScriptedAlignGraspPolicy` placeholder
> (move-to-belief-then-close-gripper).

## 2. Eval 1 -- single cube pick-and-place

```bash
MUJOCO_GL=egl python r2d2_rl/scripts/run_eval_sequence.py \
    --config       r2d2_rl/configs/hybrid_control_rl/eval1.yaml \
    --output-dir   r2d2_rl/outputs/eval1_run \
    --enable-watchdog --save-images
```

Pass criterion: `successes: 1/1` in stdout.

## 3. Eval 2 -- clutter (4 cubes, target=red)

```bash
MUJOCO_GL=egl python r2d2_rl/scripts/run_eval_sequence.py \
    --config       r2d2_rl/configs/hybrid_control_rl/eval2.yaml \
    --output-dir   r2d2_rl/outputs/eval2_run \
    --enable-watchdog --save-images
```

Pass criterion: `successes: 1/1`. The HSV detector + per-color belief tracker
isolate the requested target from the three distractor cubes.

## 4. Eval 3 -- multi-goal sequence (red, blue, green)

```bash
MUJOCO_GL=egl python r2d2_rl/scripts/run_eval_sequence.py \
    --config       r2d2_rl/configs/hybrid_control_rl/eval3.yaml \
    --output-dir   r2d2_rl/outputs/eval3_run \
    --enable-watchdog --save-images
```

Pass criterion: `successes: 3/3`. The executor's `run_sequence` re-localizes
the next target after each release.

## 5. Align-grasp policy status

The `align_grasp` phase currently runs the classical `ScriptedAlignGraspPolicy`
(move-to-belief-then-close-gripper). The learned RL policy has been removed and
is being rebuilt from scratch; the new policy will plug into the same
`LocalPolicy` interface the executor already uses, so the eval commands above
will not change.

In smoke tests the scripted path passes 1/1 (Eval 2) and 3/3 (Eval 3).

## 6. Outputs of each run

`<output-dir>/summary.json` -- structured per-goal trace (state machine
events, attempts, final state, failure reason).

`<output-dir>/initial_wrist.png` + `initial_external.png` -- scene at episode
start.

`<output-dir>/goalNN_<color>_wrist.png` + `_external.png` -- scene after
each goal in the sequence.

## 7. Troubleshooting

| Symptom | Fix |
|---|---|
| `Unknown target color 'X'` | Add HSV ranges for `X` to `r2d2_rl/configs/hybrid_control_rl/base.yaml` under `perception.colors`. |
| Wrist camera frame is uniform gray (no cube) | Camera placement issue. Check that `external/robot-control-stack/assets/robots/so101/so101.xml` still has the Project-3 wrist camera inside `gripper_body`. |
| Cube not visible from wrist at edge of randomization | Expected at extreme corners of the ±6 cm window. |

## 8. Hardware bring-up (Eval 1+ on real arm) -- post-demo or contingency

Not in scope of the sim demo. Outline only:

1. Wire LeRobot's `so101_follower` to `rcs_so101.hw` (LeRobot HIL-SERL patch
   already present in `external/`; needs applying + verifying).
2. Re-run camera intrinsic calibration on the real arm. The shipped
   `camera_calib.npz` is broken (fx=4487, distortion in tens).
3. Validate HSV thresholds under the venue lights; bump saturation/value
   bands if needed.
4. Run a manual single-cube pick on real, then increment to the full Eval 1.
