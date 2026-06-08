# Squint on the uni cluster (native-Linux GPU)

This is a vendored copy of [aalmuzairee/squint](https://github.com/aalmuzairee/squint)
(visual SAC for the SO-101 arm, ManiSkill3) pinned at upstream commit `2a1f6e8`,
plus two scripts for running it on a SLURM cluster:

- `setup_cluster.sh` — builds the Python env (run once, on a **login** node).
- `train_lift.slurm` — trains `SO101LiftCube-v1` (submit to a **GPU** node).

## Why the cluster (and not the laptop)
ManiSkill3 / SAPIEN needs **GPU-parallel simulation + Vulkan rendering with
CUDA↔Vulkan interop**. That requires a **native-Linux NVIDIA GPU**:
- WSL2 → no NVIDIA Vulkan / no interop (rendering impossible).
- Native Windows → ManiSkill marks GPU sim as unsupported (CPU sim only).
A normal Linux GPU node has `libGLX_nvidia.so.0` + `nvidia_icd.json` already, so
it "just works".

## Quickstart
```bash
# 1. Clone this branch on the cluster
git clone -b Tamer git@github.com:TamerVT/R2D2-RL.git
cd R2D2-RL/squint            # NOTE: squint lives at repo root on this branch
                             #       (project3/ contents are the repo root)

# 2. Build the env — on a LOGIN node (needs internet)
bash setup_cluster.sh        # ~5-10 min: torch cu124 + ManiSkill3 + deps into ./.venv

# 3. Edit the SBATCH header for your cluster
#    (partition name, --account if required, GPU type/time)
$EDITOR train_lift.slurm

# 4. Submit (from the squint dir!)
sbatch train_lift.slurm
```

## What you get
- The job first runs a **render smoke test** — if GPU Vulkan rendering is broken
  it fails immediately with a clear message (rather than wasting the allocation).
- Training of `SO101LiftCube-v1` to 1.5M steps. On a 24GB GPU this is minutes;
  Lift typically converges well before 1.5M.
- Outputs under `squint/runs/<run_name>/`: model checkpoints + eval rollout
  **videos** (the grasp-and-lift demo) thanks to `--capture_video --save_model`.

## Tuning knobs (in `train_lift.slurm`)
- `--num_envs` — scale to GPU VRAM: `1024` (~24GB, fastest) / `512` (~16GB) /
  `256` (~12GB). The replay buffer is GPU-resident, so this is the main OOM lever.
- `--total_timesteps` — reduce for a quick run; raise if not yet converged.
- Other tasks: swap `--env_id` for `SO101ReachCube-v1`, `SO101PlaceCube-v1`,
  `SO101StackCube-v1`, etc. (see upstream `README.md`).

## Eval / video from a checkpoint
```bash
.venv/bin/python train_squint.py --evaluate \
  --checkpoint=runs/<run_name>/<ckpt>.pt --env_id=SO101LiftCube-v1
```

## Notes
- If `curl | sh` (uv install) is blocked, use `pip install --user uv` then re-run.
- `module load cuda/...` is usually **not** needed — the torch wheels bundle CUDA.
  Uncomment that line in the slurm script only if your cluster requires it.
- Real-robot deploy (`deploy.py`, `tune_camera.py`) is out of scope here — sim
  training first. `lerobot[feetech]` is installed for parity but unused in sim.
