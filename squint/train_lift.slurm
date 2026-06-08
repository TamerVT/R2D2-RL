#!/usr/bin/env bash
# =============================================================================
# Squint SO101LiftCube training — SLURM batch job.
#
# Submit FROM the squint dir (so SLURM_SUBMIT_DIR == squint, needed for
# `import envs` and the ./.venv path):
#     cd squint && sbatch train_lift.slurm
#
# EDIT the #SBATCH lines marked  <-- EDIT  for your cluster before submitting.
# =============================================================================
#SBATCH --job-name=squint-lift
#SBATCH --partition=gpu            # <-- EDIT: your GPU partition name
#SBATCH --gres=gpu:1               # 1 GPU is enough (squint is single-GPU)
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00            # Lift converges in minutes on a 24GB GPU; 2h is generous
#SBATCH --output=squint_lift_%j.log
## #SBATCH --account=YOUR_ACCOUNT   # <-- EDIT/uncomment if your cluster requires an account
## #SBATCH --constraint=a100        # <-- optional: pin a GPU type

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
PY="$(pwd)/.venv/bin/python"

# torch wheels bundle their own CUDA runtime, so `module load cuda` is usually
# NOT required. Uncomment if your cluster needs it for the driver/Vulkan ICD:
## module load cuda/12.4

echo "===== GPU ====="; nvidia-smi || { echo "no nvidia-smi — not on a GPU node?"; exit 1; }

# --- Render smoke test: fail fast if GPU Vulkan rendering is broken ----------
# (A native-Linux NVIDIA node has libGLX_nvidia + nvidia_icd.json by default.)
echo "===== render smoke test ====="
"$PY" - <<'PYEOF'
import gymnasium as gym, envs, mani_skill.envs
e = gym.make("SO101LiftCube-v1", num_envs=4, obs_mode="rgb+segmentation", render_mode="all")
o,_ = e.reset(seed=0)
for _ in range(3):
    o,r,te,tr,i = e.step(e.action_space.sample())
print("SMOKE OK — GPU rendering works"); e.close()
PYEOF

# --- Full training -----------------------------------------------------------
# num_envs guidance (squint stores the replay buffer on the GPU):
#   ~24GB GPU (A100/3090/4090) : 1024  (squint default — fastest)
#   ~16GB GPU (V100/4080)      : 512
#   ~12GB GPU                  : 256
# Reduce --num_envs (and/or --buffer_size) if you hit CUDA OOM.
echo "===== training ====="
"$PY" train_squint.py \
  --env_id=SO101LiftCube-v1 \
  --total_timesteps=1500000 \
  --num_envs=1024 \
  --exp_name=lift_cluster \
  --capture_video \
  --save_model

echo "===== done ====="
echo "Checkpoints + eval videos are under: $(pwd)/runs/"
