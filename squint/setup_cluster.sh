#!/usr/bin/env bash
# =============================================================================
# Squint cluster setup  —  run ONCE on a LOGIN node (needs internet).
#
# Builds an isolated Python 3.10 venv (./.venv) with torch cu124 + ManiSkill3 +
# all squint deps, mirroring the setup that was validated locally. GPU / Vulkan
# rendering is NOT tested here (login nodes usually lack a GPU) — that happens in
# the SLURM job (train_lift.slurm runs a render smoke test first).
#
# Usage:
#   cd squint
#   bash setup_cluster.sh
# =============================================================================
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"
echo "[squint-setup] working dir: $HERE"

# --- 1. uv (fast installer) --------------------------------------------------
# If your cluster blocks `curl | sh`, instead run:  pip install --user uv
if ! command -v uv >/dev/null 2>&1; then
  echo "[squint-setup] installing uv to ~/.local/bin ..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="$HOME/.local/bin:$PATH"
uv --version

# --- 2. virtual env ----------------------------------------------------------
uv venv --python 3.10 .venv
PY="$HERE/.venv/bin/python"

# --- 3. torch (cu124) FIRST, pinned -----------------------------------------
uv pip install --python "$PY" torch==2.6.0 torchvision==0.21.0 \
  --index-url https://download.pytorch.org/whl/cu124

# --- 4. everything else, with torch pinned so nothing downgrades it ----------
CONSTRAINTS="$(mktemp)"
printf 'torch==2.6.0+cu124\ntorchvision==0.21.0+cu124\n' > "$CONSTRAINTS"
uv pip install --python "$PY" \
  --constraint "$CONSTRAINTS" \
  --extra-index-url https://download.pytorch.org/whl/cu124 \
  --index-strategy unsafe-best-match \
  tensordict==0.7.2 torchrl==0.7.2 mani_skill_nightly gymnasium \
  tyro tqdm wandb "opencv-python==4.12.0.88" "lerobot[feetech]==0.4.3"
rm -f "$CONSTRAINTS"

# --- 5. CPU-only import verification (no GPU needed) -------------------------
"$PY" - <<'PYEOF'
import torch, mani_skill, gymnasium as gym
import envs  # registers the SO101* tasks (must run from the squint dir)
tasks = [e for e in gym.envs.registry.keys() if "SO101" in e]
print("torch        :", torch.__version__)
print("mani_skill   :", mani_skill.__version__)
print("SO101 tasks  :", tasks)
assert "SO101LiftCube-v1" in tasks, "SO101LiftCube-v1 not registered!"
print("[squint-setup] imports OK")
PYEOF

echo ""
echo "[squint-setup] DONE. venv: $HERE/.venv"
echo "[squint-setup] Next: edit the #SBATCH header in train_lift.slurm, then:  sbatch train_lift.slurm"
