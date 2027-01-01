"""Train pick-101 SAC on the Project 3/RCS SO-101 scene.

This is intentionally close to ``external/pick-101/train_lift.py``: same SAC
policy class, same VecNormalize usage, same pick-101 reward versions. The only
substitution is the Gym env, which is backed by the patched RCS scene used by
the hybrid pipeline.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from datetime import datetime
from pathlib import Path

import torch
import yaml
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback, EvalCallback
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

PROJECT3_ROOT = Path(__file__).resolve().parents[2]
SIMULATION = PROJECT3_ROOT / "simulation"
PICK101_ROOT = PROJECT3_ROOT / "external" / "pick-101"
for path in (SIMULATION, PICK101_ROOT):
    str_path = str(path)
    if str_path not in sys.path:
        sys.path.insert(0, str_path)

from envs.pick101_rcs_lift_env import Pick101RcsLiftEnv
from src.callbacks.plot_callback import PlotLearningCurveCallback


def load_config(config_path: str | Path) -> dict:
    with Path(config_path).open() as f:
        return yaml.safe_load(f)


def make_env(env_cfg: dict) -> Pick101RcsLiftEnv:
    cube_xy = env_cfg.get("cube_xy", [0.25, 0.0])
    return Pick101RcsLiftEnv(
        render_mode=None,
        max_episode_steps=env_cfg.get("max_episode_steps", 300),
        action_scale=env_cfg.get("action_scale", 0.02),
        lift_height=env_cfg.get("lift_height", 0.08),
        hold_steps=env_cfg.get("hold_steps", 150),
        reward_type=env_cfg.get("reward_type", "dense"),
        reward_version=env_cfg.get("reward_version", "v11"),
        curriculum_stage=env_cfg.get("curriculum_stage", 3),
        lock_wrist=env_cfg.get("lock_wrist", True),
        cube_color=env_cfg.get("cube_color", "green"),
        cube_xy=(float(cube_xy[0]), float(cube_xy[1])),
        cube_jitter_xy=env_cfg.get("cube_jitter_xy", 0.02),
        cube_z=env_cfg.get("cube_z", 0.01),
        cube_size_cm=env_cfg.get("cube_size_cm", 2),
        robot_z_offset=env_cfg.get("robot_z_offset", -0.03),
        settle_steps=env_cfg.get("settle_steps", 50),
    )


class SaveVecNormalizeCallback(BaseCallback):
    """Save VecNormalize stats alongside checkpoints for valid diagnostics."""

    def __init__(self, save_freq: int, save_path: Path, verbose: int = 0) -> None:
        super().__init__(verbose=verbose)
        self.save_freq = int(save_freq)
        self.save_path = save_path

    def _on_step(self) -> bool:
        if self.save_freq > 0 and self.n_calls % self.save_freq == 0:
            vec_norm = self.model.get_vec_normalize_env()
            if vec_norm is not None:
                self.save_path.mkdir(parents=True, exist_ok=True)
                vec_norm.save(str(self.save_path / f"vec_normalize_{self.num_timesteps}_steps.pkl"))
        return True


def _latest_checkpoint(run_dir: Path) -> tuple[Path, int]:
    checkpoints = list((run_dir / "checkpoints").glob("*.zip"))

    def step_number(path: Path) -> int:
        for part in path.stem.split("_"):
            if part.isdigit():
                return int(part)
        return 0

    checkpoints = sorted(checkpoints, key=step_number)
    if not checkpoints:
        raise ValueError(f"No checkpoints found in {run_dir / 'checkpoints'}")
    latest = checkpoints[-1]
    return latest, step_number(latest)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=SIMULATION / "configs" / "pick101_rcs" / "curriculum_stage3.yaml",
    )
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--pretrained", type=Path, default=None)
    parser.add_argument("--timesteps", type=int, default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    exp_cfg = config["experiment"]
    train_cfg = config["training"]
    sac_cfg = config["sac"]
    env_cfg = config["env"]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_dir = Path(exp_cfg["base_dir"])
    output_dir = base_dir / exp_cfg["name"] / (f"{timestamp}_resumed" if args.resume else timestamp)
    output_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(args.config, output_dir / "config.yaml")

    resume_dir = args.resume
    if resume_dir is not None:
        with (output_dir / "RESUME_INFO.txt").open("w") as f:
            f.write(f"Resumed from: {resume_dir}\n")
            f.write(f"Timestamp: {timestamp}\n")

    env = DummyVecEnv([lambda: make_env(env_cfg)])
    vec_normalize_path = resume_dir / "vec_normalize.pkl" if resume_dir is not None else None
    if vec_normalize_path is not None:
        if not vec_normalize_path.exists():
            raise ValueError(f"vec_normalize.pkl not found: {vec_normalize_path}")
        env = VecNormalize.load(str(vec_normalize_path), env)
        env.training = True
        print(f"Loaded normalization stats from {vec_normalize_path}")
    else:
        env = VecNormalize(
            env,
            norm_obs=env_cfg["normalize_obs"],
            norm_reward=env_cfg["normalize_reward"],
        )

    eval_env = DummyVecEnv([lambda: make_env(env_cfg)])
    if vec_normalize_path is not None and vec_normalize_path.exists():
        eval_env = VecNormalize.load(str(vec_normalize_path), eval_env)
        eval_env.training = False
        eval_env.norm_reward = False
    else:
        eval_env = VecNormalize(
            eval_env,
            norm_obs=env_cfg["normalize_obs"],
            norm_reward=False,
            training=False,
        )

    resume_step = 0
    pretrained = args.pretrained or train_cfg.get("pretrained")
    if resume_dir is not None:
        checkpoint, resume_step = _latest_checkpoint(resume_dir)
        model = SAC.load(checkpoint, env=env, device=device)
        model.tensorboard_log = str(output_dir / "tensorboard")
        print(f"Resumed from {checkpoint} (step {resume_step})")
        with (output_dir / "RESUME_INFO.txt").open("a") as f:
            f.write(f"Checkpoint: {checkpoint}\n")
            f.write(f"Resume step: {resume_step}\n")
    elif pretrained:
        pretrained_path = Path(pretrained)
        if not pretrained_path.exists():
            raise ValueError(f"Pretrained model not found: {pretrained_path}")
        model = SAC.load(pretrained_path, env=env, device=device)
        model.tensorboard_log = str(output_dir / "tensorboard")
        model.num_timesteps = 0
        model._episode_num = 0
        model.replay_buffer.reset()
        print(f"Loaded pretrained weights from {pretrained_path}")
    else:
        model = SAC(
            "MlpPolicy",
            env,
            learning_rate=sac_cfg["learning_rate"],
            buffer_size=sac_cfg["buffer_size"],
            learning_starts=sac_cfg["learning_starts"],
            batch_size=sac_cfg["batch_size"],
            tau=sac_cfg["tau"],
            gamma=sac_cfg["gamma"],
            train_freq=sac_cfg["train_freq"],
            gradient_steps=sac_cfg["gradient_steps"],
            verbose=1,
            seed=train_cfg["seed"],
            device=device,
            tensorboard_log=str(output_dir / "tensorboard"),
        )

    checkpoint_callback = CheckpointCallback(
        save_freq=train_cfg["save_freq"],
        save_path=str(output_dir / "checkpoints"),
        name_prefix="sac_lift",
    )
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=str(output_dir / "best_model"),
        log_path=str(output_dir / "eval_logs"),
        eval_freq=train_cfg["eval_freq"],
        deterministic=True,
        render=False,
    )
    plot_callback = PlotLearningCurveCallback(
        run_dir=output_dir,
        save_freq=train_cfg["save_freq"],
        verbose=1,
        resume_step=resume_step,
    )
    vec_callback = SaveVecNormalizeCallback(
        save_freq=train_cfg["save_freq"],
        save_path=output_dir / "normalization",
    )

    timesteps = args.timesteps if args.timesteps is not None else train_cfg["timesteps"]
    reset_num_timesteps = resume_dir is None
    print(f"\nStarting Project 3/RCS lift training for {timesteps} timesteps...")
    print("Action space: delta XYZ + gripper (4 dims)")
    print(f"Output directory: {output_dir}")

    model.learn(
        total_timesteps=timesteps,
        callback=[checkpoint_callback, eval_callback, plot_callback, vec_callback],
        progress_bar=True,
        reset_num_timesteps=reset_num_timesteps,
    )

    model.save(output_dir / "final_model")
    env.save(str(output_dir / "vec_normalize.pkl"))
    print(f"\nTraining complete! Model saved to {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
