"""Fine-tune the 1.2 M pick-101 SAC teacher with a progressive init/yaw curriculum.

Resumes directly from a state SAC checkpoint (obs/action spaces unchanged) into
:class:`Pick101RcsLiftCurriculumEnv`, which widens cube XY / yaw / arm-init
ranges with a curriculum-progress scalar and applies a circle-drift penalty.

See ``by-searching-up-the-gleaming-bonbon.md`` for the approved plan.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from collections import deque
from datetime import datetime
from pathlib import Path

import numpy as np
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

from envs.pick101_rcs_curriculum_env import Pick101RcsLiftCurriculumEnv  # noqa: E402
from src.callbacks.plot_callback import PlotLearningCurveCallback  # noqa: E402


def load_config(config_path: str | Path) -> dict:
    with Path(config_path).open() as f:
        return yaml.safe_load(f)


def make_env(env_cfg: dict, curriculum_cfg: dict) -> Pick101RcsLiftCurriculumEnv:
    cube_xy = env_cfg.get("cube_xy", [0.25, 0.0])
    return Pick101RcsLiftCurriculumEnv(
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
        cube_z=env_cfg.get("cube_z", 0.01),
        cube_size_cm=env_cfg.get("cube_size_cm", 2),
        robot_z_offset=env_cfg.get("robot_z_offset", -0.03),
        settle_steps=env_cfg.get("settle_steps", 50),
        # Curriculum widths
        base_xy_jitter=curriculum_cfg.get("base_xy_jitter", 0.02),
        max_xy_jitter=curriculum_cfg.get("max_xy_jitter", 0.08),
        base_yaw_deg=curriculum_cfg.get("base_yaw_deg", 0.0),
        max_yaw_deg=curriculum_cfg.get("max_yaw_deg", 45.0),
        base_arm_xy_offset=curriculum_cfg.get("base_arm_xy_offset", 0.005),
        max_arm_xy_offset=curriculum_cfg.get("max_arm_xy_offset", 0.035),
        base_arm_z_low=curriculum_cfg.get("base_arm_z_low", 0.035),
        base_arm_z_high=curriculum_cfg.get("base_arm_z_high", 0.045),
        max_arm_z_extra=curriculum_cfg.get("max_arm_z_extra", 0.025),
        circle_radius=curriculum_cfg.get("circle_radius", 0.04),
        circle_penalty_base=curriculum_cfg.get("circle_penalty_base", 25.0),
        circle_penalty_slope=curriculum_cfg.get("circle_penalty_slope", 50.0),
        circle_penalty_warmup_until=curriculum_cfg.get("circle_penalty_warmup_until", 0.3),
        drop_penalty_extra=curriculum_cfg.get("drop_penalty_extra", 8.0),
        lift_progress_cap=curriculum_cfg.get("lift_progress_cap", 1.0),
    )


class SaveVecNormalizeCallback(BaseCallback):
    """Save VecNormalize stats alongside checkpoints."""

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


class CurriculumCallback(BaseCallback):
    """Advance the env's curriculum-progress scalar p ∈ [0, 1] linearly with
    training timesteps, with an optional success-gated freeze.

    The schedule is:
        ``p = num_timesteps / total_curriculum_steps`` clamped to ``[0, 1]``.

    Success gate: if the rolling success rate over the last ``window`` episodes
    drops below ``threshold`` for ``stall_grace`` consecutive steps, freeze
    ``p`` at the last-good value until success recovers.
    """

    def __init__(
        self,
        total_curriculum_steps: int = 1_000_000,
        success_threshold: float = 0.4,
        success_window: int = 100,
        stall_grace: int = 20_000,
        verbose: int = 0,
    ) -> None:
        super().__init__(verbose=verbose)
        self.total_curriculum_steps = int(total_curriculum_steps)
        self.success_threshold = float(success_threshold)
        self.success_window = int(success_window)
        self.stall_grace = int(stall_grace)
        self._results: deque[float] = deque(maxlen=success_window)
        self._frozen_at: float | None = None
        self._stall_steps_remaining: int = 0

    def _on_training_start(self) -> None:
        # Initialise the env's progress to whatever the linear schedule says
        # at num_timesteps (handy if SAC.load brought a non-zero count).
        p = self._linear_progress()
        self._set_env_progress(p)
        if self.verbose:
            print(f"[curriculum] starting at p={p:.3f}")

    def _on_step(self) -> bool:
        # Track per-episode success.
        for done, info in zip(self.locals.get("dones", []), self.locals.get("infos", [])):
            if done and isinstance(info, dict):
                self._results.append(1.0 if info.get("is_success") else 0.0)

        target_p = self._linear_progress()
        current_p = float(self._frozen_at) if self._frozen_at is not None else target_p

        if len(self._results) >= self._results.maxlen:
            success_rate = float(np.mean(self._results))
            if success_rate < self.success_threshold and self._frozen_at is None:
                # Begin a stall countdown -- freeze if not recovered in time.
                self._stall_steps_remaining -= int(self.locals.get("n_envs", 1) or 1)
                if self._stall_steps_remaining <= 0:
                    self._frozen_at = current_p
                    if self.verbose:
                        print(
                            f"[curriculum] freezing at p={current_p:.3f} "
                            f"(success rate {success_rate:.2f} < {self.success_threshold:.2f})"
                        )
            elif success_rate >= self.success_threshold and self._frozen_at is not None:
                # Unfreeze once success recovers.
                if self.verbose:
                    print(
                        f"[curriculum] unfreezing at p={current_p:.3f} "
                        f"(success rate {success_rate:.2f} recovered)"
                    )
                self._frozen_at = None
                self._stall_steps_remaining = self.stall_grace
            else:
                self._stall_steps_remaining = self.stall_grace

        new_p = float(self._frozen_at) if self._frozen_at is not None else target_p
        self._set_env_progress(new_p)
        self.logger.record("curriculum/progress", float(new_p))
        self.logger.record("curriculum/target_progress", float(target_p))
        if self._results:
            self.logger.record("curriculum/recent_success_rate", float(np.mean(self._results)))
        self.logger.record("curriculum/frozen", float(self._frozen_at is not None))
        return True

    def _linear_progress(self) -> float:
        if self.total_curriculum_steps <= 0:
            return 1.0
        return float(min(1.0, max(0.0, self.num_timesteps / self.total_curriculum_steps)))

    def _set_env_progress(self, p: float) -> None:
        vec_env = self.training_env
        try:
            vec_env.env_method("set_progress", float(p))
        except AttributeError:
            # Single underlying env exposes set_progress directly.
            inner = getattr(vec_env, "envs", [vec_env])[0]
            set_progress = getattr(inner, "set_progress", None)
            if set_progress is not None:
                set_progress(float(p))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=SIMULATION / "configs" / "pick101_rcs" / "curriculum_finetune.yaml",
    )
    parser.add_argument("--teacher", type=Path, default=None,
                        help="Override teacher checkpoint .zip (otherwise from config).")
    parser.add_argument("--timesteps", type=int, default=None)
    parser.add_argument("--smoke", action="store_true", help="5k-step smoke run.")
    args = parser.parse_args()

    config = load_config(args.config)
    exp_cfg = config["experiment"]
    train_cfg = config["training"]
    sac_cfg = config["sac"]
    env_cfg = config["env"]
    curriculum_cfg = config.get("curriculum", {})

    teacher_path = Path(args.teacher) if args.teacher is not None else Path(train_cfg["teacher_checkpoint"])
    if not teacher_path.exists():
        raise ValueError(f"Teacher checkpoint not found: {teacher_path}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(exp_cfg["base_dir"]) / exp_cfg["name"] / f"{timestamp}_curr"
    output_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(args.config, output_dir / "config.yaml")
    with (output_dir / "TEACHER.txt").open("w") as f:
        f.write(f"Teacher checkpoint: {teacher_path}\n")

    # Training env -- fresh VecNormalize (teacher's stats are stale).
    train_env = DummyVecEnv([lambda: make_env(env_cfg, curriculum_cfg)])
    train_env = VecNormalize(
        train_env,
        norm_obs=env_cfg.get("normalize_obs", True),
        norm_reward=env_cfg.get("normalize_reward", True),
    )

    # Eval env -- same scene, frozen normalization, no reward normalization.
    eval_env = DummyVecEnv([lambda: make_env(env_cfg, curriculum_cfg)])
    eval_env = VecNormalize(
        eval_env,
        norm_obs=env_cfg.get("normalize_obs", True),
        norm_reward=False,
        training=False,
    )
    # Mirror the training stats into eval (eval gets frozen via training=False).
    eval_env.obs_rms = train_env.obs_rms

    model = SAC.load(teacher_path, env=train_env, device=device)
    model.tensorboard_log = str(output_dir / "tensorboard")
    # Treat the fine-tune as a fresh training cycle starting at step 0.
    model.num_timesteps = 0
    model._episode_num = 0
    model.replay_buffer.reset()

    # Optional ent_coef floor: prevent the collapsed teacher entropy from
    # killing exploration. Implementing as a hard floor by re-initialising
    # log_ent_coef whenever it would dip below the floor. Disabled by default.
    ent_floor = float(sac_cfg.get("ent_coef_floor", 0.0))
    if ent_floor > 0.0 and hasattr(model, "log_ent_coef") and model.log_ent_coef is not None:
        with torch.no_grad():
            current = float(torch.exp(model.log_ent_coef).item())
            if current < ent_floor:
                model.log_ent_coef.fill_(float(np.log(ent_floor)))
                print(f"[ent_coef] reset to floor {ent_floor:.4f} (was {current:.5f})")

    print(f"Loaded teacher {teacher_path}")

    timesteps = args.timesteps if args.timesteps is not None else int(train_cfg["timesteps"])
    if args.smoke:
        timesteps = min(timesteps, 5_000)

    checkpoint_callback = CheckpointCallback(
        save_freq=train_cfg.get("save_freq", 100_000),
        save_path=str(output_dir / "checkpoints"),
        name_prefix="sac_curr",
    )
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=str(output_dir / "best_model"),
        log_path=str(output_dir / "eval_logs"),
        eval_freq=train_cfg.get("eval_freq", 10_000),
        n_eval_episodes=train_cfg.get("eval_episodes", 10),
        deterministic=True,
        render=False,
    )
    plot_callback = PlotLearningCurveCallback(
        run_dir=output_dir,
        save_freq=train_cfg.get("save_freq", 100_000),
        verbose=1,
        resume_step=0,
    )
    vec_callback = SaveVecNormalizeCallback(
        save_freq=train_cfg.get("save_freq", 100_000),
        save_path=output_dir / "normalization",
    )
    curriculum_callback = CurriculumCallback(
        total_curriculum_steps=curriculum_cfg.get("total_curriculum_steps", timesteps),
        success_threshold=curriculum_cfg.get("success_gate_threshold", 0.4),
        success_window=curriculum_cfg.get("success_gate_window", 100),
        stall_grace=curriculum_cfg.get("success_gate_stall_grace", 20_000),
        verbose=1,
    )

    print(f"\nFine-tune target: {timesteps} timesteps")
    print(f"Output directory: {output_dir}")

    model.learn(
        total_timesteps=timesteps,
        callback=[checkpoint_callback, eval_callback, plot_callback, vec_callback, curriculum_callback],
        progress_bar=True,
        reset_num_timesteps=True,
    )

    model.save(output_dir / "final_model")
    train_env.save(str(output_dir / "vec_normalize.pkl"))
    print(f"\nFine-tune complete! Model saved to {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
