"""Tests for the pick-101 align/grasp deployment adapter."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from simulation.estimation.block_belief import BlockBelief
from simulation.runtime.pick101_align_grasp_policy import (
    build_pick101_observation,
    normalize_pick101_observation,
    pick101_action_to_controller,
    resolve_pick101_artifacts,
)


class _FakeEnv:
    def __init__(self) -> None:
        data = SimpleNamespace(
            qpos=np.arange(10, dtype=np.float64),
            qvel=np.arange(20, 30, dtype=np.float64),
        )
        self._sim = SimpleNamespace(data=data, model=SimpleNamespace(nsite=0))

    def get_wrapper_attr(self, name: str):
        if name != "sim":
            raise AttributeError(name)
        return self._sim


class _FakeController:
    def __init__(self) -> None:
        self.env = _FakeEnv()
        self.last_obs = {"robot": {"xyzrpy": np.array([0.2, -0.1, 0.07, 1.0, 0.2, -0.3])}}


class Pick101AdapterTest(unittest.TestCase):
    def test_action_mapping_matches_pick101_scale_and_rcs_gripper(self) -> None:
        delta, gripper = pick101_action_to_controller(
            np.array([1.0, -0.5, 0.25, -1.0]),
            action_scale=0.02,
        )

        np.testing.assert_allclose(delta, [0.02, -0.01, 0.005])
        self.assertEqual(gripper, 0.0)

        _, gripper_open = pick101_action_to_controller(np.array([0.0, 0.0, 0.0, 1.0]))
        self.assertEqual(gripper_open, 1.0)

    def test_build_observation_uses_pick101_order(self) -> None:
        belief = BlockBelief(color="green", mean_xy=np.array([0.21, -0.03]), initialized=True)
        obs = build_pick101_observation(_FakeController(), belief, cube_z=0.015)

        self.assertEqual(obs.shape, (21,))
        np.testing.assert_allclose(obs[:6], np.arange(6))
        np.testing.assert_allclose(obs[6:12], np.arange(20, 26))
        np.testing.assert_allclose(obs[12:15], [0.2, -0.1, 0.07])
        np.testing.assert_allclose(obs[15:18], [1.0, 0.2, -0.3])
        np.testing.assert_allclose(obs[18:21], [0.21, -0.03, 0.015])

    def test_normalize_without_vec_returns_batched_obs(self) -> None:
        obs = np.arange(21, dtype=np.float32)
        normalized = normalize_pick101_observation(obs, None)

        self.assertEqual(normalized.shape, (1, 21))
        np.testing.assert_allclose(normalized[0], obs)

    def test_resolve_pick101_run_prefers_best_model_and_vec_stats(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run / "best_model").mkdir()
            (run / "checkpoints").mkdir()
            best = run / "best_model" / "best_model.zip"
            checkpoint = run / "checkpoints" / "sac_lift_100000_steps.zip"
            vec = run / "vec_normalize.pkl"
            best.touch()
            checkpoint.touch()
            vec.touch()

            artifacts = resolve_pick101_artifacts(run_dir=run)

        self.assertIsNotNone(artifacts)
        assert artifacts is not None
        self.assertEqual(artifacts.model_path, best)
        self.assertEqual(artifacts.vec_normalize_path, vec)


if __name__ == "__main__":
    unittest.main()
