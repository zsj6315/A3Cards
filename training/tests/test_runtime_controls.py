from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from training.a3_ai.runtime import RunLock, process_alive
from training.a3_ai.schema import (
    CARD_IDS,
    Action,
    ActionType,
    Observation,
    Phase,
)
from training.a3_ai.selfplay_data import (
    SelfPlaySample,
    apply_action_cap,
    cap_sample_actions,
)


def make_sample(action_count: int, target_index: int) -> SelfPlaySample:
    actions = tuple(
        Action(
            type=ActionType.PLAY,
            card_ids=(CARD_IDS[index % len(CARD_IDS)],),
            feats=np.zeros(25, dtype=np.float32),
            legal=True,
        )
        for index in range(action_count)
    )
    policy = [0.0] * action_count
    policy[target_index] = 1.0
    observation = Observation(
        global_feats=np.zeros(48, dtype=np.float32),
        card_feats=np.zeros((52, 32), dtype=np.float32),
        player_feats=np.zeros((4, 24), dtype=np.float32),
        actions=actions,
        phase=Phase.PLAY,
    )
    return SelfPlaySample(
        observation=observation,
        policy=policy,
        value=0.0,
        score=0.0,
        rank=0,
        identity=np.zeros((2, 4), dtype=np.float32),
    )


class ActionCapTest(unittest.TestCase):
    def test_short_sample_is_untouched(self) -> None:
        sample = make_sample(4, 1)
        capped, truncated = cap_sample_actions(sample, 8)
        self.assertFalse(truncated)
        self.assertIs(capped, sample)

    def test_target_action_is_always_kept(self) -> None:
        sample = make_sample(10, 7)
        capped, truncated = cap_sample_actions(sample, 3)
        self.assertTrue(truncated)
        self.assertEqual(len(capped.observation.actions), 3)
        self.assertEqual(len(capped.policy), 3)
        kept_target = capped.policy.index(1.0)
        self.assertEqual(
            capped.observation.actions[kept_target].card_ids,
            (CARD_IDS[7],),
        )

    def test_policy_alignment_is_preserved(self) -> None:
        sample = make_sample(6, 4)
        capped, _ = cap_sample_actions(sample, 2)
        self.assertEqual(len(capped.policy), len(capped.observation.actions))
        self.assertEqual(sum(1 for value in capped.policy if value > 0), 1)

    def test_apply_action_cap_reports_statistics(self) -> None:
        samples = [make_sample(2, 0), make_sample(20, 19), make_sample(9, 3)]
        capped, stats = apply_action_cap(samples, 5)
        self.assertEqual(len(capped), 3)
        self.assertEqual(stats.truncated_samples, 2)
        self.assertEqual(stats.max_actions_observed, 20)
        self.assertEqual(stats.kept_actions_total, 2 + 5 + 5)
        self.assertEqual(stats.truncated_actions, (20 - 5) + (9 - 5))

    def test_cap_is_disabled_when_none(self) -> None:
        samples = [make_sample(20, 3)]
        capped, stats = apply_action_cap(samples, None)
        self.assertEqual(stats.truncated_samples, 0)
        self.assertEqual(len(capped[0].observation.actions), 20)


class RunLockTest(unittest.TestCase):
    def test_lock_blocks_a_second_live_owner(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / ".train.lock"
            lock = RunLock(path)
            lock.acquire(run_name="first")
            try:
                self.assertTrue(path.exists())
                with self.assertRaises(RuntimeError):
                    RunLock(path).acquire(run_name="second")
            finally:
                lock.release()
            self.assertFalse(path.exists())

    def test_stale_lock_is_taken_over(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / ".train.lock"
            path.write_text(
                json.dumps({"pid": 999999, "run_name": "dead"}),
                encoding="utf-8",
            )
            lock = RunLock(path)
            lock.acquire(run_name="fresh")
            try:
                self.assertTrue(path.exists())
            finally:
                lock.release()

    def test_process_alive_for_current_process(self) -> None:
        import os

        self.assertTrue(process_alive(os.getpid()))
        self.assertFalse(process_alive(0))


if __name__ == "__main__":
    unittest.main()
