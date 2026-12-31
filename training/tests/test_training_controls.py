from __future__ import annotations

import unittest

from training.a3_ai.benchmark import split_samples
from training.a3_ai.config import load_config
from training.a3_ai.verify import VerifyController


class ConfigTest(unittest.TestCase):
    def test_load_local_config(self) -> None:
        config = load_config("training/configs/train.json")
        self.assertEqual(config.run_name, "a3-ai-local")
        self.assertGreater(config.training.max_steps, 0)
        self.assertGreater(config.training.verify_interval, 0)
        self.assertEqual(config.dashboard.port, 8765)
        self.assertEqual(config.model_server.port, 8766)
        self.assertEqual(
            config.benchmark.model_url,
            "http://127.0.0.1:8766/predict",
        )

    def test_load_server_config(self) -> None:
        config = load_config("training/configs/train.server.json")
        self.assertEqual(config.run_name, "a3-ai-server")
        self.assertGreaterEqual(config.training.max_steps, 1000)
        self.assertEqual(config.dashboard.host, "0.0.0.0")
        self.assertEqual(config.model_server.host, "127.0.0.1")


class VerifyControllerTest(unittest.TestCase):
    def test_max_mode_lr_reduce_then_stop(self) -> None:
        controller = VerifyController(
            mode="max",
            patience=2,
            min_delta=0.0,
            max_lr_drops=1,
        )
        self.assertFalse(controller.update(0.5).reduce_lr)
        self.assertFalse(controller.update(0.5).reduce_lr)
        decision = controller.update(0.5)
        self.assertTrue(decision.reduce_lr)
        self.assertFalse(decision.stop)
        self.assertEqual(decision.lr_drops, 1)
        controller.update(0.5)
        decision = controller.update(0.5)
        self.assertTrue(decision.stop)
        self.assertEqual(decision.reason, "verify_patience_exhausted")

    def test_target_metric_stops_immediately(self) -> None:
        controller = VerifyController(
            mode="max",
            patience=3,
            min_delta=0.0,
            max_lr_drops=2,
            target_value=0.9,
        )
        decision = controller.update(0.95)
        self.assertTrue(decision.stop)
        self.assertEqual(decision.reason, "target_metric_reached")

    def test_min_mode(self) -> None:
        controller = VerifyController(
            mode="min",
            patience=1,
            min_delta=0.0,
            max_lr_drops=1,
        )
        self.assertTrue(controller.update(0.5).improved)
        decision = controller.update(0.5)
        self.assertTrue(decision.reduce_lr)
        self.assertEqual(decision.best_score, 0.5)


class SplitSamplesTest(unittest.TestCase):
    def test_split_is_disjoint_and_non_empty(self) -> None:
        train, holdout = split_samples(
            list(range(20)),
            holdout_ratio=0.2,
            seed=1,
            max_holdout=10,
        )
        self.assertEqual(len(holdout), 4)
        self.assertEqual(len(train), 16)
        self.assertTrue(set(train).isdisjoint(set(holdout)))


if __name__ == "__main__":
    unittest.main()
