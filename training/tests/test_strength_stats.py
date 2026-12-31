from __future__ import annotations

import math
import unittest

from training.a3_ai.strength_stats import (
    paired_bootstrap_ci,
    paired_rank_summary,
    sign_test,
)


def reference_sign_test(better: int, worse: int) -> float:
    """Two-sided exact sign test computed independently."""

    n = better + worse
    if n == 0:
        return 1.0
    k = min(better, worse)
    tail = sum(math.comb(n, index) for index in range(k + 1))
    return min(1.0, 2 * tail / (2 ** n))


def reference_paired_bootstrap_ci(
    model_ranks: list[int],
    baseline_ranks: list[int],
    iterations: int = 5000,
    seed: int = 12345,
    block: int = 2000,
) -> tuple[float, float]:
    """Scalar bootstrap over the same draws the vectorised version consumes.

    The index matrix is generated with the same generator and seed, so the two
    implementations must agree; only the accumulation order differs.
    """

    import numpy as np

    rng = np.random.default_rng(seed)
    n = len(model_ranks)
    model_wins = np.array(
        [1.0 if rank == 1 else 0.0 for rank in model_ranks], dtype=np.float64
    )
    baseline_wins = np.array(
        [1.0 if rank == 1 else 0.0 for rank in baseline_ranks], dtype=np.float64
    )
    diffs: list[float] = []
    for start in range(0, iterations, block):
        stop = min(start + block, iterations)
        indices = rng.integers(0, n, size=(stop - start, n))
        for row in indices:
            diffs.append(
                float(model_wins[row].sum()) / n
                - float(baseline_wins[row].sum()) / n
            )
    diffs.sort()
    return diffs[int(0.025 * iterations)], diffs[int(0.975 * iterations)]


class SignTestTest(unittest.TestCase):
    def test_matches_reference(self) -> None:
        for better, worse in [(0, 0), (5, 3), (216, 263), (42, 50), (1, 1)]:
            n, k, p_value = sign_test(better, worse)
            self.assertEqual(n, better + worse)
            self.assertEqual(k, min(better, worse))
            self.assertAlmostEqual(p_value, reference_sign_test(better, worse))

    def test_empty_is_one(self) -> None:
        self.assertEqual(sign_test(0, 0), (0, 0, 1.0))


class PairedRankSummaryTest(unittest.TestCase):
    def test_counts_outcomes(self) -> None:
        model = [1, 2, 3, 2, 1]
        baseline = [2, 2, 1, 3, 1]
        summary = paired_rank_summary(model, baseline)
        self.assertEqual(summary["better"], 2)
        self.assertEqual(summary["worse"], 1)
        self.assertEqual(summary["tie"], 2)

    def test_rejects_mismatched_lengths(self) -> None:
        with self.assertRaises(ValueError):
            paired_rank_summary([1, 2], [1])


class PairedBootstrapTest(unittest.TestCase):
    def test_matches_scalar_reference(self) -> None:
        model = [1, 2, 3, 2, 1, 4, 1, 2] * 10
        baseline = [2, 2, 1, 3, 1, 3, 2, 2] * 10
        low, high = paired_bootstrap_ci(model, baseline, iterations=5000)
        expected_low, expected_high = reference_paired_bootstrap_ci(model, baseline)
        self.assertAlmostEqual(low, expected_low, places=6)
        self.assertAlmostEqual(high, expected_high, places=6)

    def test_keeps_the_pairing(self) -> None:
        """Identical sides must give a zero-width interval."""

        ranks = [1, 2, 3, 4] * 20
        low, high = paired_bootstrap_ci(ranks, ranks)
        self.assertAlmostEqual(low, 0.0)
        self.assertAlmostEqual(high, 0.0)

    def test_rejects_empty_input(self) -> None:
        with self.assertRaises(ValueError):
            paired_bootstrap_ci([], [])


if __name__ == "__main__":
    unittest.main()
