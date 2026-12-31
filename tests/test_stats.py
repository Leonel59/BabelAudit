"""Offline unit tests for pipeline.stats verified against exact textbook values."""

from __future__ import annotations

import math
import unittest

from pipeline.stats import (
    binary_validation_metrics,
    holm_bonferroni,
    mcnemar_exact,
    mcnemar_from_pairs,
    wilcoxon_signed_rank,
)


class TestStats(unittest.TestCase):
    def test_mcnemar_exact_textbook_values(self) -> None:
        # b=1, c=9 -> n=10, tail = (1 + 10) / 1024 = 11/1024, two-sided = 22/1024
        res = mcnemar_exact(1, 9)
        self.assertEqual(res.n_discordant, 10)
        self.assertAlmostEqual(res.exact_p_value, 22 / 1024, places=10)
        self.assertAlmostEqual(res.chi2_cc, ((8 - 1) ** 2) / 10, places=10)

        # Balanced discordant counts -> p = 1.0
        res_eq = mcnemar_exact(5, 5)
        self.assertAlmostEqual(res_eq.exact_p_value, 1.0, places=10)

        # Zero discordant pairs -> p = 1.0
        res_zero = mcnemar_exact(0, 0)
        self.assertEqual(res_zero.exact_p_value, 1.0)
        self.assertEqual(res_zero.chi2_cc, 0.0)

    def test_mcnemar_from_pairs_and_validation(self) -> None:
        pairs = [(1, 0), (1, 0), (0, 1), (1, 1), (0, 0)]
        res = mcnemar_from_pairs(pairs)
        self.assertEqual((res.b, res.c), (2, 1))
        self.assertAlmostEqual(res.exact_p_value, 1.0, places=10)

        with self.assertRaises(ValueError):
            mcnemar_exact(-1, 3)

    def test_wilcoxon_exact_no_ties(self) -> None:
        # 6 strictly positive differences -> W- = 0, W+ = 21, p = 2 / 2^6 = 0.03125
        x = [10, 12, 15, 20, 25, 30]
        y = [9, 10, 12, 16, 20, 24]
        res = wilcoxon_signed_rank(x, y)
        self.assertEqual(res.method, "exact")
        self.assertEqual(res.n_nonzero, 6)
        self.assertEqual(res.statistic, 0.0)
        self.assertAlmostEqual(res.p_value, 2 / 64, places=10)

    def test_wilcoxon_exact_with_ties_and_zeros(self) -> None:
        # Zero diff dropped; remaining diffs: [1, -1, 2, 2] -> ranks [1.5, 1.5, 3.5, 3.5]
        x = [5, 2, 1, 4, 4]
        y = [5, 1, 2, 2, 2]
        res = wilcoxon_signed_rank(x, y)
        self.assertEqual(res.method, "exact")
        self.assertEqual(res.n_nonzero, 4)
        self.assertAlmostEqual(res.w_plus, 8.5, places=10)
        self.assertAlmostEqual(res.w_minus, 1.5, places=10)
        self.assertAlmostEqual(res.statistic, 1.5, places=10)
        self.assertTrue(0.0 < res.p_value <= 1.0)

    def test_wilcoxon_normal_approx_large_n(self) -> None:
        x = [i + 2 for i in range(30)]
        y = [i for i in range(30)]
        res = wilcoxon_signed_rank(x, y)
        self.assertEqual(res.method, "normal_approx")
        self.assertEqual(res.n_nonzero, 30)
        self.assertLess(res.p_value, 1e-5)

    def test_wilcoxon_degenerate_all_equal(self) -> None:
        res = wilcoxon_signed_rank([1, 2, 3], [1, 2, 3])
        self.assertEqual(res.method, "degenerate")
        self.assertEqual(res.p_value, 1.0)

    def test_holm_bonferroni_step_down_and_monotonicity(self) -> None:
        # Classic example: [0.01, 0.04, 0.03] -> sorted p: 0.01*3=0.03, 0.03*2=0.06, 0.04*1=0.04 -> monotonic 0.06
        adj = holm_bonferroni([0.01, 0.04, 0.03])
        self.assertAlmostEqual(adj[0], 0.03, places=10)
        self.assertAlmostEqual(adj[2], 0.06, places=10)
        self.assertAlmostEqual(adj[1], 0.06, places=10)

        with self.assertRaises(ValueError):
            holm_bonferroni([0.05, 1.2])
        with self.assertRaises(ValueError):
            holm_bonferroni([math.nan])

    def test_binary_validation_metrics_and_cohens_kappa(self) -> None:
        # Classic confusion matrix: TP=20, FP=5, FN=10, TN=15 (n=50)
        pred = [1] * 20 + [1] * 5 + [0] * 10 + [0] * 15
        act = [1] * 20 + [0] * 5 + [1] * 10 + [0] * 15
        m = binary_validation_metrics(pred, act)
        self.assertEqual((m.n, m.tp, m.fp, m.fn, m.tn), (50, 20, 5, 10, 15))
        self.assertAlmostEqual(m.observed_agreement, 0.70, places=10)
        # pe = (25/50)*(30/50) + (25/50)*(20/50) = 0.30 + 0.20 = 0.50 -> kappa = (0.70-0.50)/0.50 = 0.40
        self.assertAlmostEqual(m.expected_agreement, 0.50, places=10)
        self.assertAlmostEqual(m.cohens_kappa, 0.40, places=10)
        self.assertAlmostEqual(m.precision, 0.80, places=10)
        self.assertAlmostEqual(m.recall, 20 / 30, places=10)
        self.assertAlmostEqual(m.f1, 2 * 0.8 * (20 / 30) / (0.8 + 20 / 30), places=10)

    def test_binary_validation_perfect_agreement(self) -> None:
        m = binary_validation_metrics([1, 1, 0, 0], [1, 1, 0, 0])
        self.assertAlmostEqual(m.cohens_kappa, 1.0, places=10)
        self.assertAlmostEqual(m.precision, 1.0, places=10)
        self.assertAlmostEqual(m.recall, 1.0, places=10)


if __name__ == "__main__":
    unittest.main()
