"""NDCG gain: exponential (the default) vs linear (trec_eval / published BEIR).

Usage:
    python3 parquet/test_ndcg_gain.py
"""

import math
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import relevance as rel  # noqa: E402

QRELS = {"a": 2, "b": 1, "c": 0, "d": -1}


class TestNdcgGain(unittest.TestCase):
    def test_default_is_exponential_and_unchanged(self):
        # a grade-1 doc at rank 2 with ideal [a(2), b(1)]
        got = rel.ndcg_at_k(["x", "b"], QRELS)
        self.assertAlmostEqual(got, (1 / math.log2(3)) / (3 / 1 + 1 / math.log2(3)))
        self.assertEqual(got, rel.ndcg_at_k(["x", "b"], QRELS, 10, "exponential"))

    def test_linear_gain_matches_the_trec_eval_formula(self):
        got = rel.ndcg_at_k(["x", "b"], QRELS, 10, "linear")
        self.assertAlmostEqual(got, (1 / math.log2(3)) / (2 / 1 + 1 / math.log2(3)))

    def test_the_two_agree_on_binary_judgments(self):
        binary = {"a": 1, "b": 1, "c": 0}
        for ranked in (["a", "b"], ["x", "a"], ["c", "b", "a"], []):
            self.assertAlmostEqual(rel.ndcg_at_k(ranked, binary, 10, "linear"),
                                   rel.ndcg_at_k(ranked, binary, 10, "exponential"))

    def test_the_two_differ_on_graded_judgments(self):
        self.assertNotAlmostEqual(rel.ndcg_at_k(["b", "a"], QRELS, 10, "linear"),
                                  rel.ndcg_at_k(["b", "a"], QRELS, 10, "exponential"))

    def test_zero_and_negative_grades_add_no_gain_and_leave_the_ideal(self):
        for gain in ("linear", "exponential"):
            self.assertAlmostEqual(rel.ndcg_at_k(["a", "b"], QRELS, 10, gain), 1.0)
            self.assertEqual(rel.ndcg_at_k(["c", "d"], QRELS, 10, gain), 0.0)
            self.assertEqual(rel.ndcg_at_k(["c", "a"], QRELS, 10, gain), rel.ndcg_at_k(["zzz", "a"], QRELS, 10, gain))

    def test_unknown_gain_is_rejected(self):
        with self.assertRaises(ValueError):
            rel.ndcg_at_k(["a"], QRELS, 10, "quadratic")


if __name__ == "__main__":
    unittest.main()
