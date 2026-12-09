"""
Regression: NDCG scores must reach disk without relying on process shutdown.

OSB/thespian run the search clients in multiprocessing children. Those children
end through os._exit(), which skips atexit handlers, so an accumulator that only
flushes at exit loses everything. Build #296 (500k) ended with no part files and
no ndcg-summary.json for exactly this reason.

Usage:
    python3 parquet/test_relevance_durability.py
"""

import json
import multiprocessing
import os
import shutil
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import relevance  # noqa: E402


def _child_scores_then_exit(summary_path, scores):
    """Same shutdown path as an OSB worker: scores added, then a plain process exit."""
    acc = relevance.RelevanceAccumulator(summary_path, {"search_mode": "vector", "judged_queries": 3})
    for query_id, score in scores:
        acc.add(query_id, score)
    # no flush(), no close(): the process just ends


class TestRelevanceDurability(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.summary = os.path.join(self.tmp, "ndcg-summary.json")

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def _run_children(self, method, jobs):
        ctx = multiprocessing.get_context(method)
        procs = [ctx.Process(target=_child_scores_then_exit, args=(self.summary, scores)) for scores in jobs]
        for p in procs:
            p.start()
        for p in procs:
            p.join()
            self.assertEqual(p.exitcode, 0)

    def test_scores_survive_child_process_exit(self):
        for method in ("fork", "spawn"):
            with self.subTest(start_method=method):
                shutil.rmtree(self.tmp)
                os.makedirs(self.tmp)
                self._run_children(method, [[("q1", 1.0), ("q2", 0.5)]])
                summary = relevance.merge_parts(self.summary)
                self.assertEqual(summary.get("queries_scored"), 2)
                self.assertAlmostEqual(summary["ndcg@10_mean"], 0.75)
                self.assertTrue(os.path.exists(self.summary))

    def test_clients_in_separate_processes_are_merged(self):
        self._run_children("fork", [[("q1", 1.0)], [("q2", 0.0)], [("q3", 0.5)]])
        summary = relevance.merge_parts(self.summary)
        self.assertEqual(summary["queries_scored"], 3)
        self.assertAlmostEqual(summary["ndcg@10_mean"], 0.5)

    def test_repeated_queries_count_once_across_processes(self):
        # A time-period run cycles the query set, and clients overlap on queries.
        self._run_children("fork", [[("q1", 1.0), ("q1", 0.0)], [("q1", 0.5), ("q2", 1.0)]])
        summary = relevance.merge_parts(self.summary)
        self.assertEqual(summary["queries_scored"], 2)
        # q1 averages over its three observations, q2 has one
        self.assertAlmostEqual(summary["per_query_ndcg@10"]["q1"], 0.5)
        self.assertAlmostEqual(summary["per_query_ndcg@10"]["q2"], 1.0)

    def test_judged_query_count_is_recorded(self):
        self._run_children("fork", [[("q1", 1.0)]])
        summary = relevance.merge_parts(self.summary)
        self.assertEqual(summary["judged_queries"], 3)

    def test_nothing_to_merge_returns_empty_and_writes_no_file(self):
        self.assertEqual(relevance.merge_parts(self.summary), {})
        self.assertFalse(os.path.exists(self.summary))

    def test_truncated_final_line_is_ignored(self):
        # A kill mid-write can leave a partial last line; earlier scores must still count.
        self._run_children("fork", [[("q1", 1.0), ("q2", 0.5)]])
        part = [n for n in os.listdir(self.tmp) if n.startswith("ndcg-summary.p")][0]
        with open(os.path.join(self.tmp, part), "a") as f:
            f.write('{"query_id": "q3", "ndc')
        summary = relevance.merge_parts(self.summary)
        self.assertEqual(summary["queries_scored"], 2)


if __name__ == "__main__":
    unittest.main()
