"""
Tests for BEIR-style datasets (e.g. CohereLabs/beir-embed-english-v3, subset "nq").

BEIR differs from MS MARCO v2.1 in two ways the workload must handle:
  * corpus files sit two folders deep ("nq/corpus/0000.parquet"), and
  * relevance judgments are a separate file with one row per judgment
    (query_id, corpus_id, score) instead of a qrels column on the queries.

Usage:
    python3 parquet/test_beir_layout.py
"""

import os
import shutil
import sys
import tempfile
import unittest

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import workload as wl  # noqa: E402

DIM = 8


def _write_queries(tmpdir, ids=("q1", "q2", "q3")):
    rng = np.random.default_rng(3)
    table = pa.table({
        "_id": list(ids),
        "text": [f"question {i}" for i in ids],
        "emb": pa.array([v.tolist() for v in rng.standard_normal((len(ids), DIM)).astype(np.float32)],
                        type=pa.list_(pa.float32())),
    })
    path = os.path.join(tmpdir, "queries.parquet")
    pq.write_table(table, path)
    return path


def _write_qrels(tmpdir, rows):
    table = pa.table({
        "query_id": [r[0] for r in rows],
        "corpus_id": [r[1] for r in rows],
        "score": pa.array([r[2] for r in rows], type=pa.int64()),
    })
    path = os.path.join(tmpdir, "qrels.parquet")
    pq.write_table(table, path)
    return path


class TestHubFilename(unittest.TestCase):
    def test_nested_corpus_path_keeps_the_subset_folder(self):
        got = wl.hub_filename("datasets/CohereLabs/beir-embed-english-v3/nq/corpus/0000.parquet",
                              "CohereLabs/beir-embed-english-v3")
        self.assertEqual(got, "nq/corpus/0000.parquet")

    def test_one_folder_deep_layouts_are_unchanged(self):
        self.assertEqual(
            wl.hub_filename("datasets/KShivendu/dbpedia-entities-openai-1M/data/train-00000.parquet",
                            "KShivendu/dbpedia-entities-openai-1M"),
            "data/train-00000.parquet")
        self.assertEqual(
            wl.hub_filename("datasets/CohereLabs/msmarco-v2.1-embed-english-v3/passages_parquet/p_00.parquet",
                            "CohereLabs/msmarco-v2.1-embed-english-v3"),
            "passages_parquet/p_00.parquet")

    def test_falls_back_to_the_last_two_parts_without_a_repo_id(self):
        self.assertEqual(wl.hub_filename("datasets/a/b/c/d.parquet", None), "c/d.parquet")

    def test_falls_back_when_the_path_is_not_under_the_repo(self):
        self.assertEqual(wl.hub_filename("datasets/x/y/z/w.parquet", "other/repo"), "z/w.parquet")

    def test_repo_without_an_owner_segment_still_resolves(self):
        # the old part-counting version returned "w.parquet" here
        self.assertEqual(wl.hub_filename("datasets/fake_repo/data/w.parquet", "fake_repo"), "data/w.parquet")


class TestSeparateQrels(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def test_qrels_file_attaches_judgments_to_queries(self):
        q = _write_queries(self.tmp)
        r = _write_qrels(self.tmp, [("q1", "doc5", 1), ("q1", "doc9", 1), ("q3", "doc2", 1)])
        queries = wl.load_real_queries(q, "emb", limit=10, qrels_path=r)
        by_id = {x["query_id"]: x for x in queries}
        self.assertEqual(by_id["q1"]["qrels"], {"doc5": 1, "doc9": 1})
        self.assertEqual(by_id["q3"]["qrels"], {"doc2": 1})
        self.assertNotIn("qrels", by_id["q2"])

    def test_judged_queries_come_first_so_a_cap_keeps_them(self):
        q = _write_queries(self.tmp, ids=("a", "b", "c", "d"))
        r = _write_qrels(self.tmp, [("d", "doc1", 1), ("c", "doc2", 1)])
        queries = wl.load_real_queries(q, "emb", limit=2, qrels_path=r)
        self.assertEqual({x["query_id"] for x in queries}, {"c", "d"})

    def test_graded_scores_are_kept(self):
        q = _write_queries(self.tmp)
        r = _write_qrels(self.tmp, [("q1", "doc5", 2), ("q1", "doc6", 0)])
        queries = wl.load_real_queries(q, "emb", limit=10, qrels_path=r)
        self.assertEqual({x["query_id"]: x for x in queries}["q1"]["qrels"], {"doc5": 2, "doc6": 0})

    def test_without_a_qrels_file_the_old_column_behaviour_is_unchanged(self):
        q = _write_queries(self.tmp)
        queries = wl.load_real_queries(q, "emb", limit=10)
        self.assertTrue(all("qrels" not in x for x in queries))

    def test_query_ids_are_matched_as_strings(self):
        q = _write_queries(self.tmp, ids=("1", "2"))
        r = _write_qrels(self.tmp, [("2", "doc7", 1)])
        queries = wl.load_real_queries(q, "emb", limit=10, qrels_path=r)
        self.assertEqual({x["query_id"]: x for x in queries}["2"]["qrels"], {"doc7": 1})


if __name__ == "__main__":
    unittest.main()
