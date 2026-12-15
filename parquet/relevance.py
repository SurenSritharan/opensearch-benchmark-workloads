"""Relevance (qrels) helpers for the parquet workload.

Recall@k measures agreement with exact kNN ground truth. NDCG@10 measures agreement
with human relevance judgments (qrels), which is the right quality metric once
BM25 or hybrid scoring can legitimately return different documents than kNN.

OSB only aggregates recall@k / recall@1 into its report, so NDCG is accumulated
here and written to a JSON summary next to the ground-truth file when the search
task finishes. One summary file per (index, search_mode).

Scores are appended to disk as they are produced, never held for a flush at exit.
OSB runs search clients in multiprocessing children, which end through os._exit()
and skip atexit handlers, so an exit-time flush silently loses every score.
"""

import json
import logging
import math
import os
import threading

logger = logging.getLogger(__name__)


def qrel_doc_id(passage_id: str, sep: str) -> str:
    """Map a hit's passage id to the id the qrels are keyed on.

    MS MARCO v2.1 qrels are document-level (``msmarco_v2.1_doc_01_1281570012``)
    while passages are segments (``msmarco_v2.1_doc_01_1281570012#3_...``).
    With ``sep="#"`` the segment suffix is dropped; with ``sep=""`` ids pass through.
    """
    if sep and sep in passage_id:
        return passage_id.split(sep, 1)[0]
    return passage_id


def dedupe_preserving_order(ids):
    seen = set()
    out = []
    for i in ids:
        if i not in seen:
            seen.add(i)
            out.append(i)
    return out


GAINS = {
    # 2^rel - 1: the common textbook form (and what this workload has always used).
    "exponential": lambda rel: 2 ** rel - 1,
    # rel: what trec_eval's ndcg_cut computes, and what BEIR reports through pytrec_eval.
    "linear": lambda rel: rel,
}


def ndcg_at_k(ranked_ids, qrels: dict, k: int = 10, gain: str = "exponential") -> float:
    """Graded NDCG@k.

    ``gain`` picks the gain for a judged grade. The two forms agree when judgments are
    binary (grade 1 gives 1 either way), and differ once grades exceed 1. Published BEIR
    numbers use trec_eval's linear gain, so pass ``gain="linear"`` to compare with them.
    Grades of 0 or below add no gain and are left out of the ideal ranking, as in trec_eval.

    ``ranked_ids`` must already be mapped to qrel ids and de-duplicated, so a
    document split into many passages is only credited once.
    """
    if gain not in GAINS:
        raise ValueError(f"unknown ndcg gain {gain!r}; use one of {sorted(GAINS)}")
    gain_of = GAINS[gain]
    dcg = 0.0
    for rank, doc_id in enumerate(ranked_ids[:k]):
        rel = qrels.get(doc_id, 0)
        if rel > 0:
            dcg += gain_of(rel) / math.log2(rank + 2)
    ideal = sorted((g for g in qrels.values() if g > 0), reverse=True)[:k]
    idcg = sum(gain_of(g) / math.log2(rank + 2) for rank, g in enumerate(ideal))
    return dcg / idcg if idcg > 0 else 0.0


class RelevanceAccumulator:
    """Appends each scored query to a per-process file as it happens.

    Each search client runs in its own process, so every process appends to its own
    file (``<summary>.p<pid>.jsonl``, one JSON object per line). ``merge_parts``
    combines the files into the summary. Nothing is held in memory for a later flush,
    so a killed or abruptly exiting process keeps everything it already scored.
    """

    def __init__(self, summary_path: str, meta: dict):
        self.summary_path = summary_path
        self.meta = meta
        self._lock = threading.Lock()
        self._part_path = None
        self._part_pid = None
        self._part_file = None

    def _open_part(self):
        # Reopen after a fork: the child must not write through its parent's handle.
        pid = os.getpid()
        if self._part_file is None or self._part_pid != pid:
            self._part_pid = pid
            self._part_path = f"{os.path.splitext(self.summary_path)[0]}.p{pid}.jsonl"
            os.makedirs(os.path.dirname(os.path.abspath(self._part_path)), exist_ok=True)
            self._part_file = open(self._part_path, "a", buffering=1)  # line buffered
            self._part_file.write(json.dumps({"meta": self.meta}) + "\n")
        return self._part_file

    def add(self, query_id: str, ndcg: float) -> None:
        line = json.dumps({"query_id": str(query_id), "ndcg": ndcg}) + "\n"
        with self._lock:
            self._open_part().write(line)

    def flush(self) -> None:
        """Write the summary from everything on disk. Safe to call repeatedly."""
        merge_parts(self.summary_path)


def _read_part(path: str):
    """Yield (meta, query_id, ndcg) records from one part file, skipping a torn last line."""
    with open(path) as f:
        for raw in f:
            try:
                record = json.loads(raw)
            except ValueError:
                continue  # a kill mid-write can leave a partial final line
            yield record


def merge_parts(summary_path: str) -> dict:
    """Merge every part file for ``summary_path`` into the summary and return it.

    Repeated observations of a query (time-period runs cycle the query set, and clients
    overlap) are averaged per query first, so every query carries equal weight.
    """
    base = os.path.splitext(summary_path)[0]
    directory = os.path.dirname(os.path.abspath(summary_path)) or "."
    totals, meta = {}, {}
    for name in sorted(os.listdir(directory)):
        path = os.path.join(directory, name)
        if not (path.startswith(base + ".p") and name.endswith(".jsonl")):
            continue
        for record in _read_part(path):
            if "meta" in record:
                meta = record["meta"]
            elif "query_id" in record and "ndcg" in record:
                total, n = totals.get(record["query_id"], (0.0, 0))
                totals[record["query_id"]] = (total + record["ndcg"], n + 1)
    if not totals:
        return {}
    per_query = {q: t / n for q, (t, n) in totals.items()}
    scores = sorted(per_query.values())
    summary = {
        **meta,
        "queries_scored": len(scores),
        "ndcg@10_mean": sum(scores) / len(scores),
        "ndcg@10_median": scores[len(scores) // 2],
        "per_query_ndcg@10": per_query,
    }
    tmp = f"{summary_path}.tmp"
    with open(tmp, "w") as f:
        json.dump(summary, f, indent=2)
    os.replace(tmp, summary_path)  # readers never see a half-written summary
    logger.info(
        "[relevance] %s: NDCG@10 mean=%.4f over %d queries -> %s",
        meta.get("search_mode"), summary["ndcg@10_mean"], len(scores), summary_path,
    )
    return summary
