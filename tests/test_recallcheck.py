import json
import os
import subprocess
import sys

import pytest

from recallcheck.bm25 import BM25, tokenize
from recallcheck.cli import evaluate, load_jsonl
from recallcheck.metrics import recall_at_k, reciprocal_rank

ROOT = os.path.dirname(os.path.dirname(__file__))
CORPUS = load_jsonl(os.path.join(ROOT, "data/corpus.jsonl"))
QUERIES = load_jsonl(os.path.join(ROOT, "data/queries.jsonl"))


def test_tokenize_drops_stopwords_and_stems():
    assert tokenize("The invoices are reconciled") == ["invoices", "reconciled"]
    assert tokenize("invoices reconciled", stem=True) == ["invoic", "reconcil"]


def test_bm25_ranks_matching_doc_first():
    idx = BM25({"a": "cats purr softly", "b": "dogs bark loudly"})
    assert idx.search("purr")[0][0] == "a"


def test_bm25_no_overlap_returns_nothing():
    assert BM25({"a": "cats purr"}).search("quantum") == []


def test_bm25_rare_term_beats_common_term():
    idx = BM25({"a": "fox fox fox", "b": "fox zebra", "c": "fox"})
    assert idx.search("zebra fox")[0][0] == "b"


def test_recall_and_rr():
    assert recall_at_k(["a", "b", "c"], {"b", "z"}, 2) == 0.5
    assert recall_at_k(["a"], {"b"}, 3) == 0.0
    assert reciprocal_rank(["a", "b"], {"b"}) == 0.5
    assert reciprocal_rank(["a"], {"x"}) == 0.0


def test_recall_rejects_empty_gold():
    with pytest.raises(ValueError):
        recall_at_k(["a"], set(), 1)


def test_unknown_gold_id_is_an_error():
    with pytest.raises(ValueError):
        evaluate(CORPUS, [{"id": "x", "query": "q", "gold": ["nope"]}])


def test_perfect_retriever_scores_one():
    corpus = [{"id": "a", "text": "alpha beta"}, {"id": "b", "text": "gamma delta"}]
    qs = [{"id": "1", "query": "alpha", "gold": ["a"]}, {"id": "2", "query": "delta", "gold": ["b"]}]
    r = evaluate(corpus, qs, k=1)
    assert r["recall"] == 1.0 and r["mrr"] == 1.0 and r["misses"] == []


def test_sample_data_is_consistent():
    ids = {d["id"] for d in CORPUS}
    assert len(ids) == len(CORPUS)
    assert all(g in ids for q in QUERIES for g in q["gold"])


def test_sample_keyword_queries_are_found():
    r = evaluate(CORPUS, QUERIES, k=3)
    assert r["by_kind"]["keyword"] == 1.0


def test_sample_paraphrase_gap_and_stemmer_effect():
    plain = evaluate(CORPUS, QUERIES, k=3)
    stem = evaluate(CORPUS, QUERIES, k=3, stem=True)
    assert plain["by_kind"]["paraphrase"] < 0.25
    assert stem["by_kind"]["paraphrase"] > plain["by_kind"]["paraphrase"]


def test_cli_json_runs():
    out = subprocess.run([sys.executable, "-m", "recallcheck", "--json"], cwd=ROOT,
                         capture_output=True, text=True, check=True).stdout
    assert json.loads(out)["n"] == len(QUERIES)
