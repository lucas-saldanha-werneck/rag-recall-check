import argparse
import json
import sys

from .bm25 import BM25
from .metrics import recall_at_k, reciprocal_rank


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def evaluate(corpus, queries, k=3, stem=False, stop=True):
    docs = {d["id"]: d["text"] for d in corpus}
    for q in queries:
        missing = set(q["gold"]) - set(docs)
        if missing:
            raise ValueError(f"query {q['id']} names unknown docs: {sorted(missing)}")
    idx = BM25(docs, stem=stem, stop=stop)
    rows = []
    for q in queries:
        ranked = [i for i, _ in idx.search(q["query"], k=len(docs))]
        rows.append({
            "id": q["id"], "kind": q.get("kind", "?"),
            "recall": recall_at_k(ranked, set(q["gold"]), k),
            "rr": reciprocal_rank(ranked, set(q["gold"])),
            "top": ranked[:k],
        })
    n = len(rows)
    by_kind = {}
    for r in rows:
        by_kind.setdefault(r["kind"], []).append(r["recall"])
    return {
        "k": k, "n": n,
        "recall": sum(r["recall"] for r in rows) / n,
        "mrr": sum(r["rr"] for r in rows) / n,
        "by_kind": {a: sum(v) / len(v) for a, v in by_kind.items()},
        "misses": [r["id"] for r in rows if r["recall"] == 0],
        "rows": rows,
    }


def main(argv=None):
    p = argparse.ArgumentParser(description="Recall@k and MRR for a BM25 retriever over a labelled set.")
    p.add_argument("--corpus", default="data/corpus.jsonl")
    p.add_argument("--queries", default="data/queries.jsonl")
    p.add_argument("-k", type=int, default=3)
    p.add_argument("--stem", action="store_true", help="use the crude suffix stemmer")
    p.add_argument("--json", action="store_true")
    a = p.parse_args(argv)
    res = evaluate(load_jsonl(a.corpus), load_jsonl(a.queries), a.k, a.stem)
    if a.json:
        print(json.dumps(res, indent=2))
        return 0
    print(f"queries={res['n']}  Recall@{a.k}={res['recall']:.2f}  MRR={res['mrr']:.2f}")
    for kind, v in sorted(res["by_kind"].items()):
        print(f"  {kind:<11} Recall@{a.k}={v:.2f}")
    print("zero-recall queries:", ", ".join(res["misses"]) or "none")
    return 0


if __name__ == "__main__":
    sys.exit(main())
