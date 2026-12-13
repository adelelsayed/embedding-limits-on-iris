"""BM25 on LIMIT-small: the paper's sparse baseline, reproduced locally.

Weller et al. report BM25 at 97.8 recall@2 on LIMIT-small while every dense
single-vector model they test sits between 19 and 54. This script reproduces
that baseline on the real LIMIT-small text so the comparison against IRIS
vector search is apples-to-apples: same 46 docs, same 1,000 queries, same
qrels, same recall@k definition.
"""
from __future__ import annotations
import json, math, re, sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "limit_small"
TOKEN = re.compile(r"[a-z0-9]+")


def tok(s: str) -> list[str]:
    return TOKEN.findall(s.lower())


def main() -> int:
    corpus = json.loads((DATA / "corpus.json").read_text(encoding="utf-8"))
    queries = json.loads((DATA / "queries.json").read_text(encoding="utf-8"))
    qrels = json.loads((DATA / "qrels.json").read_text(encoding="utf-8"))

    doc_ids = [d["_id"] for d in corpus]
    idx = {did: i for i, did in enumerate(doc_ids)}
    docs = [tok((d.get("title", "") + " " + d["text"]).strip()) for d in corpus]

    gold: dict[str, set[str]] = {}
    for r in qrels:
        if int(r["score"]) > 0:
            gold.setdefault(r["query-id"], set()).add(r["corpus-id"])

    N = len(docs)
    avgdl = sum(len(d) for d in docs) / N
    tf = [Counter(d) for d in docs]
    df = Counter()
    for t in tf:
        df.update(t.keys())
    # Robertson/Sparck-Jones IDF with the +0.5 smoothing, as in Lucene/rank_bm25
    idf = {w: math.log(1.0 + (N - n + 0.5) / (n + 0.5)) for w, n in df.items()}

    k1, b = 1.2, 0.75

    def score(qtokens: list[str]) -> list[float]:
        s = [0.0] * N
        for w in qtokens:
            if w not in idf:
                continue
            iw = idf[w]
            for i in range(N):
                f = tf[i].get(w, 0)
                if not f:
                    continue
                dl = len(docs[i])
                s[i] += iw * (f * (k1 + 1)) / (f + k1 * (1 - b + b * dl / avgdl))
        return s

    print(f"corpus {N} docs | queries {len(queries)} | avg doc len {avgdl:.1f} tokens")
    print(f"BM25 k1={k1} b={b}\n")
    print(f"{'k':>4} {'recall@k':>10}")
    for k in (2, 5, 10, 20):
        hits = total = 0
        for q in queries:
            g = gold.get(q["_id"], set())
            if not g:
                continue
            s = score(tok(q["text"]))
            top = sorted(range(N), key=lambda i: -s[i])[:k]
            got = {doc_ids[i] for i in top}
            hits += len(got & g)
            total += len(g)
        print(f"{k:>4} {hits / total:>10.4f}")
    print("\nPaper's BM25 on LIMIT-small, recall@2: 0.978")
    return 0


if __name__ == "__main__":
    sys.exit(main())
