"""Ablation: vector-only vs iFind-only vs RRF hybrid, all inside IRIS.

Same 46 LIMIT-small docs, same 1,000 real queries, same qrels, same recall@k
definition throughout. The only thing that changes is how candidates are
retrieved and combined.

Fusion is Reciprocal Rank Fusion:  score(d) = sum_arms 1 / (C + rank_arm(d))
with ranks 1-based and C the usual 60. RRF needs no score calibration between
arms, which matters here because cosine similarity and iFind relevance are not
on a comparable scale.
"""
from __future__ import annotations
import json, os, re, sys, time
import iris

EXPORT_T = os.environ.get("LIMIT_EXPORT_T", "/opt/limit/export_t")
EXPORT_V = os.environ.get("LIMIT_EXPORT_V", "/opt/limit/export")
VTBL, TTBL, DIMS = "LIMITX.Doc_exact_384", "LIMITX.DocText", 384


def rows(stmt, *p):
    return [list(r) for r in (iris.sql.exec(stmt, *p) if p else iris.sql.exec(stmt))]


corpus = json.load(open(f"{EXPORT_T}/corpus.json", encoding="utf-8"))
queries = json.load(open(f"{EXPORT_T}/queries.json", encoding="utf-8"))
qrels = json.load(open(f"{EXPORT_T}/qrels.json", encoding="utf-8"))
idx = {d["_id"]: i for i, d in enumerate(corpus)}
gold = {}
for r in qrels:
    if int(r["score"]) > 0:
        gold.setdefault(r["query-id"], set()).add(idx[r["corpus-id"]])

# query vectors, keyed by position, from the Run B export
qvec = {}
with open(f"{EXPORT_V}/queries_real384_n46_k2_d384.tsv", encoding="utf-8") as f:
    for line in f:
        qid, _g, vec = line.rstrip("\n").split("\t", 2)
        qvec[int(qid)] = vec

ENT = re.compile(r"\s*who likes\s+(.*?)\s*\?*\s*$", re.I)


def entity(qtext: str) -> str:
    m = ENT.match(qtext)
    return (m.group(1) if m else qtext).replace("'", "''")


def vec_rank(qi: int, depth: int) -> list[int]:
    return [r[0] for r in rows(
        f"SELECT TOP {depth} DocId FROM {VTBL} "
        f"ORDER BY VECTOR_COSINE(Embedding, TO_VECTOR(?, DOUBLE, {DIMS})) DESC",
        qvec[qi])]


def ifind_rank(term: str, depth: int) -> list[int]:
    return [r[0] for r in rows(
        f"SELECT TOP {depth} DocId, {TTBL}_bodyftRank(%ID,'{term}') AS r "
        f"FROM {TTBL} WHERE %ID %FIND search_index(bodyft,'{term}') "
        f"ORDER BY r DESC")]


def rrf(lists: list[list[int]], C: int = 60) -> list[int]:
    sc: dict[int, float] = {}
    for lst in lists:
        for pos, d in enumerate(lst, start=1):
            sc[d] = sc.get(d, 0.0) + 1.0 / (C + pos)
    return [d for d, _ in sorted(sc.items(), key=lambda kv: -kv[1])]


def evaluate(fn, ks):
    hits = {k: 0 for k in ks}
    total = 0
    t0 = time.time()
    for i, q in enumerate(queries):
        g = gold.get(q["_id"], set())
        if not g:
            continue
        ranked = fn(i, q)
        for k in ks:
            hits[k] += len(set(ranked[:k]) & g)
        total += len(g)
    ms = (time.time() - t0) * 1000.0 / max(1, len(queries))
    return {k: hits[k] / total for k in ks}, ms


KS = (2, 5, 10)
print(f"corpus {len(corpus)} docs | queries {len(queries)} | k gold = 2\n")
print(f"{'arm':<34}{'depth':>6}" + "".join(f"{'r@'+str(k):>9}" for k in KS)
      + f"{'ms/q':>9}")
print("-" * (34 + 6 + 9 * len(KS) + 9))

res = {}
r, ms = evaluate(lambda i, q: vec_rank(i, 46), KS)
res["vector"] = r
print(f"{'vector only (MiniLM 384d, exact)':<34}{46:>6}"
      + "".join(f"{r[k]:>9.4f}" for k in KS) + f"{ms:>9.2f}")

r, ms = evaluate(lambda i, q: ifind_rank(entity(q["text"]), 46), KS)
res["ifind"] = r
print(f"{'iFind only (Analytic, ranked)':<34}{46:>6}"
      + "".join(f"{r[k]:>9.4f}" for k in KS) + f"{ms:>9.2f}")

print()
for depth in (5, 10, 20, 46):
    r, ms = evaluate(
        lambda i, q, d=depth: rrf([vec_rank(i, d), ifind_rank(entity(q["text"]), d)]),
        KS)
    res[f"rrf{depth}"] = r
    print(f"{'RRF hybrid (vector + iFind)':<34}{depth:>6}"
          + "".join(f"{r[k]:>9.4f}" for k in KS) + f"{ms:>9.2f}")

print()
for C in (10, 60, 200):
    r, ms = evaluate(
        lambda i, q, c=C: rrf([vec_rank(i, 46), ifind_rank(entity(q["text"]), 46)], C=c),
        KS)
    print(f"{'RRF hybrid, C=' + str(C):<34}{46:>6}"
          + "".join(f"{r[k]:>9.4f}" for k in KS) + f"{ms:>9.2f}")

v, f_, h = res["vector"][2], res["ifind"][2], res["rrf46"][2]
print(f"\nrecall@2: vector {v:.4f} | iFind {f_:.4f} | RRF hybrid {h:.4f}")
print(f"hybrid vs vector: {h - v:+.4f}   hybrid vs iFind: {h - f_:+.4f}")
