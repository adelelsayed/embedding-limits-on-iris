"""Weighted RRF: does telling the fusion which arm to trust fix the dilution?

Plain RRF gives both arms equal credit. When one arm is at 0.16 and the other
at 0.99 that is actively harmful: the weak arm's top-ranked noise earns the
same 1/(C+1) as the strong arm's correct hit. This sweeps the weight ratio.
"""
from __future__ import annotations
import json, os, re, time
import iris

EXPORT_T = os.environ.get("LIMIT_EXPORT_T", "/opt/limit/export_t")
EXPORT_V = os.environ.get("LIMIT_EXPORT_V", "/opt/limit/export")
VTBL = os.environ.get("LIMIT_VTBL", "LIMITX.Doc_exact_384")
TTBL = os.environ.get("LIMIT_TTBL", "LIMITX.DocText")
DIMS = int(os.environ.get("LIMIT_DIMS", "384"))
QTSV = os.environ.get("LIMIT_QTSV", "queries_real384_n46_k2_d384.tsv")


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

qvec = {}
with open(f"{EXPORT_V}/{QTSV}", encoding="utf-8") as f:
    for line in f:
        qid, _g, vec = line.rstrip("\n").split("\t", 2)
        qvec[int(qid)] = vec

ENT = re.compile(r"\s*who likes\s+(.*?)\s*\?*\s*$", re.I)


def entity(t):
    m = ENT.match(t)
    return (m.group(1) if m else t).replace("'", "''")


# precompute both ranked lists once per query, then fuse offline
print(f"vector table {VTBL} ({DIMS} dims) | text table {TTBL}")
print("precomputing both arms for 1,000 queries ...")
t0 = time.time()
V, F = {}, {}
for i, q in enumerate(queries):
    V[i] = [r[0] for r in rows(
        f"SELECT TOP 46 DocId FROM {VTBL} "
        f"ORDER BY VECTOR_COSINE(Embedding, TO_VECTOR(?, DOUBLE, {DIMS})) DESC",
        qvec[i])]
    term = entity(q["text"])
    F[i] = [r[0] for r in rows(
        f"SELECT TOP 46 DocId, {TTBL}_bodyftRank(%ID,'{term}') AS r "
        f"FROM {TTBL} WHERE %ID %FIND search_index(bodyft,'{term}') "
        f"ORDER BY r DESC")]
print(f"done in {time.time()-t0:.1f}s\n")


def fuse(i, wv, wf, C=60):
    sc = {}
    for pos, d in enumerate(V[i], 1):
        sc[d] = sc.get(d, 0.0) + wv / (C + pos)
    for pos, d in enumerate(F[i], 1):
        sc[d] = sc.get(d, 0.0) + wf / (C + pos)
    return [d for d, _ in sorted(sc.items(), key=lambda kv: -kv[1])]


KS = (2, 5, 10)


def ev(fn):
    hits = {k: 0 for k in KS}
    total = 0
    for i, q in enumerate(queries):
        g = gold.get(q["_id"], set())
        if not g:
            continue
        rk = fn(i)
        for k in KS:
            hits[k] += len(set(rk[:k]) & g)
        total += len(g)
    return {k: hits[k] / total for k in KS}


print(f"{'fusion':<34}" + "".join(f"{'r@'+str(k):>9}" for k in KS))
print("-" * (34 + 9 * len(KS)))
base_v = ev(lambda i: V[i])
base_f = ev(lambda i: F[i])
print(f"{'vector only':<34}" + "".join(f"{base_v[k]:>9.4f}" for k in KS))
print(f"{'iFind only':<34}" + "".join(f"{base_f[k]:>9.4f}" for k in KS))
print()
for wf in (1, 2, 3, 5, 10, 50):
    r = ev(lambda i, w=wf: fuse(i, 1.0, float(w)))
    delta = r[2] - base_f[2]
    print(f"{'weighted RRF  vector:iFind = 1:' + str(wf):<34}"
          + "".join(f"{r[k]:>9.4f}" for k in KS)
          + f"   vs iFind {delta:+.4f}")

print()
# cascade: iFind decides, vector only breaks ties among iFind's matches
def cascade(i):
    f = F[i]
    if len(f) >= 2:
        return f
    order = {d: p for p, d in enumerate(V[i])}
    rest = sorted((d for d in V[i] if d not in set(f)), key=lambda d: order[d])
    return list(f) + rest

r = ev(cascade)
print(f"{'cascade: iFind first, vector fills':<34}"
      + "".join(f"{r[k]:>9.4f}" for k in KS)
      + f"   vs iFind {r[2]-base_f[2]:+.4f}")

# how often does iFind return too few candidates?
thin = sum(1 for i in range(len(queries)) if len(F[i]) < 2)
empty = sum(1 for i in range(len(queries)) if len(F[i]) == 0)
print(f"\niFind returned <2 candidates on {thin}/1000 queries "
      f"({empty} returned none)")
