"""At what TOP k do HNSW's missed gold docs reappear? Run D (50,046 docs)."""
from __future__ import annotations
import os, sys, time
sys.path.insert(0, "/opt/limit")
EXPORT = os.environ.get("LIMIT_EXPORT", "/opt/limit/export")
import iris

TAG, DIMS = "n50046_k2_d768", 768
TBL = "LIMITX.Doc_ann_768"

def rows(stmt, *p):
    return [list(r) for r in (iris.sql.exec(stmt, *p) if p else iris.sql.exec(stmt))]

queries = []
with open(f"{EXPORT}/queries_{TAG}.tsv", encoding="utf-8") as f:
    for line in f:
        qid, gold, vec = line.rstrip("\n").split("\t", 2)
        queries.append((int(qid), [int(g) for g in gold.split(",")], vec))

def topk(vec, k):
    return {r[0] for r in rows(
        f"SELECT TOP {k} DocId FROM {TBL} "
        f"ORDER BY VECTOR_COSINE(Embedding, TO_VECTOR(?, DOUBLE, {DIMS})) DESC", vec)}

# 1. find queries that lose a gold doc at k=2, across the WHOLE query set.
#    Sampling the first N oversamples doc-0 pairs: itertools.combinations
#    emits all 45 pairs containing doc 0 before any other pair.
N = len(queries)
failures = []
for qid, gold, vec in queries[:N]:
    got = topk(vec, 2)
    miss = set(gold) - got
    if miss:
        failures.append((qid, gold, vec, sorted(miss)))
print(f"queries probed         : {N}")
print(f"losing >=1 gold at k=2 : {len(failures)}  ({100.0*len(failures)/N:.1f}%)")

# 2. how far must we over-fetch before they recover?
LADDER = [2, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000]
import random
random.seed(0)
sample = random.sample(failures, min(10, len(failures)))
sample.sort(key=lambda x: x[0])
print(f"\nover-fetch ladder on {len(sample)} sampled failures "
      f"(gold found / {2}):")
hdr = "  qid  gold        " + "".join(f"{k:>7}" for k in LADDER)
print(hdr)
recovered_at = []
for qid, gold, vec, miss in sample:
    line = f"{qid:>5}  {str(gold):<11}"
    rec = None
    for k in LADDER:
        got = topk(vec, k)
        f_ = len(got & set(gold))
        line += f"{f_:>7}"
        if rec is None and f_ == len(gold):
            rec = k
    recovered_at.append(rec)
    print(line + f"   recovers@{rec}")

ok = [r for r in recovered_at if r]
if ok:
    print(f"\nrecovery k: min {min(ok)}  max {max(ok)}  "
          f"= {100.0*max(ok)/50046:.2f}% of corpus")
print(f"never recovered within {LADDER[-1]}: {recovered_at.count(None)}")

# which docs are involved in failures, to check for a doc-0 pathology
from collections import Counter
c = Counter()
for qid, gold, vec, miss in failures:
    for g in miss:
        c[g] += 1
print(f"\nmost-missed gold docs: {c.most_common(10)}")
print(f"distinct gold docs ever missed: {len(c)} of 46")
