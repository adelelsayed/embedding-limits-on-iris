"""Measure recall three ways and attribute any loss.

    numpy exact   ground truth. The vectors solve the task by construction.
    IRIS exact    VECTOR_COSINE with no index. Tests IRIS's arithmetic.
    IRIS HNSW     same query with the HNSW index. Tests IRIS's approximation.

How to read the output
----------------------
    numpy == IRIS exact == 1.0     IRIS is faithful. The limitation is purely a
                                   property of embeddings, and IRIS neither
                                   causes nor worsens it.
    IRIS exact < numpy             IRIS itself loses representable information:
                                   a precision, VECTOR-type or planner problem.
                                   This would be an IRIS defect.
    IRIS HNSW < IRIS exact         The approximate index pays a penalty on top
                                   of the theoretical limit. The paper has NO
                                   bound for this case (its stated limitation
                                   #2), so this number is the novel one.

Usage:
    python 04_evaluate.py --artifact ../data/vectors/free_n46_k2_d768.npz --arm exact
    python 04_evaluate.py --artifact ../data/vectors/free_n46_k2_d768.npz --arm ann
    python 04_evaluate.py --artifact ... --arm both --k 2,10,20
"""
from __future__ import annotations

import argparse
import sys
import time
import uuid
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from irisdb import SCHEMA, connect, server_version, table_name, vector_literal  # noqa: E402


def numpy_recall(U, V, combos, k):
    S = U @ V.T
    topk = np.argpartition(-S, kth=min(k, S.shape[1] - 1), axis=1)[:, :k]
    hits = total = 0
    for i, gold in enumerate(combos):
        hits += len(set(topk[i].tolist()) & set(gold.tolist()))
        total += len(gold)
    return hits / total


def iris_recall(conn, tbl, U, combos, dims, k, limit_queries=None):
    cur = conn.cursor()
    sql = (f"SELECT TOP {k} DocId FROM {tbl} "
           f"ORDER BY VECTOR_COSINE(Embedding, TO_VECTOR(?, DOUBLE, {dims})) DESC")
    n = len(combos) if limit_queries is None else min(limit_queries, len(combos))
    hits = total = 0
    t0 = time.time()
    for i in range(n):
        cur.execute(sql, [vector_literal(U[i])])
        got = {r[0] for r in cur.fetchall()}
        gold = set(combos[i].tolist())
        hits += len(got & gold)
        total += len(gold)
    return hits / total, (time.time() - t0) * 1000.0, n


def record(conn, run_id, arm, dims, n_docs, k, recall, nq, ms, note):
    cur = conn.cursor()
    cur.execute(
        f"INSERT INTO {SCHEMA}.Result "
        "(RunId, Arm, ModelName, Dims, CorpusSize, K, RecallAtK, QueryCount, ElapsedMs, Note) "
        "VALUES (?,?,?,?,?,?,?,?,?,?)",
        [run_id, arm, "free-embedding", dims, n_docs, k, recall, nq, ms, note])
    conn.commit()


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact", required=True)
    ap.add_argument("--arm", choices=["exact", "ann", "both"], default="both")
    ap.add_argument("--k", default="2", help="comma-separated k values")
    ap.add_argument("--limit-queries", type=int, default=None,
                    help="evaluate only the first N queries (smoke test)")
    a = ap.parse_args()

    z = np.load(a.artifact)
    U, V, combos, dims = z["U"], z["V"], z["combos"], int(z["dims"])
    n_docs, base_k = int(z["n_docs"]), int(z["k"])
    ks = [int(x) for x in a.k.split(",")]
    run_id = uuid.uuid4().hex[:12]

    conn = connect()
    print("IRIS:", server_version(conn))
    print(f"artifact: {Path(a.artifact).name}  n={n_docs} d={dims} k={base_k} "
          f"queries={len(combos):,}")
    print(f"run id: {run_id}\n")

    arms = ["exact", "ann"] if a.arm == "both" else [a.arm]
    print(f"{'k':>4} {'numpy exact':>12} {'IRIS exact':>12} {'IRIS HNSW':>12} "
          f"{'ANN penalty':>12} {'ms/query':>9}")
    for k in ks:
        np_r = numpy_recall(U, V, combos, k)
        res = {}
        for arm in arms:
            tbl = table_name(arm, dims)
            try:
                r, ms, nq = iris_recall(conn, tbl, U, combos, dims, k, a.limit_queries)
            except Exception as e:
                print(f"  {arm}: {type(e).__name__}: {e}")
                print(f"  (is {tbl} loaded? run 03_load_iris.py --arm {arm})")
                res[arm] = (None, None, 0)
                continue
            res[arm] = (r, ms, nq)
            record(conn, run_id, arm, dims, n_docs, k, r, nq, ms,
                   f"numpy={np_r:.6f}")
        ex = res.get("exact", (None, None, 0))
        an = res.get("ann", (None, None, 0))
        pen = (an[0] - ex[0]) if (an[0] is not None and ex[0] is not None) else None
        per = None
        for cand in (ex, an):
            if cand[1] and cand[2]:
                per = cand[1] / cand[2]
                break
        print(f"{k:>4} {np_r:>12.4f} "
              f"{'-' if ex[0] is None else f'{ex[0]:>12.4f}'} "
              f"{'-' if an[0] is None else f'{an[0]:>12.4f}'} "
              f"{'-' if pen is None else f'{pen:>+12.4f}'} "
              f"{'-' if per is None else f'{per:>9.2f}'}")

    print("\nVerdict guide:")
    print("  IRIS exact == numpy        -> IRIS is faithful; the limit is the")
    print("                                embedding's, not the database's.")
    print("  IRIS exact <  numpy        -> IRIS loses representable information.")
    print("  IRIS HNSW  <  IRIS exact   -> approximation penalty, unbounded by")
    print("                                the paper. This is the new result.")
    print(f"\nStored in {SCHEMA}.Result under RunId {run_id}.")
    conn.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
