"""Load the solved vectors into IRIS and measure recall. Runs INSIDE the container.

Pure standard library plus the embedded `iris` module, which every IRIS image
ships. No numpy, no DB-API driver, no network. Invoke with the image's own
interpreter:

    docker exec iris-vector-limit irispython /opt/limit/run_limit.py --tag n46_k2_d768

Three arms, in one run so they are directly comparable:

    numpy exact  : carried in from the host in meta_*.tsv. Ground truth, = 1.0
                   by construction, verified before export.
    IRIS exact   : VECTOR_COSINE over a table with NO vector index.
    IRIS HNSW    : identical query over a table WITH AS HNSW(Distance='Cosine').

Any shortfall against ground truth is IRIS's, because the vectors provably
encode the answer under exact cosine.
"""
from __future__ import annotations

import os
import argparse
import sys
import time

EXPORT = os.environ.get("LIMIT_EXPORT", "/opt/limit/export")
SCHEMA = "LIMITX"


def sql(stmt, *params):
    """Execute through the embedded Python SQL interface."""
    import iris
    if params:
        return iris.sql.exec(stmt, *params)
    return iris.sql.exec(stmt)


def sql_rows(stmt, *params):
    rs = sql(stmt, *params)
    return [list(r) for r in rs]


def read_meta(tag):
    meta = {}
    with open(f"{EXPORT}/meta_{tag}.tsv", encoding="utf-8") as f:
        for line in f:
            k, v = line.rstrip("\n").split("\t", 1)
            meta[k] = v
    return meta


def read_docs(tag):
    out = []
    with open(f"{EXPORT}/docs_{tag}.tsv", encoding="utf-8") as f:
        for line in f:
            did, vec = line.rstrip("\n").split("\t", 1)
            out.append((int(did), vec))
    return out


def read_queries(tag):
    out = []
    with open(f"{EXPORT}/queries_{tag}.tsv", encoding="utf-8") as f:
        for line in f:
            qid, gold, vec = line.rstrip("\n").split("\t", 2)
            out.append((int(qid), [int(g) for g in gold.split(",")], vec))
    return out


def drop_if_exists(tbl):
    try:
        sql(f"DROP TABLE {tbl}")
        print(f"   dropped existing {tbl}")
    except Exception:
        pass


def build_arm(arm, dims, docs, rebuild):
    tbl = f"{SCHEMA}.Doc_{arm}_{dims}"
    if rebuild:
        drop_if_exists(tbl)
    try:
        sql(f"CREATE TABLE {tbl} (DocId INTEGER NOT NULL, "
            f"Embedding VECTOR(DOUBLE, {dims}), PRIMARY KEY (DocId))")
        print(f"   created {tbl}")
    except Exception as e:
        print(f"   CREATE TABLE {tbl}: {e}")
        existing = sql_rows(f"SELECT COUNT(*) FROM {tbl}")
        print(f"   table already present with {existing[0][0]} rows; reusing")
        return tbl

    t0 = time.time()
    ins = (f"INSERT INTO {tbl} (DocId, Embedding) "
           f"VALUES (?, TO_VECTOR(?, DOUBLE, {dims}))")
    for did, vec in docs:
        sql(ins, did, vec)
    print(f"   inserted {len(docs)} rows in {time.time()-t0:.1f}s")

    if arm == "ann":
        print(f"   creating HNSW index ...", end=" ")
        t0 = time.time()
        try:
            sql(f"CREATE INDEX DocVecIdx{dims} ON {tbl} (Embedding) "
                f"AS HNSW(Distance='Cosine')")
            print(f"built in {time.time()-t0:.1f}s")
        except Exception as e:
            print(f"\n   HNSW INDEX FAILED: {e}")
            print("   -> the ann arm is unavailable on this edition/version.")
            return None
    else:
        print("   no index: IRIS must brute-force this arm")
    return tbl


def fidelity_check(tbl, docs, dims):
    """Did IRIS store exactly what we sent?

    The obvious check - SELECT the vector back and compare - is impossible here:
    the embedded Python SQL interface refuses to marshal a VECTOR column out
    ("<OBJECT DISPATCH> ... Invalid argument type"). That is itself worth
    recording as an IRIS limitation.

    The check used instead is better anyway, because it stays inside IRIS's own
    arithmetic: the cosine of a stored vector against the very bytes we sent must
    be exactly 1.0. Any storage or precision loss shows up as a shortfall, and a
    shortfall here would masquerade as a retrieval failure later.
    """
    worst = -1.0          # not 0.0: perfect fidelity IS 0.0, and seeding at 0.0
    worst_id = None       # left worst_id None and reported success as "no rows"
    checked = 0
    for did, vec in docs:
        # DocId is inlined rather than bound: passing two parameters through
        # iris.sql.exec returned zero rows, so only the vector is bound.
        rows = sql_rows(
            f"SELECT VECTOR_COSINE(Embedding, TO_VECTOR(?, DOUBLE, {dims})) "
            f"FROM {tbl} WHERE DocId = {int(did)}", vec)
        if not rows:
            continue
        sim = float(rows[0][0])
        dev = abs(1.0 - sim)
        checked += 1
        if dev > worst:
            worst, worst_id = dev, did
    if not checked:
        print("   round-trip check: no rows returned")
        return None
    verdict = "exact" if worst == 0.0 else (
        "within float64 noise" if worst < 1e-12 else
        "LOSSY - factor this into the recall")
    print(f"   round-trip self-cosine over {checked} docs: worst |1-cos| = "
          f"{worst:.3e} (DocId {worst_id})  ({verdict})")
    return worst


def measure(tbl, dims, queries, k, limit=None):
    stmt = (f"SELECT TOP {k} DocId FROM {tbl} "
            f"ORDER BY VECTOR_COSINE(Embedding, TO_VECTOR(?, DOUBLE, {dims})) DESC")
    n = len(queries) if limit is None else min(limit, len(queries))
    hits = total = 0
    t0 = time.time()
    for qid, gold, vec in queries[:n]:
        got = {r[0] for r in sql_rows(stmt, vec)}
        hits += len(got & set(gold))
        total += len(gold)
    ms = (time.time() - t0) * 1000.0
    return hits / total, ms, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, help="e.g. n46_k2_d768")
    ap.add_argument("--k", default="2", help="comma-separated k values")
    ap.add_argument("--limit-queries", type=int, default=None)
    ap.add_argument("--rebuild", action="store_true")
    a = ap.parse_args()

    import iris
    print("IRIS:", sql_rows("SELECT $ZVERSION")[0][0])
    try:
        sql(f"CREATE TABLE {SCHEMA}.Result ("
            f"RunId VARCHAR(64), Arm VARCHAR(32), ModelName VARCHAR(128), "
            f"Dims INTEGER, CorpusSize INTEGER, K INTEGER, RecallAtK DOUBLE, "
            f"QueryCount INTEGER, ElapsedMs DOUBLE, Note VARCHAR(512))")
        print(f"created {SCHEMA}.Result")
    except Exception:
        pass

    meta = read_meta(a.tag)
    dims = int(meta["dims"])
    ground = float(meta["numpy_recall"])
    docs = read_docs(a.tag)
    queries = read_queries(a.tag)
    print(f"artifact {a.tag}: {len(docs)} docs x {dims} dims, "
          f"{len(queries)} queries, numpy recall {ground:.6f}\n")

    tables = {}
    for arm in ("exact", "ann"):
        print(f"[{arm}]")
        tbl = build_arm(arm, dims, docs, a.rebuild)
        if tbl:
            fidelity_check(tbl, docs, dims)
            tables[arm] = tbl
        print()

    ks = [int(x) for x in a.k.split(",")]
    print(f"{'k':>4} {'ground truth':>13} {'IRIS exact':>12} {'IRIS HNSW':>12} "
          f"{'ANN penalty':>12} {'ms/query':>9}")
    for k in ks:
        res = {}
        for arm, tbl in tables.items():
            try:
                res[arm] = measure(tbl, dims, queries, k, a.limit_queries)
            except Exception as e:
                print(f"  {arm} failed: {e}")
                res[arm] = (None, None, 0)
        ex = res.get("exact", (None, None, 0))
        an = res.get("ann", (None, None, 0))
        pen = (an[0] - ex[0]) if (an[0] is not None and ex[0] is not None) else None
        per = next((c[1] / c[2] for c in (ex, an) if c[1] and c[2]), None)

        def fmt(v, w=12, p=4):
            return "-".rjust(w) if v is None else f"{v:>{w}.{p}f}"

        print(f"{k:>4} {ground:>13.4f} {fmt(ex[0])} {fmt(an[0])} "
              f"{'-'.rjust(12) if pen is None else f'{pen:>+12.4f}'} "
              f"{'-'.rjust(9) if per is None else f'{per:>9.2f}'}")

        for arm, (r, ms, nq) in res.items():
            if r is None:
                continue
            try:
                sql(f"INSERT INTO {SCHEMA}.Result (RunId, Arm, ModelName, Dims, "
                    f"CorpusSize, K, RecallAtK, QueryCount, ElapsedMs, Note) "
                    f"VALUES (?,?,?,?,?,?,?,?,?,?)",
                    a.tag, arm, "free-embedding", dims, len(docs), k, r, nq, ms,
                    f"ground={ground:.6f}")
            except Exception as e:
                print(f"   (could not record {arm}: {e})")

    print("\nHow to read this:")
    print("  IRIS exact == ground truth -> IRIS is faithful; the limitation is")
    print("     the embedding's, not the database's.")
    print("  IRIS exact <  ground truth -> IRIS loses representable information.")
    print("  IRIS HNSW  <  IRIS exact   -> approximation penalty. The paper has")
    print("     no bound for this case, so this is the novel measurement.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
