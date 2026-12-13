"""Load a solved vector artifact into IRIS, in one of two arms.

    --arm exact   table with NO vector index  -> IRIS must brute-force
    --arm ann     same rows plus AS HNSW(Distance='Cosine')

Two separate tables rather than one table with the index dropped and recreated,
because dropping an index does not reliably stop the optimiser from using a
cached plan, and because we want both arms queryable in the same session.

Notes learned the hard way on IRIS vector DDL:
  * CREATE INDEX ... AS HNSW needs the table to allow DDL. A table created by
    CREATE TABLE does, so this path is fine.
  * Distance='Cosine' is not expressible in a class definition, only in DDL, and
    a DDL-created vector index does not survive a class recompile. We never
    recompile here, so it holds.
  * The VECTOR column's dimension is fixed at DDL time, hence one table per
    dimension.

Usage:
    python 03_load_iris.py --artifact ../data/vectors/free_n46_k2_d768.npz --arm exact
    python 03_load_iris.py --artifact ../data/vectors/free_n46_k2_d768.npz --arm ann
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from irisdb import connect, server_version, table_name, vector_literal  # noqa: E402


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact", required=True)
    ap.add_argument("--arm", choices=["exact", "ann"], required=True)
    ap.add_argument("--batch", type=int, default=200)
    ap.add_argument("--drop", action="store_true", help="drop the table first")
    a = ap.parse_args()

    z = np.load(a.artifact)
    V, dims = z["V"], int(z["dims"])
    recall = float(z["recall"])
    if recall < 1.0 - 1e-12:
        print(f"REFUSING: this artifact only reaches recall {recall:.4f} in numpy.")
        print("The vectors cannot express the answer, so loading them measures the")
        print("optimiser, not IRIS. Produce a SOLVED artifact first.")
        return 1

    tbl = table_name(a.arm, dims)
    conn = connect()
    print("IRIS:", server_version(conn))
    cur = conn.cursor()

    if a.drop:
        try:
            cur.execute(f"DROP TABLE {tbl}")
            print(f"dropped {tbl}")
        except Exception:
            pass

    print(f"creating {tbl}  ({V.shape[0]} docs x {dims} dims)")
    cur.execute(
        f"CREATE TABLE {tbl} ("
        f"  DocId INTEGER NOT NULL,"
        f"  Embedding VECTOR(DOUBLE, {dims}),"
        f"  PRIMARY KEY (DocId)"
        f")"
    )

    t0 = time.time()
    sql = f"INSERT INTO {tbl} (DocId, Embedding) VALUES (?, TO_VECTOR(?, DOUBLE, {dims}))"
    rows = [(int(i), vector_literal(V[i])) for i in range(V.shape[0])]
    for s in range(0, len(rows), a.batch):
        cur.executemany(sql, rows[s:s + a.batch])
        conn.commit()
    print(f"inserted {len(rows):,} rows in {time.time()-t0:.1f}s")

    if a.arm == "ann":
        print("creating HNSW index (Distance='Cosine')")
        t0 = time.time()
        cur.execute(
            f"CREATE INDEX DocVecIdx_{dims} ON {tbl} (Embedding) AS HNSW(Distance='Cosine')"
        )
        conn.commit()
        print(f"index built in {time.time()-t0:.1f}s")
    else:
        print("no index: IRIS will brute-force this arm")

    cur.execute(f"SELECT COUNT(*) FROM {tbl}")
    print("row count in IRIS:", cur.fetchone()[0])

    # Round-trip fidelity check. If IRIS stores a different number than we sent,
    # every recall figure afterwards is contaminated, so check it now.
    cur.execute(f"SELECT TOP 1 DocId, Embedding FROM {tbl} ORDER BY DocId")
    did, emb = cur.fetchone()
    got = np.array([float(x) for x in str(emb).split(",")], dtype=np.float64)
    err = float(np.max(np.abs(got - V[int(did)])))
    print(f"round-trip max abs error on DocId {did}: {err:.3e}", end="  ")
    print("(exact)" if err == 0.0 else
          "(lossy - note this when reading recall numbers)")

    conn.close()
    print(f"\nNext: python 04_evaluate.py --artifact {a.artifact} --arm {a.arm}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
