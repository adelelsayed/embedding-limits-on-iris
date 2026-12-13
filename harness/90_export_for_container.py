"""Export a solved .npz artifact to plain text, for the in-container runner.

Why this exists: pip on this host cannot reach PyPI (TLS interception breaks
certificate verification), so the InterSystems DB-API driver cannot be installed
here. The IRIS container, however, already ships a Python with the `iris` module
built in — so the measurement runs *inside* the container instead.

The container's Python is not guaranteed to have numpy, so the artifact is
flattened to TSV here (where numpy exists) and the in-container runner stays
pure standard library. All the arithmetic under test happens in IRIS anyway.

Precision: values are written with repr(), which round-trips a float64 exactly.
Rounding here would manufacture the very fidelity loss the experiment measures.

Usage:
    python 90_export_for_container.py --artifact ../data/vectors/free_n46_k2_d768.npz
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent.parent / "data" / "export"


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact", required=True)
    a = ap.parse_args()

    z = np.load(a.artifact)
    U, V, combos = z["U"], z["V"], z["combos"]
    dims, n_docs, k = int(z["dims"]), int(z["n_docs"]), int(z["k"])
    recall = float(z["recall"])

    if recall < 1.0 - 1e-12:
        print(f"REFUSING: artifact recall is {recall:.6f}, not 1.0.")
        print("These vectors do not encode the answer, so IRIS would not be the")
        print("variable under test. Produce a SOLVED artifact first.")
        return 1

    OUT.mkdir(parents=True, exist_ok=True)
    tag = f"n{n_docs}_k{k}_d{dims}"

    docs = OUT / f"docs_{tag}.tsv"
    with docs.open("w", encoding="utf-8", newline="\n") as f:
        for i in range(V.shape[0]):
            f.write(f"{i}\t" + ",".join(repr(float(x)) for x in V[i]) + "\n")

    qs = OUT / f"queries_{tag}.tsv"
    with qs.open("w", encoding="utf-8", newline="\n") as f:
        for i in range(U.shape[0]):
            gold = ",".join(str(int(g)) for g in combos[i])
            f.write(f"{i}\t{gold}\t" + ",".join(repr(float(x)) for x in U[i]) + "\n")

    meta = OUT / f"meta_{tag}.tsv"
    meta.write_text(
        f"dims\t{dims}\nn_docs\t{n_docs}\nk\t{k}\n"
        f"n_queries\t{U.shape[0]}\nnumpy_recall\t{recall!r}\n",
        encoding="utf-8")

    print(f"wrote {docs.name}   {V.shape[0]:,} docs x {dims} dims")
    print(f"wrote {qs.name}   {U.shape[0]:,} queries")
    print(f"wrote {meta.name}")
    print(f"\n-> {OUT}")
    print("\nNext, from the project root:")
    print(f"  docker cp data/export iris-vector-limit:/opt/limit/export")
    print(f"  docker cp harness/in_container/run_limit.py iris-vector-limit:/opt/limit/")
    print(f"  docker exec iris-vector-limit irispython /opt/limit/run_limit.py --tag {tag}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
