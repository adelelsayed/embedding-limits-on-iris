"""Give HNSW a corpus large enough that it has to prune, then measure the penalty.

Why this is needed
------------------
The n=46 run showed an HNSW penalty of exactly +0.0000, and that result is close
to meaningless. With 46 nodes and M typically 16-64, the proximity graph is
nearly fully connected: the greedy walk reaches any node in a hop or two, so it
inspects essentially the whole corpus and degenerates into exact search. HNSW
cannot be wrong until it is forced to choose.

Construction
------------
Keep the 46 gold document vectors from a SOLVED artifact, then pad the corpus
with N distractors so the index has something to get lost in. Two flavours:

  --distractor random   uniform on the unit sphere. Easy: they land far from the
                        gold cluster, so the graph separates them trivially.
  --distractor hard     interpolated between pairs of gold vectors and renormalised,
                        so distractors sit *inside* the region the queries search.
                        This is what actually stresses the graph.

Then the critical guard: re-verify in numpy that exact cosine top-k is STILL
100% correct after padding. If a distractor displaces a gold document, the task
itself has changed and any IRIS shortfall would be the corpus's fault, not the
index's. Distractors that break ground truth are rejected and resampled further
from the gold set.

Only once numpy still scores 1.0 is the padded corpus exported for IRIS.

Usage:
    python 06_scale_hnsw.py --artifact ../data/vectors/free_n46_k2_d768.npz \
        --pad 50000 --distractor hard
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent.parent / "data" / "export"


def exact_recall(U, V, combos, k):
    S = U @ V.T
    topk = np.argpartition(-S, kth=min(k, S.shape[1] - 1), axis=1)[:, :k]
    hits = total = 0
    for i, gold in enumerate(combos):
        hits += len(set(topk[i].tolist()) & set(gold.tolist()))
        total += len(gold)
    return hits / total


def make_distractors(V_gold, pad, kind, rng, margin):
    d = V_gold.shape[1]
    if kind == "random":
        X = rng.standard_normal((pad, d))
    else:
        # Interpolate between random pairs of gold vectors: lands distractors in
        # the same region of the sphere the queries point at, which is what makes
        # the graph walk non-trivial.
        i = rng.integers(0, V_gold.shape[0], pad)
        j = rng.integers(0, V_gold.shape[0], pad)
        t = rng.uniform(0.15, 0.85, (pad, 1))
        X = t * V_gold[i] + (1.0 - t) * V_gold[j]
        X += rng.standard_normal((pad, d)) * margin
    X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    return X


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact", required=True)
    ap.add_argument("--pad", type=int, default=50000)
    ap.add_argument("--distractor", choices=["random", "hard"], default="hard")
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-tries", type=int, default=8)
    a = ap.parse_args()

    z = np.load(a.artifact)
    U, V, combos = z["U"], z["V"], z["combos"]
    dims, n_gold = int(z["dims"]), int(z["n_docs"])
    if float(z["recall"]) < 1.0 - 1e-12:
        print("REFUSING: base artifact is not SOLVED."); return 1

    print(f"base: {n_gold} gold docs x {dims} dims, {U.shape[0]:,} queries")
    print(f"padding with {a.pad:,} '{a.distractor}' distractors\n")

    rng = np.random.default_rng(a.seed)
    margin = 0.05
    for attempt in range(1, a.max_tries + 1):
        X = make_distractors(V, a.pad, a.distractor, rng, margin)
        V_all = np.vstack([V, X])
        r = exact_recall(U, V_all, combos, a.k)
        print(f"  attempt {attempt}: noise margin {margin:.3f} -> "
              f"numpy exact recall@{a.k} = {r:.6f}", end="  ")
        if r >= 1.0 - 1e-12:
            print("[ground truth preserved]")
            break
        print("[distractors displaced gold - pushing them further out]")
        margin *= 2.0
    else:
        print("\nCould not pad without breaking ground truth. Use --distractor random,")
        print("or a smaller --pad. Reporting IRIS numbers on a broken corpus would")
        print("attribute the corpus's failure to the index.")
        return 1

    tag = f"n{V_all.shape[0]}_k{a.k}_d{dims}"
    OUT.mkdir(parents=True, exist_ok=True)

    docs = OUT / f"docs_{tag}.tsv"
    with docs.open("w", encoding="utf-8", newline="\n") as f:
        for i in range(V_all.shape[0]):
            f.write(f"{i}\t" + ",".join(repr(float(x)) for x in V_all[i]) + "\n")

    qs = OUT / f"queries_{tag}.tsv"
    with qs.open("w", encoding="utf-8", newline="\n") as f:
        for i in range(U.shape[0]):
            gold = ",".join(str(int(g)) for g in combos[i])
            f.write(f"{i}\t{gold}\t" + ",".join(repr(float(x)) for x in U[i]) + "\n")

    (OUT / f"meta_{tag}.tsv").write_text(
        f"dims\t{dims}\nn_docs\t{V_all.shape[0]}\nk\t{a.k}\n"
        f"n_queries\t{U.shape[0]}\nnumpy_recall\t{r!r}\n"
        f"n_gold\t{n_gold}\nn_pad\t{a.pad}\ndistractor\t{a.distractor}\n",
        encoding="utf-8")

    mb = docs.stat().st_size / 1e6
    print(f"\nwrote docs_{tag}.tsv  {V_all.shape[0]:,} docs  ({mb:,.0f} MB)")
    print(f"wrote queries_{tag}.tsv  {U.shape[0]:,} queries")
    print(f"\nGold documents keep ids 0..{n_gold-1}; distractors are {n_gold}..{V_all.shape[0]-1}.")
    print(f"numpy exact recall@{a.k} on the padded corpus: {r:.6f}")
    print(f"\nNow, from the project root:")
    print(f"  docker cp data/export iris-vector-limit:/opt/limit/export")
    print(f"  docker exec ... run_limit.py --tag {tag} --k {a.k} --rebuild")
    return 0


if __name__ == "__main__":
    sys.exit(main())
