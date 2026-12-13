"""Build vectors that PROVABLY solve LIMIT, so any loss afterwards is IRIS's.

This is the heart of the experiment, and it uses no embedding model.

The reasoning
-------------
"Does IRIS vector search have the problem?" is two questions wearing one coat:

  (1) Can a d-dimensional vector encode the answer at all?   -> geometry,
      nothing to do with IRIS. Weller et al. prove it cannot, past a point.
  (2) Given vectors that DO encode the answer, does IRIS return it?  -> IRIS.

Feeding IRIS the output of SapBERT or Qwen3 answers neither, because a failure
could be the model's. So instead we optimise free vectors directly against the
LIMIT relevance matrix until exact cosine top-k is 100% correct, verify that in
numpy, and only then hand them to IRIS. Every point of recall IRIS then loses is
attributable to IRIS: its VECTOR type, its precision, or its HNSW index.

Mode --replicate-critical-n is the self-check. The paper reports the largest
corpus size n for which free embeddings still reach 100% at each dimension d
(Table 6: d=4 -> 10, d=8 -> 28, d=16 -> 79, d=24 -> 170, d=32 -> 296). If our
optimiser reproduces those, the pipeline is trustworthy. If it does not, nothing
downstream of it means anything. Run this before believing any IRIS number.

Usage:
    python 02_free_embedding.py --replicate-critical-n     # validate the method
    python 02_free_embedding.py --docs 46 --dims 768       # make the artifact
    python 02_free_embedding.py --docs 46 --sweep 32,64,128,256,512,768
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np

# `python -I` strips the script's own directory from sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parent))

OUT = Path(__file__).resolve().parent.parent / "data" / "vectors"

# Paper Table 6, for the self-check. d -> critical n (largest n solvable at k=2).
PAPER_CRITICAL_N = {4: 10, 6: 19, 8: 28, 10: 36, 12: 47, 14: 62, 16: 79,
                    20: 120, 24: 170, 28: 229, 32: 296}


def build_qrels(n_docs: int, k: int = 2, max_queries: int | None = None):
    """LIMIT's 'dense' pattern: every k-subset of the n documents is a query.

    This is how the paper chose n=46 for the released set: C(46,2)=1035, which
    is the largest n whose pair count fits in ~1000 queries.
    """
    combos = list(itertools.combinations(range(n_docs), k))
    if max_queries is not None and len(combos) > max_queries:
        rng = np.random.default_rng(0)
        idx = rng.choice(len(combos), max_queries, replace=False)
        combos = [combos[i] for i in sorted(idx)]
    A = np.zeros((len(combos), n_docs), dtype=np.float32)
    for i, c in enumerate(combos):
        A[i, list(c)] = 1.0
    return A, combos


def recall_at_k(U: np.ndarray, V: np.ndarray, combos, k: int) -> float:
    """Exact cosine top-k recall, computed in numpy. This is ground truth."""
    S = U @ V.T
    topk = np.argpartition(-S, kth=min(k, S.shape[1] - 1), axis=1)[:, :k]
    hits = 0
    total = 0
    for i, gold in enumerate(combos):
        got = set(topk[i].tolist())
        hits += len(got & set(gold))
        total += len(gold)
    return hits / total


def fit(n_docs: int, dims: int, k: int = 2, max_queries: int | None = None,
        iters: int = 20000, patience: int = 1000, lr: float = 1e-2,
        seed: int = 0, verbose: bool = False, scale: float = 20.0,
        restarts: int = 1, backend: str = "auto", eval_every: int = 50):
    """Optimise unit-norm query and document vectors against the qrel matrix.

    Paper's recipe: Adam, InfoNCE over the full batch with every other document
    as a negative, vectors renormalised each step, early stop after `patience`
    iterations without loss improvement.
    """
    A, combos = build_qrels(n_docs, k, max_queries)
    torch = None
    if backend in ("auto", "torch"):
        try:
            import torch  # noqa: F811
        except ImportError:
            if backend == "torch":
                raise
    if torch is None:
        # NumPy backend: the problem is small, and this keeps torch off the
        # critical path so the core test runs in a bare interpreter. It also
        # avoids Anaconda-MKL / torch duplicate-OpenMP aborts on Windows.
        from freefit_numpy import fit_numpy
        cb = (lambda Un, Vn: recall_at_k(Un, Vn, combos, k))
        bestU = bestV = None
        bestL = float("inf")
        bestR = -1.0
        for rs in range(max(1, restarts)):
            U, V, loss, rmax, rstate = fit_numpy(
                A, n_docs, dims, iters=iters, patience=patience, lr=lr,
                seed=seed + rs, verbose=verbose, scale=scale,
                eval_cb=cb, eval_every=eval_every)
            # Report the params at the accuracy peak, as their
            # max_accuracy_observed criterion implies.
            if rstate[0] is not None and rmax > recall_at_k(U, V, combos, k):
                U, V = rstate
            r = max(rmax, recall_at_k(U, V, combos, k))
            # a restart that solves it outright wins immediately
            if r > bestR or (r == bestR and loss < bestL):
                bestU, bestV, bestL, bestR = U, V, loss, r
            if bestR >= 1.0 - 1e-12:
                break
        return bestU, bestV, combos, bestL, bestR

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    At = torch.tensor(A, device=dev)
    g = torch.Generator(device=dev).manual_seed(seed)

    U = torch.randn(A.shape[0], dims, generator=g, device=dev, requires_grad=True)
    V = torch.randn(n_docs, dims, generator=g, device=dev, requires_grad=True)
    opt = torch.optim.Adam([U, V], lr=lr)

    best, best_it, best_state = float("inf"), 0, None
    best_recall, best_recall_state = -1.0, None
    for it in range(iters):
        opt.zero_grad()
        Un = torch.nn.functional.normalize(U, dim=-1)
        Vn = torch.nn.functional.normalize(V, dim=-1)
        logits = Un @ Vn.T                      # cosine, since both are unit norm
        # Multi-positive InfoNCE. The positive term is the MEAN of positive
        # scores, not logsumexp over them: logsumexp is dominated by the single
        # best positive, so one gold doc ranked top hides a second ranked last.
        # LIMIT needs every gold doc inside top-k.
        logits = logits * scale
        logZ = torch.logsumexp(logits, dim=1)
        npos = At.sum(dim=1).clamp(min=1.0)
        pos = (logits * At).sum(dim=1) / npos
        loss = (logZ - pos).mean()
        loss.backward()
        opt.step()

        L = float(loss.detach())
        if L < best - 1e-6:
            best, best_it = L, it
            best_state = (Un.detach().cpu().numpy().copy(),
                          Vn.detach().cpu().numpy().copy())
        elif it - best_it > patience:
            break
        if verbose and it % 2000 == 0:
            print(f"      it {it:>6}  loss {L:.6f}")

        # Their criterion: top-k accuracy sampled on an interval, maximum kept.
        if it == 0 or (it + 1) % eval_every == 0:
            cU = Un.detach().cpu().numpy().astype(np.float64)
            cV = Vn.detach().cpu().numpy().astype(np.float64)
            r = recall_at_k(cU, cV, combos, k)
            if r > best_recall:
                best_recall, best_recall_state = r, (cU, cV)
            if best_recall >= 1.0 - 1e-12:
                break

    Un, Vn = best_state
    Un, Vn = Un.astype(np.float64), Vn.astype(np.float64)
    if best_recall_state is not None and best_recall > recall_at_k(Un, Vn, combos, k):
        Un, Vn = best_recall_state
    return Un, Vn, combos, best, max(best_recall, recall_at_k(Un, Vn, combos, k))


def replicate_critical_n(args) -> int:
    """Self-check: is our optimiser at least as strong as the paper's?

    IMPORTANT framing. The paper's critical-n is NOT a theorem; it is whatever
    their optimiser achieved, and they describe free embeddings as a best case.
    So the test is one-sided:

        ours >= paper's   -> our fit is at least as strong. Method validated.
        ours <  paper's   -> our fit is weaker, and any IRIS number produced
                             from it would be measuring our optimiser, not IRIS.

    Overshooting is a good outcome, not a discrepancy.
    """
    print("Checking our optimiser against Weller et al. Table 6 (k=2).")
    print("Their n is an EMPIRICAL optimiser result, not a bound, so the test is")
    print("one-sided: ours >= theirs validates the method; ours < theirs breaks it.\n")
    print(f"{'d':>4} {'paper n':>9} {'ours':>8}  verdict")
    rows = []
    for d in sorted(PAPER_CRITICAL_N):
        if args.max_dim and d > args.max_dim:
            break
        paper_n = PAPER_CRITICAL_N[d]
        ceiling = paper_n + args.headroom
        cache: dict[int, float] = {}

        def solves(n: int) -> bool:
            """True if n docs can be perfectly separated at this d.

            Uses their accuracy signal: the maximum top-k accuracy observed at
            any logged iteration, not the accuracy of the final parameters.
            """
            if n not in cache:
                _, _, _, _, r = fit(n, d, k=2, iters=args.iters,
                                    patience=args.patience, seed=args.seed,
                                    scale=args.scale, restarts=args.restarts,
                                    backend=args.backend,
                                    eval_every=args.eval_every)
                cache[n] = r
            return cache[n] >= 1.0 - 1e-12

        # Their reference implementation uses a galloping + binary search over
        # n. That assumes success is monotone in n, and MEASURABLY IT IS NOT:
        # at d=4, n=8 fails while n=9 and n=10 both solve. A binary search then
        # undershoots (it reported 7, skipping 9 and 10 entirely). So we scan
        # the whole bracket exhaustively. The range is small and the extra fits
        # are cheap compared with reporting a search artifact as a capability.
        lo_n = max(3, paper_n - 6)
        solvable = [n for n in range(lo_n, ceiling + 1) if solves(n)]
        hit_paper_n = paper_n in solvable
        ours = max(solvable) if solvable else 0
        capped = ours == ceiling
        gaps = [n for n in range(lo_n, ours) if n not in solvable]

        if hit_paper_n:
            verdict = f"OK (paper n solved; max {'>=' if capped else ''}{ours})"
        else:
            verdict = f"MISSED paper n={paper_n} (max {ours}) - check downstream"
        print(f"{d:>4} {paper_n:>9} {('>=' + str(ours)) if capped else ours:>8}  {verdict}")
        rows.append({"dims": d, "paper_n": paper_n, "our_n": ours,
                     "capped": capped, "paper_n_solved": hit_paper_n,
                     "solvable": solvable, "nonmonotone_gaps": gaps})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "critical_n_replication.json").write_text(json.dumps(rows, indent=2))
    print(f"\nwrote {OUT / 'critical_n_replication.json'}")
    return 0


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", type=int, default=46, help="corpus size n")
    ap.add_argument("--dims", type=int, default=768)
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--max-queries", type=int, default=None)
    ap.add_argument("--sweep", help="comma-separated dimensions")
    ap.add_argument("--replicate-critical-n", action="store_true")
    ap.add_argument("--max-dim", type=int, default=32, help="cap for the replication")
    ap.add_argument("--headroom", type=int, default=12,
                    help="how far above the paper's n to search before capping")
    ap.add_argument("--iters", type=int, default=20000)
    ap.add_argument("--patience", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--scale", type=float, default=20.0,
                    help="InfoNCE logit scale (inverse temperature)")
    ap.add_argument("--restarts", type=int, default=1)
    ap.add_argument("--backend", choices=("auto", "numpy", "torch"),
                    default="auto",
                    help="numpy avoids the Anaconda-MKL/torch OpenMP abort")
    ap.add_argument("--eval-every", type=int, default=50,
                    help="top-k accuracy sampling interval (their log_interval)")
    a = ap.parse_args()

    if a.replicate_critical_n:
        return replicate_critical_n(a)

    dims_list = [int(x) for x in a.sweep.split(",")] if a.sweep else [a.dims]
    OUT.mkdir(parents=True, exist_ok=True)

    print(f"corpus n={a.docs}  k={a.k}  queries=C({a.docs},{a.k})"
          f"={len(list(itertools.combinations(range(a.docs), a.k))):,}")
    print(f"{'dims':>6} {'recall@k':>10} {'loss':>10} {'secs':>7}  artifact")
    for d in dims_list:
        t0 = time.time()
        U, V, combos, loss, rmax = fit(a.docs, d, a.k, a.max_queries,
                                       a.iters, a.patience, seed=a.seed,
                                       scale=a.scale, restarts=a.restarts,
                                       backend=a.backend,
                                       eval_every=a.eval_every)
        # Verify on the returned parameters. The exported artifact must itself
        # be solved -- a peak seen mid-training and then lost is no use to IRIS.
        r = recall_at_k(U, V, combos, a.k)
        dt = time.time() - t0
        path = OUT / f"free_n{a.docs}_k{a.k}_d{d}.npz"
        np.savez_compressed(path, U=U, V=V,
                            combos=np.array(combos, dtype=np.int32),
                            recall=r, dims=d, n_docs=a.docs, k=a.k)
        flag = "SOLVED" if r >= 1.0 - 1e-12 else "not solvable at this d"
        print(f"{d:>6} {r:>10.4f} {loss:>10.5f} {dt:>7.1f}  {path.name}  [{flag}]")

    print("\nOnly hand IRIS an artifact marked SOLVED. If recall is already below")
    print("1.0 here, the vectors cannot express the answer and IRIS is not the")
    print("variable under test.")
    print("\nNext: python 03_load_iris.py --artifact <file.npz> --arm exact")
    return 0


if __name__ == "__main__":
    sys.exit(main())
