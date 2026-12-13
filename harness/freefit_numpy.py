"""NumPy Adam backend for the free-embedding fit, so the core test needs no torch.

The problem is tiny (46 documents, 1035 queries, a few hundred dimensions), so a
hand-written gradient is faster than importing a deep-learning stack and removes
the only heavy dependency from the critical path.

Loss, matching the paper's recipe: InfoNCE over the full batch, every other
document a negative, query and document vectors renormalised every step.

    s   = Un @ Vn.T                       (cosine, both unit norm)
    L   = mean_i [ logsumexp_j s_ij  -  (1/|P_i|) sum_{j in P_i} s_ij ]

The positive term is the MEAN of the positive scores, not logsumexp over them.
This matters and is easy to get wrong: logsumexp over positives is dominated by
the single best positive, so a query whose first gold document ranks top and
whose second ranks last still shows a loss near zero. LIMIT requires EVERY gold
document inside top-k, so every positive must be pushed up individually.

Gradient w.r.t. the scores:

    dL/ds_ij = (1/m) [ softmax(s_i)_j  -  1[j in P_i]/|P_i| ]

Then

    dL/dUn = G @ Vn        dL/dVn = G.T @ Un

A logit SCALE (inverse temperature) is essential: raw cosine lies in [-1,1], so
an unscaled softmax is nearly uniform and the gradient is far too weak to drive
the vectors apart. Without it the fit undershoots the paper's critical-n by 5-7.

and the normalisation is pushed through with the standard Jacobian

    for u = x/||x||,   dL/dx = (dL/du - u (u . dL/du)) / ||x||
"""
from __future__ import annotations

import numpy as np


def _normalize(X):
    n = np.linalg.norm(X, axis=1, keepdims=True)
    n = np.maximum(n, 1e-12)
    return X / n, n


def _unnormalize_grad(G_unit, X_unit, norms):
    """Chain rule through row-wise L2 normalisation."""
    dot = np.sum(G_unit * X_unit, axis=1, keepdims=True)
    return (G_unit - X_unit * dot) / norms


def fit_numpy(A: np.ndarray, n_docs: int, dims: int, iters: int = 20000,
              patience: int = 1000, lr: float = 1e-2, seed: int = 0,
              verbose: bool = False, scale: float = 20.0,
              eval_cb=None, eval_every: int = 50):
    """Optimise U (queries x dims) and V (docs x dims) against qrel matrix A.

    `eval_cb(Un, Vn) -> recall` is called every `eval_every` iterations. This
    mirrors Weller et al.'s reference implementation, which logs top-k accuracy
    on a fixed interval, keeps the MAXIMUM accuracy seen at any point during
    training ("max_accuracy_observed"), and stops the moment it reaches 1.0.
    Returns (Un, Vn, loss, best_recall, best_recall_state).
    """
    m = A.shape[0]
    rng = np.random.default_rng(seed)
    U = rng.standard_normal((m, dims))
    V = rng.standard_normal((n_docs, dims))

    # Adam state
    mU = np.zeros_like(U); vU = np.zeros_like(U)
    mV = np.zeros_like(V); vV = np.zeros_like(V)
    b1, b2, eps = 0.9, 0.999, 1e-8

    pos_mask = A > 0
    best, best_it, best_state = np.inf, 0, None
    best_recall, best_recall_state = -1.0, None

    for t in range(1, iters + 1):
        Un, nU = _normalize(U)
        Vn, nV = _normalize(V)
        S = scale * (Un @ Vn.T)

        # logsumexp over all documents
        mx = S.max(axis=1, keepdims=True)
        E = np.exp(S - mx)
        Z = E.sum(axis=1, keepdims=True)
        logZ = (np.log(Z) + mx).ravel()

        # mean of the positive scores - every positive must be pushed up
        npos = pos_mask.sum(axis=1, keepdims=True).astype(np.float64)
        npos = np.maximum(npos, 1.0)
        pos_mean = (np.where(pos_mask, S, 0.0).sum(axis=1, keepdims=True) / npos).ravel()

        loss = float(np.mean(logZ - pos_mean))

        if loss < best - 1e-9:
            best, best_it = loss, t
            best_state = (Un.copy(), Vn.copy())
        elif t - best_it > patience:
            break
        if verbose and t % 2000 == 0:
            print(f"      it {t:>6}  loss {loss:.6f}")

        # Their criterion: top-k accuracy sampled on an interval, maximum kept.
        if eval_cb is not None and (t == 1 or t % eval_every == 0):
            r = eval_cb(Un, Vn)
            if r > best_recall:
                best_recall = r
                best_recall_state = (Un.copy(), Vn.copy())
            if best_recall >= 1.0 - 1e-12:
                break

        # dL/dS
        G = scale * (E / Z - pos_mask / npos) / m

        gUn = G @ Vn
        gVn = G.T @ Un
        gU = _unnormalize_grad(gUn, Un, nU)
        gV = _unnormalize_grad(gVn, Vn, nV)

        for P, g, mm, vv in ((U, gU, mU, vU), (V, gV, mV, vV)):
            mm *= b1; mm += (1 - b1) * g
            vv *= b2; vv += (1 - b2) * (g * g)
            mhat = mm / (1 - b1 ** t)
            vhat = vv / (1 - b2 ** t)
            P -= lr * mhat / (np.sqrt(vhat) + eps)

    Un, Vn = best_state
    if best_recall_state is not None:
        rU, rV = best_recall_state
        rU, rV = rU.astype(np.float64), rV.astype(np.float64)
    else:
        rU = rV = None
    return (Un.astype(np.float64), Vn.astype(np.float64), best,
            best_recall, (rU, rV))
