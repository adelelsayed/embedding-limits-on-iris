"""Embed LIMIT-small with OpenAI text-embedding-3-small, then export for IRIS.

Why this model: it is 1536-dim and is what a large share of real IRIS vector
deployments actually plug in, so it is more representative than MiniLM even
though it is not one of the models Weller et al. tested.

Network note: this environment's TLS interception breaks `requests`+certifi
(PyPI and huggingface_hub both fail), but `urllib` reaches api.openai.com
fine. So this deliberately uses urllib and the raw REST API rather than the
openai SDK, which cannot be installed here.

The API key is read from OPENAI_API_KEY and is never written to disk or logged.
"""
from __future__ import annotations
import json, os, sys, time, urllib.request, urllib.error
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "limit_small"
OUT = ROOT / "data" / "export"
MODEL = "text-embedding-3-small"
DIMS = 1536
URL = "https://api.openai.com/v1/embeddings"
BATCH = 128


def embed(texts: list[str], key: str) -> np.ndarray:
    vecs: list[list[float]] = []
    for i in range(0, len(texts), BATCH):
        chunk = texts[i:i + BATCH]
        body = json.dumps({"model": MODEL, "input": chunk}).encode("utf-8")
        req = urllib.request.Request(
            URL, data=body,
            headers={"Authorization": f"Bearer {key}",
                     "Content-Type": "application/json"})
        for attempt in range(5):
            try:
                with urllib.request.urlopen(req, timeout=120) as r:
                    payload = json.loads(r.read().decode("utf-8"))
                break
            except urllib.error.HTTPError as e:
                detail = e.read().decode("utf-8", "replace")[:300]
                if e.code in (429, 500, 502, 503) and attempt < 4:
                    wait = 2 ** attempt
                    print(f"   HTTP {e.code}, retrying in {wait}s")
                    time.sleep(wait)
                    continue
                raise SystemExit(f"OpenAI API error {e.code}: {detail}")
        data = sorted(payload["data"], key=lambda d: d["index"])
        vecs.extend(d["embedding"] for d in data)
        print(f"   embedded {min(i + BATCH, len(texts)):>5}/{len(texts)}")
    a = np.asarray(vecs, dtype=np.float64)
    if a.shape[1] != DIMS:
        raise SystemExit(f"expected {DIMS} dims, got {a.shape[1]}")
    # OpenAI returns unit vectors; renormalise defensively so cosine == dot.
    return a / np.linalg.norm(a, axis=1, keepdims=True)


def recall_at_k(Q: np.ndarray, D: np.ndarray, gold: list[set[int]], k: int) -> float:
    S = Q @ D.T
    top = np.argpartition(-S, kth=min(k, S.shape[1] - 1), axis=1)[:, :k]
    hits = total = 0
    for r, g in enumerate(gold):
        hits += len(set(top[r].tolist()) & g)
        total += len(g)
    return hits / total


def vec_literal(v: np.ndarray) -> str:
    return ",".join(repr(float(x)) for x in v)


def main() -> int:
    key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not key:
        print("OPENAI_API_KEY is not set. Export it and re-run:\n"
              "  export OPENAI_API_KEY=sk-...\n"
              "The key is read from the environment only; it is never written "
              "to disk or printed.", file=sys.stderr)
        return 2

    corpus = json.loads((DATA / "corpus.json").read_text(encoding="utf-8"))
    queries = json.loads((DATA / "queries.json").read_text(encoding="utf-8"))
    qrels = json.loads((DATA / "qrels.json").read_text(encoding="utf-8"))
    idx = {d["_id"]: i for i, d in enumerate(corpus)}
    gmap: dict[str, set[int]] = {}
    for r in qrels:
        if int(r["score"]) > 0:
            gmap.setdefault(r["query-id"], set()).add(idx[r["corpus-id"]])

    doc_texts = [(d.get("title", "") + " " + d["text"]).strip() for d in corpus]
    q_texts = [q["text"] for q in queries]
    gold = [gmap.get(q["_id"], set()) for q in queries]

    print(f"model {MODEL} ({DIMS} dims)")
    print(f"embedding {len(doc_texts)} docs ...")
    D = embed(doc_texts, key)
    print(f"embedding {len(q_texts)} queries ...")
    Q = embed(q_texts, key)

    print(f"\nnumpy exact recall (ground truth for the IRIS comparison):")
    for k in (2, 5, 10, 20):
        print(f"   recall@{k:<3} {recall_at_k(Q, D, gold, k):.4f}")

    OUT.mkdir(parents=True, exist_ok=True)
    tag = f"real1536_n{len(corpus)}_k2_d{DIMS}"
    with open(OUT / f"docs_{tag}.tsv", "w", encoding="utf-8") as f:
        for i, v in enumerate(D):
            f.write(f"{i}\t{vec_literal(v)}\n")
    with open(OUT / f"queries_{tag}.tsv", "w", encoding="utf-8") as f:
        for i, v in enumerate(Q):
            g = ",".join(str(x) for x in sorted(gold[i])) or "-1"
            f.write(f"{i}\t{g}\t{vec_literal(v)}\n")
    with open(OUT / f"meta_{tag}.tsv", "w", encoding="utf-8") as f:
        # Key names must match what harness/in_container/run_limit.py reads.
        f.write(f"dims\t{DIMS}\nn_docs\t{len(corpus)}\nk\t2\n"
                f"n_queries\t{len(queries)}\n"
                f"numpy_recall\t{recall_at_k(Q, D, gold, 2):.6f}\n"
                f"model\t{MODEL}\n")
    np.savez_compressed(ROOT / "data" / "vectors" / f"{tag}.npz", Q=Q, D=D,
                        gold=np.array([sorted(g) for g in gold], dtype=np.int32))
    print(f"\nwrote data/export/docs_{tag}.tsv and queries_{tag}.tsv")
    print(f"next: load into IRIS as VECTOR(DOUBLE, {DIMS}) with tag {tag}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
