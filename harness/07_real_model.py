"""The decisive contrast: same IRIS, same corpus, same queries, REAL embeddings.

The free-embedding run showed IRIS returning 1.0000 at every k. That proves IRIS
is faithful, but it says nothing about whether the problem exists, because the
vectors were built to work.

This script changes exactly one variable: where the vectors come from. It takes
the real LIMIT-small text and embeds it with an actual sentence encoder. If
recall collapses while IRIS's arithmetic stays bit-exact, the locus of failure is
the encoder, and that is the paper's finding reproduced inside IRIS.

For reference, the paper's recall@2 on this same 46-document set:

    BM25 (not an embedder)      97.8
    GTE-ModernColBERT (multi)   83.5
    Promptriever Llama3 4096    54.3
    GritLM 4096                 38.4
    Gemini Embedding 3072       33.7
    E5-Mistral 4096             29.5
    Qwen3 Embedding 4096        19.0

all-MiniLM-L6-v2 is 384-dimensional and far smaller than any of those, so expect
it at or below the bottom of that range. The point is not to win; it is to show
the collapse happening on vectors IRIS stores perfectly.

No `datasets` package is required - rows come from the HuggingFace datasets-server
REST API, because pip cannot reach PyPI on this host (TLS interception) while
huggingface.co answers fine.

Run with an interpreter that has torch + transformers, e.g.
    c:/dev/bath/.venv/Scripts/python.exe 07_real_model.py
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "export"
RAW = ROOT / "data" / "limit_small"
DATASET = "orionweller/LIMIT-small"
UA = "limit-experiment/1.0"


def fetch_rows(config: str, split: str, total_hint: int = 0) -> list[dict]:
    """Page through the datasets-server rows API (100 rows max per call)."""
    rows, offset = [], 0
    while True:
        q = urllib.parse.urlencode({
            "dataset": DATASET, "config": config, "split": split,
            "offset": offset, "length": 100})
        req = urllib.request.Request(
            f"https://datasets-server.huggingface.co/rows?{q}",
            headers={"User-Agent": UA, "Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            d = json.loads(r.read().decode("utf-8", errors="replace"))
        batch = [x["row"] for x in d.get("rows", [])]
        rows += batch
        total = d.get("num_rows_total", total_hint)
        offset += len(batch)
        if not batch or offset >= total:
            break
    return rows


def embed(texts: list[str], model_name: str, batch: int = 32) -> np.ndarray:
    """Mean-pool over tokens with the attention mask, then L2-normalise.

    That is exactly what sentence-transformers does for all-MiniLM-L6-v2, so the
    vectors match what anyone using that model would get.
    """
    import torch
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name)
    mdl = AutoModel.from_pretrained(model_name).eval()
    out = []
    with torch.no_grad():
        for s in range(0, len(texts), batch):
            enc = tok(texts[s:s + batch], padding=True, truncation=True,
                      max_length=512, return_tensors="pt")
            h = mdl(**enc).last_hidden_state
            m = enc["attention_mask"].unsqueeze(-1).to(h.dtype)
            v = (h * m).sum(1) / m.sum(1).clamp(min=1e-9)
            v = torch.nn.functional.normalize(v, dim=-1)
            out.append(v.cpu().numpy())
            print(f"    embedded {min(s+batch, len(texts)):>5}/{len(texts)}", end="\r")
    print()
    return np.vstack(out).astype(np.float64)


def recall_at_k(U, V, gold_lists, k):
    S = U @ V.T
    topk = np.argpartition(-S, kth=min(k, S.shape[1] - 1), axis=1)[:, :k]
    hits = total = 0
    for i, gold in enumerate(gold_lists):
        hits += len(set(topk[i].tolist()) & set(gold))
        total += len(gold)
    return hits / total


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--k", default="2,10,20")
    a = ap.parse_args()

    RAW.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)

    print("fetching LIMIT-small from the datasets-server API")
    corpus = fetch_rows("corpus", "corpus", 46)
    queries = fetch_rows("queries", "queries", 1000)
    qrels = fetch_rows("default", "test", 2000)
    print(f"  corpus {len(corpus)}  queries {len(queries)}  qrels {len(qrels)}")
    (RAW / "corpus.json").write_text(json.dumps(corpus), encoding="utf-8")
    (RAW / "queries.json").write_text(json.dumps(queries), encoding="utf-8")
    (RAW / "qrels.json").write_text(json.dumps(qrels), encoding="utf-8")

    doc_ids = [c["_id"] for c in corpus]
    doc_ix = {d: i for i, d in enumerate(doc_ids)}
    doc_text = [(c.get("title") or "") + " " + c["text"] for c in corpus]

    q_ids = [q["_id"] for q in queries]
    q_ix = {q: i for i, q in enumerate(q_ids)}
    q_text = [q["text"] for q in queries]

    gold = [[] for _ in q_ids]
    skipped = 0
    for r in qrels:
        if int(r.get("score", 0)) <= 0:
            continue
        qi, ci = q_ix.get(r["query-id"]), doc_ix.get(r["corpus-id"])
        if qi is None or ci is None:
            skipped += 1
            continue
        gold[qi].append(ci)
    kept = [i for i, g in enumerate(gold) if g]
    print(f"  queries with at least one relevant doc: {len(kept)}  (skipped qrels: {skipped})")

    print(f"\nembedding with {a.model}")
    V = embed(doc_text, a.model)
    U_all = embed(q_text, a.model)
    dims = V.shape[1]
    U = U_all[kept]
    gold_kept = [gold[i] for i in kept]
    print(f"  dims = {dims}")

    print(f"\n--- numpy exact cosine, real embeddings ---")
    print(f"{'k':>4} {'recall':>9}")
    recs = {}
    for k in [int(x) for x in a.k.split(",")]:
        recs[k] = recall_at_k(U, V, gold_kept, k)
        print(f"{k:>4} {recs[k]:>9.4f}")

    base_k = max(1, min(len(g) for g in gold_kept))
    tag = f"real{dims}_n{len(doc_ids)}_k{base_k}_d{dims}"

    with (OUT / f"docs_{tag}.tsv").open("w", encoding="utf-8", newline="\n") as f:
        for i in range(V.shape[0]):
            f.write(f"{i}\t" + ",".join(repr(float(x)) for x in V[i]) + "\n")
    with (OUT / f"queries_{tag}.tsv").open("w", encoding="utf-8", newline="\n") as f:
        for i in range(U.shape[0]):
            g = ",".join(str(int(x)) for x in gold_kept[i])
            f.write(f"{i}\t{g}\t" + ",".join(repr(float(x)) for x in U[i]) + "\n")
    (OUT / f"meta_{tag}.tsv").write_text(
        f"dims\t{dims}\nn_docs\t{V.shape[0]}\nk\t{base_k}\n"
        f"n_queries\t{U.shape[0]}\nnumpy_recall\t{recs[base_k]!r}\n"
        f"model\t{a.model}\n", encoding="utf-8")

    print(f"\nwrote docs_{tag}.tsv / queries_{tag}.tsv / meta_{tag}.tsv")
    print("\nNOTE: numpy_recall in the meta file is the real model's recall, NOT 1.0.")
    print("run_limit.py reports it as 'ground truth', so for this arm read that")
    print("column as 'what exact cosine achieves on these vectors'. IRIS matching")
    print("it means IRIS is faithful; the shortfall from 1.0 is the ENCODER's.")
    print(f"\nNext:")
    print(f"  docker cp data/export iris-vector-limit:/opt/limit/export")
    print(f"  docker exec ... run_limit.py --tag {tag} --k {a.k} --rebuild")
    return 0


if __name__ == "__main__":
    sys.exit(main())
