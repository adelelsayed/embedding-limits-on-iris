"""Embed LIMIT-small with a locally-downloaded HF encoder (default BGE-base).

BGE specifics that matter for a fair test:
  * CLS pooling, not mean pooling (BGE is trained with the CLS token).
  * L2 normalise, so cosine == dot.
  * Queries get the retrieval instruction prefix the model was trained with.
    Omitting it understates BGE, which would bias this ablation toward the
    conclusion we are testing, so it is applied and recorded.

Run with the venv that has torch + transformers:
  C:/dev/bath/.venv/Scripts/python.exe harness/10_local_embed.py
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "limit_small"
OUT = ROOT / "data" / "export"
QPREFIX = "Represent this sentence for searching relevant passages: "


def recall_at_k(Q, D, gold, k):
    S = Q @ D.T
    top = np.argpartition(-S, kth=min(k, S.shape[1] - 1), axis=1)[:, :k]
    hits = total = 0
    for r, g in enumerate(gold):
        hits += len(set(top[r].tolist()) & g)
        total += len(g)
    return hits / total


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=str(ROOT / "models" / "bge-base-en-v1.5"))
    ap.add_argument("--tag", default="bge768")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--no-query-prefix", action="store_true")
    a = ap.parse_args()

    import torch
    from transformers import AutoTokenizer, AutoModel

    corpus = json.loads((DATA / "corpus.json").read_text(encoding="utf-8"))
    queries = json.loads((DATA / "queries.json").read_text(encoding="utf-8"))
    qrels = json.loads((DATA / "qrels.json").read_text(encoding="utf-8"))
    idx = {d["_id"]: i for i, d in enumerate(corpus)}
    gmap = {}
    for r in qrels:
        if int(r["score"]) > 0:
            gmap.setdefault(r["query-id"], set()).add(idx[r["corpus-id"]])
    gold = [gmap.get(q["_id"], set()) for q in queries]

    tok = AutoTokenizer.from_pretrained(a.model_dir)
    model = AutoModel.from_pretrained(a.model_dir)
    model.eval()
    dims = int(model.config.hidden_size)
    print(f"model {Path(a.model_dir).name} | {dims} dims | CLS pooling")

    def encode(texts):
        out = []
        with torch.no_grad():
            for i in range(0, len(texts), a.batch):
                b = tok(texts[i:i + a.batch], padding=True, truncation=True,
                        max_length=512, return_tensors="pt")
                h = model(**b).last_hidden_state[:, 0]          # CLS
                h = torch.nn.functional.normalize(h, p=2, dim=-1)
                out.append(h.numpy().astype(np.float64))
                print(f"   {min(i + a.batch, len(texts)):>5}/{len(texts)}", end="\r")
        print()
        return np.vstack(out)

    doc_texts = [(d.get("title", "") + " " + d["text"]).strip() for d in corpus]
    pre = "" if a.no_query_prefix else QPREFIX
    q_texts = [pre + q["text"] for q in queries]
    print(f"query prefix: {'NONE' if a.no_query_prefix else repr(QPREFIX)}")

    print(f"encoding {len(doc_texts)} docs ...")
    D = encode(doc_texts)
    print(f"encoding {len(q_texts)} queries ...")
    Q = encode(q_texts)

    print("\nnumpy exact recall:")
    for k in (2, 5, 10, 20):
        print(f"   recall@{k:<3} {recall_at_k(Q, D, gold, k):.4f}")

    OUT.mkdir(parents=True, exist_ok=True)
    tag = f"{a.tag}_n{len(corpus)}_k2_d{dims}"
    lit = lambda v: ",".join(repr(float(x)) for x in v)
    with open(OUT / f"docs_{tag}.tsv", "w", encoding="utf-8") as f:
        for i, v in enumerate(D):
            f.write(f"{i}\t{lit(v)}\n")
    with open(OUT / f"queries_{tag}.tsv", "w", encoding="utf-8") as f:
        for i, v in enumerate(Q):
            g = ",".join(str(x) for x in sorted(gold[i])) or "-1"
            f.write(f"{i}\t{g}\t{lit(v)}\n")
    with open(OUT / f"meta_{tag}.tsv", "w", encoding="utf-8") as f:
        f.write(f"dims\t{dims}\nn_docs\t{len(corpus)}\nk\t2\n"
                f"n_queries\t{len(queries)}\n"
                f"numpy_recall\t{recall_at_k(Q, D, gold, 2):.6f}\n"
                f"model\t{Path(a.model_dir).name}\n")
    print(f"\nwrote data/export/docs_{tag}.tsv  (tag {tag})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
