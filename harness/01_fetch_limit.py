"""Fetch the LIMIT benchmark (Weller et al., ICLR 2026) into ./data.

LIMIT is deliberately trivial in content — documents are people with lists of
things they like, queries are "who likes X" — and deliberately adversarial in
*structure*: the relevance matrix is dense, so every pair of the 46 relevant
documents is the answer to some query. That structure, not the text, is what
breaks single-vector retrieval.

  full  : 50,000 documents, 1,000 queries, 2 relevant documents per query
  small : the 46 documents that are relevant to something, same 1,000 queries

The exact HuggingFace repo names are not hardcoded, because guessing them wrong
wastes a download. The script probes candidates through the datasets-server API
(a HEAD-weight call, no data transferred) and reports what actually exists.

Usage:
    python 01_fetch_limit.py --list                 # just probe, download nothing
    python 01_fetch_limit.py --variant small
    python 01_fetch_limit.py --repo someone/LIMIT   # force a specific repo
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"

CANDIDATES = {
    "small": [
        "orionweller/LIMIT-small",
        "google-deepmind/LIMIT-small",
        "orionweller/limit-small",
    ],
    "full": [
        "orionweller/LIMIT",
        "google-deepmind/LIMIT",
        "orionweller/limit",
    ],
}

UA = "limit-experiment/1.0"


def _get_json(url: str, timeout: int = 20):
    req = urllib.request.Request(url, headers={"User-Agent": UA,
                                               "Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8", errors="replace"))
    except urllib.error.HTTPError as e:
        return {"_http": e.code}
    except Exception as e:
        return {"_err": f"{type(e).__name__}: {e}"}


def probe(repo: str) -> dict:
    """Ask the datasets-server whether this repo is a real, served dataset."""
    d = _get_json(f"https://datasets-server.huggingface.co/splits?dataset={repo}")
    if isinstance(d, dict) and d.get("splits"):
        return {"repo": repo, "ok": True,
                "splits": [f'{s.get("config")}/{s.get("split")}' for s in d["splits"]]}
    return {"repo": repo, "ok": False, "why": d.get("_http") or d.get("_err") or "no splits"}


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["small", "full"], default="small")
    ap.add_argument("--repo", help="skip probing and use this HF repo id")
    ap.add_argument("--list", action="store_true", help="probe candidates and exit")
    a = ap.parse_args()

    DATA.mkdir(parents=True, exist_ok=True)

    if a.list:
        for variant, repos in CANDIDATES.items():
            print(f"\n=== {variant} ===")
            for r in repos:
                res = probe(r)
                mark = "LIVE" if res["ok"] else "  - "
                extra = ", ".join(res.get("splits", [])) if res["ok"] else res.get("why")
                print(f"  {mark} {r:<34} {extra}")
        print("\nPick a LIVE repo and pass it with --repo.")
        print("If none are live, the authoritative source is the paper's own repo:")
        print("  https://github.com/google-deepmind/limit")
        return 0

    repo = a.repo
    if not repo:
        for r in CANDIDATES[a.variant]:
            if probe(r)["ok"]:
                repo = r
                break
    if not repo:
        print("No candidate repo responded. Run with --list to see why, or fetch")
        print("manually from https://github.com/google-deepmind/limit and drop the")
        print(f"corpus/queries/qrels files into {DATA}")
        return 1

    print(f"using repo: {repo}")
    try:
        from datasets import load_dataset
    except ImportError:
        print("pip install datasets")
        return 1

    out = DATA / a.variant
    out.mkdir(parents=True, exist_ok=True)

    # LIMIT ships in BEIR shape: corpus, queries, and qrels as separate configs.
    # Pull whatever configs exist rather than assuming names.
    splits = probe(repo)["splits"]
    print("configs/splits available:", ", ".join(splits))
    for s in splits:
        config, split = s.split("/", 1)
        try:
            ds = load_dataset(repo, config, split=split)
        except Exception as e:
            print(f"  skip {s}: {type(e).__name__}: {e}")
            continue
        path = out / f"{config}__{split}.jsonl"
        ds.to_json(str(path), orient="records", lines=True, force_ascii=False)
        print(f"  wrote {path.name:<40} {len(ds):>8,} rows  cols={list(ds.features)}")

    print(f"\ndone -> {out}")
    print("Next: python 02_free_embedding.py --dims 768")
    return 0


if __name__ == "__main__":
    sys.exit(main())
