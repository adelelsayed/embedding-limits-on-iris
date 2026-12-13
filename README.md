# Implementing the Embedding-Retrieval Limits Paper on InterSystems IRIS

An implementation of *On the Theoretical Limitations of Embedding-Based Retrieval*
(Weller, Boratko, Naim & Lee, ICLR 2026 —
[arXiv 2508.21038](https://arxiv.org/abs/2508.21038) ·
[code](https://github.com/google-deepmind/limit)) on InterSystems IRIS vector
search: reproducing the paper's own results, measuring where IRIS sits against
them, and extending the work into the one case the paper explicitly leaves open —
**approximate (HNSW) search**, for which it provides no bound.

Everything runs in a dedicated IRIS 2026.1 container on non-default ports. Full
write-up in **[RESULTS.md](RESULTS.md)**; the Developer Community article is
**[ARTICLE_DC.md](ARTICLE_DC.md)**.

---

## Headline findings

| # | finding |
|---|---|
| 1 | **IRIS exact vector search is bit-faithful.** It reproduced numpy to four decimals in every run, at 384, 768, 1536 dims and at 46 → 50,046 docs. Worst round-trip \|1 − cos\| = **0.000e+00** over 50,046 vectors. |
| 2 | **The HNSW index costs 11–15% of recall@2** on a corpus where the answer is provably representable — the measurement the paper does not have. |
| 3 | **That penalty *shrinks* with corpus size** (−0.1493 at 20k docs → −0.1106 at 50k), while the over-fetch needed to rescue stragglers *grows* (2.5% → 4.0% of corpus). |
| 4 | **Encoder scale does not rescue this workload.** MiniLM-384d 16.2%, BGE-768d 17.2%, OpenAI text-embedding-3-small-1536d **25.1%** recall@2 on 46 documents. |
| 5 | **IRIS's own iFind scores 98.95%** on the same data at 80× lower latency — matching BM25 (99.15% reproduced, 97.8% published). |
| 6 | **Equal-weight RRF hybrid is *worse* than iFind alone** on all three encoders. Tripling the dense arm's recall moved the hybrid ceiling not at all. |

A note on #1: that is a *good* result for IRIS, and it is what licenses every other
number here. Because exact search is faithful, the losses measured elsewhere are
attributable to the encoder or the index, not to the database's arithmetic.

---

## Why the experiment is built this way

"How does IRIS behave under the paper's construction?" is two questions wearing
one coat, and conflating them produces a meaningless answer:

1. **Can a `d`-dimensional vector encode the answer at all?** Pure geometry. The
   paper proves it cannot, past a point that depends on the *relevance pattern*.
   This has nothing to do with any database — IRIS, pgvector, FAISS and Pinecone
   inherit it identically.
2. **Given vectors that *do* encode the answer, does IRIS return it?** This is the
   only part that is about IRIS.

Loading an off-the-shelf encoder into IRIS answers **neither**, because any failure
could always be the model's fault.

**So the core arm uses no language model at all.** It optimises *free vectors* by
gradient descent directly against the LIMIT relevance matrix until exact cosine
top-k is 100% correct, verifies that in numpy, and only then hands them to IRIS.
The vectors are *provably sufficient by construction*, so every point of recall
IRIS subsequently loses is attributable to IRIS.

Three arms, measured side by side:

| arm | what it is | what it tests |
|---|---|---|
| **numpy exact** | brute force in Python | ground truth |
| **IRIS exact** | `VECTOR_COSINE`, no index | IRIS arithmetic and fidelity |
| **IRIS HNSW** | same query, `AS HNSW(Distance='Cosine')` | IRIS approximation |

---

## Reproducing it

### 1. Bring up the container

```bash
./bring_up.sh          # waits for Docker, builds, waits for health
# or:
docker compose up -d --build
```

Ports are deliberately non-default — **1973** (superserver) and **52774**
(web) — so this cannot collide with an existing IRIS instance.

### 2. Validate the fitter against the paper (do this first)

```bash
python harness/02_free_embedding.py --replicate-critical-n \
    --backend numpy --scale 10 --iters 100000 --patience 1000 \
    --seed 42 --eval-every 50 --max-dim 12 --headroom 12
```

Reproduces the paper's free-embedding critical-n (their Table 6, k=2) using their
loss, temperature, optimiser and success criterion:

| d | paper's n | this harness |
|---:|---:|---:|
| 4 | 10 | **10** |
| 6 | 19 | **19** |
| 8 | 28 | 36 |
| 10 | 36 | 46 |
| 12 | 47 | ≥59 |

Matching or exceeding validates the fitter. Falling short invalidates everything
downstream, because the IRIS numbers would then be measuring the optimiser.

### 3. Fit vectors and load them into IRIS

```bash
python harness/02_free_embedding.py --docs 46 --dims 768      # -> data/vectors/*.npz
python harness/06_scale_hnsw.py --artifact data/vectors/free_n46_k2_d768.npz \
    --pad 50000 --distractor hard                             # -> data/export/*.tsv

docker exec -u root iris-vector-limit sh -c "mkdir -p /opt/limit/export_d && chmod 777 /opt/limit/export_d"
docker cp data/export/. iris-vector-limit:/opt/limit/export_d/
docker cp harness/in_container/run_limit.py iris-vector-limit:/opt/limit/run_limit.py
docker exec -e LIMIT_EXPORT=/opt/limit/export_d iris-vector-limit \
    /usr/irissys/bin/irispython /opt/limit/run_limit.py \
    --tag n50046_k2_d768 --k 2,10,20 --rebuild
```

### 4. Real encoders

```bash
# free, local, 768 dims - download weights first (see Notes)
python harness/10_local_embed.py --model-dir models/bge-base-en-v1.5

# OpenAI, 1536 dims - about $0.0002 for the full 1,046 texts
export OPENAI_API_KEY=sk-...
python harness/09_openai_embed.py
```

### 5. Sparse and hybrid arms

```bash
python harness/08_bm25.py          # BM25 reference, pure Python

docker exec iris-vector-limit /usr/irissys/bin/irispython /opt/limit/run_ifind.py
docker exec -e LIMIT_VTBL=LIMITX.Doc_exact_1536 -e LIMIT_DIMS=1536 \
    -e LIMIT_QTSV=queries_real1536_n46_k2_d1536.tsv \
    iris-vector-limit /usr/irissys/bin/irispython /opt/limit/run_hybrid_w.py
```

---

## Layout

```
docker-compose.yml        dedicated instance, ports 1973 / 52774
docker/Dockerfile         IRIS 2026.1 + startup script
docker/iris.script        unexpire passwords, enable services
bring_up.sh               daemon wait, build, health wait

harness/
  01_fetch_limit.py       probe + fetch LIMIT-small from HF
  02_free_embedding.py    THE CORE TEST - free-vector fitter + paper replication
  freefit_numpy.py        hand-written Adam, so the core test needs no torch
  06_scale_hnsw.py        pad with hard distractors, re-verify ground truth
  08_bm25.py              BM25 baseline on real LIMIT text
  09_openai_embed.py      text-embedding-3-small via raw REST
  10_local_embed.py       any local HF encoder (BGE default, CLS pooling)
  90_export_for_container.py   .npz -> TSV, refuses unsolved artifacts
  03_load_iris.py         host-side DB-API loader (see Notes)
  04_evaluate.py          host-side DB-API evaluator (see Notes)

  in_container/           run with /usr/irissys/bin/irispython
    run_limit.py          build both arms, fidelity-check, measure
    run_ifind.py          iFind full-text arm
    run_hybrid.py         vector / iFind / RRF ablation
    run_hybrid_w.py       weighted RRF + cascade sweep
    probe_recovery.py     how far must we over-fetch to rescue HNSW misses?
    probe_rank.py         iFind rank-procedure syntax probe
    probe_ifind.py        iFind availability probe
    probe_tables.py       list LIMITX tables

RESULTS.md                full write-up, all runs, caveats
ARTICLE_DC.md             Developer Community article
```

---

## Notes, gotchas and honest limitations

**IRIS DDL.** A `VECTOR` column's dimension is fixed at DDL time, so there is one
table per (arm, dimension). `Distance='Cosine'` is only expressible in DDL, not
UDL, and the HNSW index does not survive a class recompile. `VECTOR_COSINE`
returns *similarity*, so top-k is `ORDER BY ... DESC`.

**No `efSearch`.** IRIS documents only `Distance`, `M` (2–100, default 16) and
`efConstruction` (> M, default 64) — all build-time. There is no documented
query-time recall knob, so every HNSW number here is at defaults and is a
*default-configuration* penalty, not a floor. The `M` × `efConstruction` sweep is
the obvious unrun experiment.

**iFind ranking** uses an auto-generated procedure,
`[package].[class]_[index]Rank`, which must be called with **`%ID`**, not the
table's own id column — they differ by an offset, and using the wrong one
silently mis-pairs scores.

**`03_load_iris.py` / `04_evaluate.py` are untested.** They are host-side
DB-API equivalents of the in-container scripts. They compile, but the environment
this was developed in could not install `intersystems-irispython` (TLS
interception), so everything was run through the container's embedded Python
instead. Use the `in_container/` scripts; these two are provided for completeness.

**LIMIT is adversarial.** It is constructed to be hard for dense retrieval and is
trivially easy for lexical matching — entity names appear verbatim in the
documents. Do not read finding #6 as "vectors are useless." On queries with
paraphrase, synonymy or clinical abbreviation the dense arm carries far more
weight and the ratios move. What this establishes is narrower: on
*recall-of-specific-facts* workloads, vector search alone is insufficient, iFind
solves it, and naive fusion of the two is worse than iFind alone.

**Run C vs Run D is not perfectly controlled.** The two padded corpora differ in
distractor *population*, not only count, since the padding is regenerated. The
direction of the scaling effect is clear; the magnitude is not tightly bounded.

**Not committed:** `data/` and `models/` are excluded — several hundred MB of
regenerable vectors plus encoder weights. Every artifact is reproducible from the
scripts above. Download BGE with:

```bash
mkdir -p models/bge-base-en-v1.5 && cd models/bge-base-en-v1.5
B=https://huggingface.co/BAAI/bge-base-en-v1.5/resolve/main
for f in config.json tokenizer.json tokenizer_config.json \
         special_tokens_map.json vocab.txt model.safetensors; do
  curl -sL -o "$f" "$B/$f"
done
```

---

## Environment this was measured on

InterSystems IRIS Community **2026.1 (Build 234U)** in Docker. Encoders:
`all-MiniLM-L6-v2` and `BAAI/bge-base-en-v1.5` locally on CPU,
`text-embedding-3-small` via API. Total API spend for the published numbers:
**$0.0002**.

## Licence

MIT — see [LICENSE](LICENSE).
