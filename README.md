# Reproducing the Embedding-Retrieval Limits Paper on InterSystems IRIS

An implementation of *On the Theoretical Limitations of Embedding-Based Retrieval*
(Weller, Boratko, Naim & Lee, ICLR 2026 —
[arXiv 2508.21038](https://arxiv.org/abs/2508.21038) ·
[code](https://github.com/google-deepmind/limit)) on InterSystems IRIS vector search.

The paper shows that some retrieval tasks are beyond *any* single-vector embedding
model, at any dimension — a property of embeddings, not of any particular database.
This repository reproduces that result, measures how IRIS behaves under the same
construction, and extends the work into one case the authors explicitly leave for
future work: **approximate (HNSW) search**, for which the paper gives no bound.

Everything runs in a dedicated IRIS 2026.1 container on non-default ports. Full
write-up in **[RESULTS.md](RESULTS.md)**; a Developer Community article is
**[ARTICLE_DC.md](ARTICLE_DC.md)**.

---

## What was measured

| # | result |
|---|---|
| 1 | **IRIS exact vector search reproduces brute-force numpy to four decimals** — at 384, 768 and 1536 dimensions, and from 46 to 50,046 documents. Worst vector round-trip \|1 − cos\| = **0.000e+00**. |
| 2 | **The HNSW recall/speed trade-off, quantified:** −0.1106 to −0.1493 recall@2 on a corpus built so the answer is provably representable. This is the case the paper leaves open, so these are new numbers rather than a replication. |
| 3 | **The trade-off improves with corpus size** — −0.1493 at 20k documents, −0.1106 at 50k — while the over-fetch needed to recover the remaining misses grows from ~2.5% to ~4.0% of the corpus. |
| 4 | **Encoder scale does not change the outcome on this dataset:** MiniLM-384d 16.2%, BGE-768d 17.2%, OpenAI `text-embedding-3-small`-1536d 25.1% recall@2 on 46 documents — consistent with the 19–54% the paper reports for 1024–4096d models. |
| 5 | **IRIS's iFind full-text index scores 98.95%** on the same data at ~0.4 ms/query, matching BM25 (99.15% reproduced here; 97.8% published). The platform already ships the complement that this workload needs. |
| 6 | **Rank fusion needs weighting, not just fusion:** equal-weight RRF scored slightly *below* iFind alone on all three encoders. Weighted or cascaded fusion recovers it. |

Result 1 is what licenses the rest. Because exact search is faithful, every number
measured afterwards is attributable to the embedding model or to the approximation
strategy, and can be reasoned about separately from the database.

Result 2 is worth reading in context: trading recall for speed is what approximate
nearest-neighbour indexing *is*. LIMIT is a deliberately adversarial corpus, so
these figures are near the hard end of the range rather than typical. Published
here because the paper's analysis stops at exact search, and this is a data point
where there was none.

---

## How the experiment isolates each layer

"How does IRIS behave under the paper's construction?" is two questions wearing one
coat, and conflating them produces a meaningless answer:

1. **Can a `d`-dimensional vector encode the answer at all?** Pure geometry. The
   paper proves it cannot, past a point that depends on the *relevance pattern*.
   Every single-vector store inherits this identically — IRIS, pgvector, FAISS,
   Pinecone.
2. **Given vectors that *do* encode the answer, does the database return it?** This
   is the part that is about IRIS.

Loading an off-the-shelf encoder into any database answers **neither**, because a
failure could always be the model's.

**So the core arm uses no language model at all.** It optimises *free vectors* by
gradient descent directly against the LIMIT relevance matrix until exact cosine
top-k is 100% correct, verifies that in numpy, and only then loads them into IRIS.
The vectors are then provably sufficient by construction, which makes the database's
contribution measurable on its own.

Three arms, side by side:

| arm | what it is | what it isolates |
|---|---|---|
| **numpy exact** | brute force in Python | ground truth |
| **IRIS exact** | `VECTOR_COSINE`, no index | IRIS arithmetic and fidelity |
| **IRIS HNSW** | same query, `AS HNSW(Distance='Cosine')` | the approximation trade-off |

---

## Reproducing it

### 1. Bring up the container

```bash
./bring_up.sh          # waits for Docker, builds, waits for health
# or:
docker compose up -d --build
```

Ports are deliberately non-default — **1973** (superserver) and **52774** (web) —
so this cannot collide with an existing IRIS instance.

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

Matching or exceeding validates the fitter. Falling short would invalidate
everything downstream, because the IRIS numbers would then be measuring the
optimiser instead.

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

### 5. Full-text and fusion arms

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
    probe_recovery.py     how far must we over-fetch to recover HNSW misses?
    probe_rank.py         iFind rank-procedure syntax probe
    probe_ifind.py        iFind availability probe
    probe_tables.py       list LIMITX tables

RESULTS.md                full write-up, all runs, caveats
ARTICLE_DC.md             Developer Community article
results/                  raw result files with an index
```

---

## Notes for anyone reproducing this

**IRIS vector DDL.** A `VECTOR` column's dimension is fixed at DDL time, so there is
one table per (arm, dimension). `Distance='Cosine'` is expressible in DDL rather than
UDL, and the HNSW index is rebuilt rather than carried through a class recompile.
`VECTOR_COSINE` returns *similarity*, so top-k is `ORDER BY ... DESC`.

**HNSW tuning surface.** IRIS exposes `Distance`, `M` (2–100, default 16) and
`efConstruction` (> M, default 64), all set at index-build time. Every HNSW figure
here is at defaults, so they describe the default configuration rather than the best
achievable; an `M` × `efConstruction` sweep is the natural next experiment and is
not yet run. The documented default search algorithm is ACORN-1
([arXiv 2403.04871](https://arxiv.org/abs/2403.04871)), which is designed for
combined vector-and-predicate search — relevant if your queries filter before
ranking, as patient-scoped or tenant-scoped retrieval does.

**iFind ranking** uses an auto-generated procedure,
`[package].[class]_[index]Rank`, called with **`%ID`** rather than the table's own
id column — they differ by an offset, so pairing scores with the wrong one gives
silently wrong results. This cost some time and is worth knowing:

```sql
SELECT TOP 2 DocId, LIMITX.DocText_bodyftRank(%ID, 'Joshua Trees') AS r
FROM LIMITX.DocText
WHERE %ID %FIND search_index(bodyft, 'Joshua Trees')
ORDER BY r DESC
```

**`03_load_iris.py` / `04_evaluate.py` are untested.** They are host-side DB-API
equivalents of the in-container scripts. They compile, but the environment this was
developed in could not install `intersystems-irispython` (TLS interception), so
everything was run through the container's embedded Python instead. Use the
`in_container/` scripts; these two are included for completeness.

**LIMIT is deliberately adversarial.** It is constructed to be maximally hard for
dense retrieval and is close to trivial for lexical matching — entity names appear
verbatim in the documents. So result 6 should not be read as a general statement
about fusion. On queries involving paraphrase, synonymy or clinical abbreviation,
the dense arm carries much more weight and these ratios move substantially. What
this establishes is narrower: on *recall-of-specific-facts* workloads, a full-text
index contributes most of the accuracy, and fusion weights should reflect that.

**The 20k vs 50k comparison is not perfectly controlled.** The two padded corpora
differ in distractor *population*, not only count, because the padding is
regenerated. The direction of the scaling effect is clear; the magnitude is not
tightly bounded.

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

## Related community work

[`intersystems-community/iris-vector-rag`](https://github.com/intersystems-community/iris-vector-rag)
already implements the mitigations this paper points to — BM25, cross-encoder
reranking, ColBERT with in-database MaxSim and PLAID, multi-query RRF, and iFind
integration. It predates the paper (created June 2025) and is a good starting point
for anyone building retrieval on IRIS rather than measuring it. Its fusion accepts
explicit `fusion_weights`, which is the knob result 6 suggests reaching for when one
arm is much stronger than the other on a given workload.

---

## Environment

InterSystems IRIS Community **2026.1 (Build 234U)** in Docker. Encoders:
`all-MiniLM-L6-v2` and `BAAI/bge-base-en-v1.5` locally on CPU,
`text-embedding-3-small` via API. Total API spend for the published numbers:
**$0.0002**.

## Licence

MIT — see [LICENSE](LICENSE).
