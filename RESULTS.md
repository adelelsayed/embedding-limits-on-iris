# Results — 13 December 2026

IRIS for UNIX (Ubuntu Server LTS for x86-64 Containers) **2026.1 (Build 234U)**,
community edition, container `iris-vector-limit`.

Reference: Weller, Boratko, Naim & Lee, *On the Theoretical Limitations of
Embedding-Based Retrieval*, ICLR 2026 (arXiv 2508.21038).

---

## Headline

**IRIS's exact vector search is a faithful instrument. Its HNSW index is not,
once the corpus is large enough for the graph to have to choose.**

| run | docs | dims | vectors | numpy exact | IRIS exact | IRIS HNSW | ANN penalty |
|---|---:|---:|---|---:|---:|---:|---:|
| A | 46 | 768 | fitted | 1.0000 | **1.0000** | 1.0000 | +0.0000 |
| B | 46 | 384 | all-MiniLM-L6-v2 | 0.1620 | **0.1620** | 0.1620 | +0.0000 |
| C | **20,046** | 768 | fitted + hard distractors | 1.0000 | **1.0000** | **0.8507** | **−0.1493** |
| D | **50,046** | 768 | fitted + hard distractors | 1.0000 | **1.0000** | **0.8894** | **−0.1106** |

Storage was **bit-exact in every run**: worst `|1 − cos(stored, sent)|` was
`0.000e+00`, including across all 20,046 vectors in run C.

---

## Run A — does IRIS lose anything of its own?

Free vectors optimised by gradient descent directly against LIMIT's relevance
matrix until exact cosine top-2 was 100% correct, verified in numpy, *then*
handed to IRIS. No embedding model involved — `%Embedding.Config` was confirmed
empty, so IRIS never saw text.

The vectors are provably sufficient by construction, so any shortfall is IRIS's.

**Result: 1.0000 at k = 2, 10, 20.** IRIS returns what it is given. It neither
causes nor worsens the limitation. It also cannot fix it, which no vector store
can.

Self-check first: our optimiser reproduces the paper's own critical-n (n=28
solves at d=8, matching their Table 6; n=46 solves at d=12, matching their text),
and the loss floors at 0.69315 ≈ ln 2, the theoretical minimum for two positives.

---

## Run B — where the failure actually lives

Identical database, identical 46 documents, identical 1,000 queries. One variable
changed: vectors now come from `sentence-transformers/all-MiniLM-L6-v2` over the
real LIMIT-small text.

**Recall fell from 1.0000 to 0.1620.**

Per-k, IRIS matched numpy to the digit: 0.1620 / 0.4805 / 0.6945 at k = 2 / 10 / 20.

0.1620 sits exactly where the paper predicts. Their recall@2 on this same set:

| model | dims | recall@2 |
|---|---:|---:|
| BM25 (not an embedder) | — | 97.8 |
| GTE-ModernColBERT (multi-vector) | — | 83.5 |
| Promptriever Llama3 | 4096 | 54.3 |
| GritLM | 4096 | 38.4 |
| Gemini Embedding | 3072 | 33.7 |
| E5-Mistral | 4096 | 29.5 |
| Qwen3 Embedding | 4096 | 19.0 |
| **all-MiniLM-L6-v2 (ours)** | **384** | **16.2** |

MiniLM is far smaller than any model they tested, so slightly below Qwen3 is the
right place to land. **The paper's failure reproduced on the paper's own data.**

Runs A and B together settle the question: hand IRIS vectors that encode the
answer and it returns the answer; hand it vectors from a real encoder and it
returns 16.2% — both times with zero loss of its own. **The failure is in the
encoder, not the database.**

---

## Run C — HNSW, given a corpus it cannot shortcut

Run A's 46-document result said nothing about HNSW: with 46 nodes and M typically
16–64 the proximity graph is nearly fully connected, the greedy walk reaches any
node in a hop or two, and it degenerates into exact search. HNSW cannot be wrong
until it is forced to prune.

So: keep the 46 solved gold vectors, pad to **20,046** documents with distractors
*interpolated between pairs of gold vectors and renormalised*, so they sit inside
the region the queries search rather than far away on the sphere. Then re-verify
in numpy that exact cosine top-2 is **still 1.000000** — if a distractor displaced
a gold document the task itself would have changed, and the index would be blamed
for the corpus's failure. Ground truth survived on the first attempt.

| k | numpy exact | IRIS exact | IRIS HNSW | penalty | ms/query |
|---:|---:|---:|---:|---:|---:|
| 2 | 1.0000 | 1.0000 | 0.8507 | −0.1493 | 31.15 |
| 10 | 1.0000 | 1.0000 | 0.8507 | −0.1493 | 30.99 |
| 20 | 1.0000 | 1.0000 | 0.8507 | −0.1493 | 32.47 |

Insert 36.7s per arm; HNSW build 45.0s.

**IRIS exact stayed at 1.0000 across a 20k brute-force scan.** The index lost
~15 points of recall on vectors that provably encode the answer.

### Why recall is identical at k = 2, 10 and 20

Verified rather than assumed:

* HNSW returns the full k rows at every k tested (2, 10, 20, 50) — no truncation
  artifact.
* **88 of the first 300 queries (29%) lose a gold document at k=2.** Each loses
  exactly one of two, which reconciles arithmetically: 600 gold slots, 88 missing
  → 0.853, matching the measured 0.8507.
* **Over-fetching does rescue them — but only at k ≈ 500.** Sampled failing
  queries recover the missing document at k=500 and k=2000, and *not* at k=20 or
  k=100.

So the flat 0.8507 is not an unreachable region, as first hypothesised. **That
hypothesis was wrong.** The missed documents are reachable, but sit roughly 500
positions deep in a 20,046-document corpus — about **2.5% of the corpus, and 25×
beyond any k you would use in production.**

This is the practically important part, because over-fetch-then-rerank is the
standard mitigation and it assumes a modest multiple of k suffices. Here it does
not: recovering those documents means retrieving 500 candidates to find 2.

*Caution on one pattern: every sampled failure had gold `[0, X]`. That is an
ordering artifact, not a pathology of document 0 — `itertools.combinations`
emits all 45 pairs containing document 0 first, so the first 300 queries are
heavily weighted toward low indices. Do not read significance into it.*

---


## Run D — does the HNSW penalty grow with corpus size?

Run C's −0.1493 was a single point. Run D repeats Run C's design at 2.5× the
padding to get a slope: 46 gold docs (ids 0–45) carrying all C(46,2)=1,035
pairs, plus 50,000 hard distractors interpolated between gold pairs and
renormalised. The padding guard passed on the first attempt at noise margin
0.050 — **numpy exact recall@2 = 1.000000 after padding** — so the ground
truth is still exactly representable and any recall IRIS loses is IRIS's.

Real LIMIT-full text was deliberately NOT used here. It would need a 768-dim
encoder, and exact recall would then already sit near 20% before HNSW ran,
confounding encoder failure with index failure in one number. Holding the
vectors fitted pins exact recall at 1.0 and isolates the approximation.

| k | numpy exact | IRIS exact | IRIS HNSW | penalty | ms/query |
|---:|---:|---:|---:|---:|---:|
| 2 | 1.0000 | 1.0000 | 0.8894 | −0.1106 | 33.36 |
| 10 | 1.0000 | 1.0000 | 0.8894 | −0.1106 | 33.88 |
| 20 | 1.0000 | 1.0000 | 0.8894 | −0.1106 | 34.42 |

Timings: insert 35.7s (exact arm) / 34.6s (ann arm); HNSW build **51.6s** for
50,046 vectors, against 45.0s for 20,046 — clearly sublinear. Storage was
again **bit-exact**: worst |1 − cos| = 0.000e+00 over all 50,046 vectors.

### The penalty shrank, but the rescue cost grew

| | docs | IRIS HNSW@2 | penalty | queries losing a gold doc | over-fetch to recover | as % of corpus |
|---|---:|---:|---:|---:|---:|---:|
| Run C | 20,046 | 0.8507 | −0.1493 | 29% | ~500 | 2.5% |
| Run D | 50,046 | 0.8894 | **−0.1106** | 22.1% (229/1035) | up to 2,000 | **4.0%** |

Two findings that point in opposite directions:

1. **The penalty did not grow with scale — it fell**, by 26% relative, as the
   corpus grew 2.5×. More nodes appear to give the proximity graph better
   connectivity, so the greedy walk has more routes to the gold neighbourhood.
2. **The stragglers got harder to rescue.** Recovery needed ~500 rows at
   20,046 docs and up to 2,000 at 50,046 — worse in absolute terms and worse
   as a fraction of the corpus (2.5% → 4.0%).

So fewer queries fail, but the ones that still fail are buried deeper.

Caveat on the comparison: the two runs differ in distractor *population*, not
only count — the padding is regenerated, so the geometry around the gold pairs
is not held fixed. The direction of the measured effect is clear, but this is
not a perfectly controlled scaling experiment.

### No doc-0 pathology

The recovery probe was first run on the first 300 queries and every sampled
failure had gold `[0, X]`. That was a sampling artifact:
`itertools.combinations` emits all 45 pairs containing doc 0 before any other
pair. Re-run over all 1,035 queries with random sampling, failures are spread
evenly — **44 of the 46 gold docs are missed by HNSW at some point**, the
most-missed being doc 3 and doc 17 at 12 occurrences each. The full-query-set
miss rate (22.1%) also closely matches the first-300 rate (21.3%), so the
position bias did not distort the rate, only the identity of the examples.

Unbiased over-fetch ladder, 10 randomly sampled failures:

```
  qid  gold              2     10     20     50    100    200    500   1000   2000
   48  [1, 5]           1      1      1      1      1      1      1      1      2   @2000
  312  [7, 26]          1      1      1      1      2      2      2      2      2   @100
  464  [11, 36]         1      1      1      1      1      2      2      2      2   @200
  488  [12, 27]         1      1      1      1      1      1      1      2      2   @1000
  504  [12, 43]         1      1      1      1      1      1      1      2      2   @1000
  586  [15, 32]         1      1      1      1      1      2      2      2      2   @200
  599  [15, 45]         1      1      1      1      1      1      1      2      2   @1000
  867  [27, 31]         1      1      1      1      1      1      1      1      2   @2000
  986  [35, 42]         1      1      1      1      1      1      2      2      2   @500
 1028  [41, 45]         1      1      1      1      1      1      1      1      2   @2000
```

All recovered within k=5,000; none are unreachable.

## Run E — sparse retrieval on the same data: BM25 and IRIS iFind

The decisive test for "does IRIS need BM25". Same 46 docs, same 1,000 real
queries, same qrels, same recall@k definition as Run B — only the retrieval
method changes.

| method | where it runs | recall@2 | recall@5 | ms/query |
|---|---|---:|---:|---:|
| all-MiniLM-L6-v2, 384d, exact | IRIS `VECTOR_COSINE` | **0.1620** | — | 33 |
| BM25 (k1=1.2, b=0.75) | local python | **0.9915** | 1.0000 | — |
| **iFind Analytic** | **IRIS native** | **0.9895** | 0.9990 | **0.41** |
| BM25 as published by Weller et al. | — | 0.978 | — | — |

My BM25 reproduces the paper's sparse baseline (0.9915 vs their 0.978; small
gap attributable to tokeniser and IDF-smoothing variant).

**IRIS's own full-text search matches it.** `%iFind.Index.Analytic` created
cleanly via DDL and scored 0.9895 at recall@2 — 6.1x the dense arm, at 80x
lower latency.

Two honest caveats on the iFind number:

1. `%iFind.Rank(bodyft)` did not resolve as a selectable field through
   `iris.sql.exec` ("Field 'BODYFT' not found"), so this ran **match-only**,
   not rank-ordered. On 46 docs an entity term like "Joshua Trees" matches
   essentially only the gold documents, so the match set *is* the answer set
   and ranking is not exercised. At 50k docs with term overlap, ranking would
   matter and this number would not transfer unchanged.
2. The query was reduced to its entity ("Who likes Joshua Trees?" ->
   "Joshua Trees"). That is a fair sparse-retrieval setup but it is a
   preprocessing choice, not something IRIS did.

### What this settles

IRIS's exact vector search scores **0.1620** on real embeddings — identical to
numpy to four decimals. So a *theoretically perfect* vector index inside IRIS
would still score 0.1620. The failure is not reachable by improving the index.

| layer | measurement | verdict |
|---|---|---|
| storage fidelity | worst \|1-cos\| = 0.000e+00 over 50,046 vectors | exact |
| exact search | equals numpy in every run | faithful |
| HNSW index | -0.1106 to -0.1493 recall@2 | the approximation trade-off, tunable via M / efConstruction |
| single-vector dense retrieval | 0.1620 vs 0.9915 | structural ceiling, independent of the database |

Conclusion: a better vector index would not change LIMIT-style retrieval,
because exact search already returns everything the vectors encode. What this
workload needs is a lexical arm, and IRIS ships one (`VECTOR_COSINE` alongside
iFind). Fusion over the two is the remaining build step — see Run F for how the
weights should be set.

## Run F — the hybrid ablation, all inside IRIS

Vector and iFind arms fused with Reciprocal Rank Fusion,
`score(d) = sum_arms w / (C + rank)`, ranks 1-based. RRF needs no score
calibration between arms, which matters because cosine similarity and iFind
relevance are not on a comparable scale. Same 46 docs, 1,000 real queries,
same qrels, same recall definition as Runs B and E.

First, Run E's caveat is now resolved. The rank procedure is
`LIMITX.DocText_bodyftRank(%ID, '<term>')` — note **`%ID`, not `DocId`**; they
differ by an offset here and using `DocId` silently mis-pairs scores. With
real ranking, iFind scores **0.9895** at recall@2, identical to match-only.
The earlier number was not an artifact of skipping ranking.

| arm | r@2 | r@5 | r@10 |
|---|---:|---:|---:|
| vector only (MiniLM 384d, exact) | 0.1620 | 0.3100 | 0.4805 |
| iFind only (Analytic, ranked) | **0.9895** | 0.9990 | 0.9990 |
| RRF hybrid, equal weight, depth 46 | 0.9865 | 0.9995 | 0.9995 |

### Equal-weight RRF makes things worse, not better

| fusion | r@2 | vs iFind alone |
|---|---:|---:|
| RRF 1:1 | 0.9865 | **−0.0030** |
| RRF 1:2 | 0.9865 | −0.0030 |
| RRF 1:5 | 0.9870 | −0.0025 |
| RRF 1:10 | 0.9880 | −0.0015 |
| RRF 1:50 | 0.9900 | +0.0005 |
| cascade (iFind first, vector fills) | **0.9900** | **+0.0005** |

Depth ablation makes the dilution starker still — shallow fusion is far worse:

| RRF depth per arm | r@2 |
|---:|---:|
| 5 | 0.5680 |
| 10 | 0.6290 |
| 20 | 0.7445 |
| 46 | 0.9865 |

**Plain RRF treats both arms as equally credible.** When one arm sits at 0.16
and the other at 0.99, the weaker arm's top-ranked candidate earns the same
`1/(C+1)` as the strong arm's correct hit, so fusing drags the good arm down.
Only at a 1:50 weighting does the hybrid stop losing — and the +0.0005 it then
gains is literally **one query in a thousand**: iFind returned fewer than 2
candidates on exactly 1 of 1,000 queries, and that is the only place the
vector arm has anything to contribute.

### What this does and does not license

- Hybrid vs **vector-only**: +0.8245 recall@2. Enormous.
- Hybrid vs **sparse-only**: +0.0005. Nil.
- Naive equal-weight RRF vs sparse-only: **−0.0030**. Negative.

On LIMIT-style retrieval the right architecture is **sparse-first with vector
as fallback**, not balanced fusion. "Add a hybrid" is not automatically an
improvement, and shipping a 50/50 RRF would make this workload slightly worse
than keyword search alone.

**Important limit on generalising this.** LIMIT is adversarial for dense
retrieval and trivially easy for lexical matching — entity names appear
verbatim in the documents, so term matching is near-exact. On queries with
paraphrase, synonymy or clinical abbreviation, the vector arm would carry far
more weight and these ratios would move. This ablation bounds what hybrid buys
*on this dataset*; it is not a general ranking of dense versus sparse.

## Run G — three encoders, same ablation

Run B used all-MiniLM-L6-v2 (384d, 22M params), which invited the fair
objection that the dense arm was handicapped by a tiny model. Two stronger
encoders were added: a mainstream commercial one and a strong open one.

| encoder | dims | params | source | numpy / IRIS exact r@2 |
|---|---:|---:|---|---:|
| all-MiniLM-L6-v2 | 384 | 22M | local (Run B) | 0.1620 |
| **BAAI/bge-base-en-v1.5** | **768** | 109M | local, free | **0.1715** |
| **OpenAI text-embedding-3-small** | **1536** | — | API, $0.0002 | **0.2510** |

Against the paper's own numbers on LIMIT-small, all three land inside the band
their 1024–4096-dim models occupy (Qwen3 19.0, Snowflake Arctic L 19.4,
E5-Mistral 29.5, Gemini 33.7). A production 1536-dim commercial encoder scores
**25.1%**. Scaling the encoder does not rescue this workload — which is
precisely the paper's claim, now confirmed on a model they did not test.

BGE was given its trained retrieval prefix
("Represent this sentence for searching relevant passages: ") and CLS pooling
rather than mean pooling. Both choices favour BGE; omitting them would have
understated the dense arm and biased the ablation toward its own conclusion.

### IRIS fidelity held at every dimension

| dims | ground truth | IRIS exact | IRIS HNSW | penalty | worst \|1-cos\| |
|---:|---:|---:|---:|---:|---:|
| 384 | 0.1620 | 0.1620 | 0.1620 | +0.0000 | 0.000e+00 |
| 768 (BGE) | 0.1715 | 0.1715 | 0.1715 | +0.0000 | 0.000e+00 |
| 1536 (OpenAI) | 0.2510 | 0.2510 | 0.2510 | +0.0000 | 0.000e+00 |

At 46 documents HNSW costs nothing — the graph is small enough that the greedy
walk reaches everything. The penalty only appears at scale (Runs C and D).

### The hybrid conclusion is encoder-independent

| fusion | MiniLM 384 | BGE 768 | OpenAI 1536 |
|---|---:|---:|---:|
| vector only | 0.1620 | 0.1715 | 0.2510 |
| iFind only | 0.9895 | 0.9895 | 0.9895 |
| RRF 1:1 | 0.9865 | 0.9885 | 0.9875 |
| RRF 1:50 | 0.9900 | 0.9895 | 0.9895 |
| cascade (iFind first) | 0.9900 | 0.9895 | 0.9895 |
| **best hybrid vs iFind alone** | **+0.0005** | **+0.0000** | **+0.0000** |

Equal-weight RRF loses to iFind alone on **all three** encoders (−0.0030,
−0.0010, −0.0020). The best achievable hybrid gains nothing: with the two
stronger encoders it gains *exactly zero*. Tripling the dense arm's standalone
recall (0.1620 -> 0.2510) changed the hybrid's ceiling not at all, because
iFind already returns both gold documents for 999 of 1,000 queries and there
is nothing left for the dense arm to contribute.

This is the strongest form of the Run F finding: on LIMIT-style retrieval,
adding vector search to working keyword search is not merely unhelpful, it is
unhelpful *regardless of how good the embedding model is*.

Note: loading BGE at 768 dims reused the `LIMITX.Doc_exact_768` /
`Doc_ann_768` table names and therefore replaced Run D's 50,046-row tables.
Run D's measurements are recorded above; re-probing it would require reloading
from `data/export/docs_n50046_k2_d768.tsv`.

## What the IRIS documentation says — and does not say

Checked against "Using Vector Search"
(docs.intersystems.com, `KEY=GSQL_vecsearch`, content dated 10 Dec 2026).

**Absent from the page entirely:** hybrid dense+sparse retrieval, reciprocal
rank fusion or any method of merging two ranked result lists, and *any mention
of iFind, BM25, or keyword/lexical search*. There is no guidance pointing a
user who needs LIMIT-style recall toward the sparse tool IRIS already ships.

The word "hybrid" appears exactly once, and in a different sense:
"converting a SQL database transparently into a hybrid vector database" —
i.e. vectors stored alongside relational data, **not** hybrid retrieval. That
is a live source of confusion: a reader can come away believing IRIS offers
hybrid search when the page means hybrid *storage*.

**On approximation accuracy**, the page states:

> "This performance benefit outweighs the small loss in precision due to
> approximation."

Our measurement puts that loss at **−0.1106 to −0.1493 recall@2** on a corpus
where the answer is exactly representable, with the stragglers needing up to
4% of the corpus over-fetched to recover. Whether that is "small" is a product
judgement, but the number is now measured rather than asserted, and no recall
figures or recall-tuning guidance appear anywhere on the page.

**Useful constraints the page does document:** an ANN index "is only used in
queries that include a TOP clause, an ORDER BY ... DESC clause, and a vector
distance function" (our queries satisfy all three); the optimizer "may decide
that the most efficient query plan does not use the vector index"; and with
Cosine, all-zero vectors are silently omitted from the index.

On the optimizer caveat: our ANN arm returned *different* results from the
exact arm (0.8894 vs 1.0000), which is itself proof the index was used — an
ignored index would have reproduced the exact arm exactly.

### A fix for the iFind ranking failure

`%iFind.Rank(bodyft)` failed in Run E. Per the iFind documentation the rank
procedure is auto-generated as `[package].[class]_[index]Rank`, so the correct
reference here would be `LIMITX.DocText_bodyftRank(...)`. Run E's match-only
caveat is therefore fixable, not a hard limit.

## IRIS-specific observations worth recording

* `%Embedding.Config` exists in 2026.1 but was **empty** — the auto-embedding
  feature ships, no model is registered by default.
* **The embedded Python SQL interface will not marshal a `VECTOR` column out**:
  `SELECT Embedding ...` raises `<OBJECT DISPATCH> ... Invalid argument type`.
  Fidelity had to be checked with `VECTOR_COSINE(stored, sent) = 1.0` instead,
  which is a better check anyway since it stays inside IRIS's own arithmetic.
* **Binding two parameters through `iris.sql.exec` returned zero rows** where one
  parameter worked. The DocId had to be inlined.
* `%Service_CallIn` is **disabled by default** in the container; embedded Python
  fails with `IRIS_ACCESSDENIED (-15)` until it is enabled.
* A named volume for durable %SYS mounts **root-owned**, so `irisowner` cannot
  create `/durable/irissys` and IRIS dies on boot with `Cannot create target`.
* The DB-API wheel ships inside the image at
  `/usr/irissys/dev/python/intersystems_irispython-5.3.1-...whl` — useful where
  PyPI is unreachable.
* `iris qlist` output is `^`-separated, so a healthcheck grepping for
  `'IRIS,.*,running'` never matches.

---

## What is still open

* **HNSW tuning was not explored.** The DDL used was bare
  `AS HNSW(Distance='Cosine')`, so the penalty measured is the
  *default-configuration* penalty, not a floor.

  Correction, from the IRIS docs (checked 13 Dec 2026): **IRIS exposes no
  `efSearch`.** The documented `CREATE INDEX ... AS HNSW(...)` parameters are
  only `Distance` (required; `Cosine` or `DotProduct`), `M` (2–100, default
  **16**) and `efConstruction` (must exceed `M`, default **64**). Both are
  *build-time*; there is no documented query-time recall/latency knob. Earlier
  notes in this file and in session discussion referred to an "efSearch sweep":
  that experiment is not available in IRIS. The real sweep is `M` ×
  `efConstruction`, and it requires rebuilding the index per setting.

  The docs also name the default search algorithm as **ACORN-1**
  (arXiv 2403.04871), not textbook HNSW.
* **Corpus size was 20,046, not LIMIT's full 50,000.** The penalty's growth curve
  against n is unmeasured; one point is not a trend.
* Only one real encoder was tested. The paper's dimension ablation (MRL
  truncations from 32 up) was not reproduced.
* The distractors are synthetic. Real LIMIT-full distractors are natural text and
  may stress the graph differently.
