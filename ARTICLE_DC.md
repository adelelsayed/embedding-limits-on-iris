# Reproducing an ICLR 2026 Retrieval-Limits Paper on InterSystems IRIS

An ICLR 2026 paper proves that some retrieval tasks are beyond *any* single-vector embedding
model, at any dimension you can afford. I implemented its experiment on IRIS vector search:
first reproducing the authors' own results, then measuring how IRIS behaves under the same
construction, then extending the work into one case the paper leaves for future study. Two of
the results surprised me — and the practical answer turns out to be something IRIS already
ships.

<!--break-->

---

## 1. The claim, and why it is not hand-waving

*On the Theoretical Limitations of Embedding-Based Retrieval* [[1]](#ref1) makes a structural
argument. Take a query-document relevance matrix **A** — rows are queries, columns documents,
a 1 means relevant. Ask whether some set of *d*-dimensional query and document vectors can
score every relevant document above every irrelevant one, for every row. The answer is
governed by the matrix's **row-wise order-preserving rank**, sandwiched between sign-rank and
real/global rank:

```
rank_±(2A-J) - 1  ≤  rank_rop(A) = rank_rt(A)  ≤  rank_gt(A)  ≤  rank_±(2A-J)
```

The practical form is a margin bound. If every *k*-subset of *n* documents must be realised
with margin γ, then `C(n,k) ≤ (1 + 1/γ)^d`, so

```
d  ≥  log C(n,k) / log(1 + 1/γ)
```

This is not a statement about model quality. For certain relevance patterns, no training run,
architecture or dataset produces a *d*-dimensional single-vector embedding that ranks
correctly — the geometry cannot hold the answer. Crucially, this is a property of **embeddings
themselves**. Every single-vector store inherits it identically: IRIS, pgvector, FAISS,
Pinecone.

To make it concrete the authors built **LIMIT**: 50,000 documents of the form *"Geneva Durben
likes Quokkas, River Otters, Tapirs…"* and 1,000 queries of the form *"Who likes Joshua
Trees?"*, each with exactly 2 relevant documents. The queries saturate all C(46,2) = 1,035
pairs over a 46-document relevant core. It is deliberately adversarial, and it works:
state-of-the-art embedders score **19–54% recall@2** on 46 documents, while BM25 scores
**97.8%**.

---

## 2. First: is my implementation trustworthy?

Before measuring anything about IRIS I had to reproduce the paper's own result, or any IRIS
number would be measuring my optimiser rather than the database.

The paper reports a *critical n* per dimension — the largest corpus whose every 2-subset can be
realised by **free embeddings**, vectors optimised directly with no text encoder at all. That is
the best case any embedding model could hope for. Their Table 6 gives d=4 → 10, d=6 → 19,
d=8 → 28, d=10 → 36, d=12 → 47.

My first attempt was wrong, in an instructive way. I used `logsumexp` over the positive set,
which is dominated by the single best positive: one gold document ranked first drives the loss
to ~0 even when the second sits at rank 46. **Loss read 0.0000 while recall was 0.65.** The fix
is to average over positives, after which the loss floors at exactly ln 2 ≈ 0.693 for k=2 — the
signature of two positives sharing probability mass.

DeepMind released their reference implementation [[2]](#ref2), which confirms the corrected
form:

```python
logits = jnp.dot(q_embeds, d_embeds.T) / temperature
log_probs = jax.nn.log_softmax(logits, axis=1)
return -jnp.sum(log_probs * mask) / jnp.maximum(jnp.sum(mask), 1.0)
```

With their loss, temperature (0.1), optimiser (Adam, lr 0.01), patience (1,000) and
*max-accuracy-observed* success criterion:

| d | paper's n | mine | |
|---:|---:|---:|---|
| 4 | 10 | **10** | exact |
| 6 | 19 | **19** | exact |
| 8 | 28 | 36 | +8 |
| 10 | 36 | 46 | +10 |
| 12 | 47 | ≥59 | ceiling |

**One note for anyone reproducing this.** Their search over *n* is galloping-then-binary, which
assumes success is monotone in *n*. It is not. At d=4 my runs solve n ∈ {4,5,6,7,**9**,10} and
fail at n=8. A binary search brackets [7, 11], tests the midpoint 8, sees it fail, collapses the
upper half, and reports **7** — never evaluating 9 or 10. Free-embedding fitting is a non-convex
optimisation whose success depends on how the random initialisation meets that particular qrel
geometry, so adding a document can make the fit *easier*. I replaced the bisection with an
exhaustive scan.

---

## 3. A detour that saves effort: 768 dimensions is not the binding constraint

The natural first question is whether IRIS's typical 768-dimensional vectors are "enough". The
free-embedding threshold extrapolates to roughly **1.7 million documents** at d=768. Testing
that bound directly would require all C(n,2) pairs realised as queries:

| | LIMIT provides | a true d=768 test needs |
|---|---:|---:|
| documents | 50,000 | ~1,709,800 |
| queries | 1,000 | 1,461,707,037,549 |

The documents are the easy part — 1.7M × 768 × float64 is 10.5 GB, which IRIS would hold without
complaint. The **1.5 trillion queries** are not. And the theorem is vacuous up there anyway: at
d=768 and γ=0.1 it permits n up to about e⁹²¹.

So the dimension bound is untestable at 768 by any dataset, and it is not what binds in practice.
Free embeddings at 768 dimensions could separate 1.7M documents; real encoders struggle at 46.
**That gap — roughly 37,000× — is the actual finding**, and it lives in the text-to-vector map.
Which leaves two things that *are* measurable: the encoder, and the approximate index.

A useful corollary if you are designing retrieval: because the bound depends on *n per ranking
problem*, filtering before ranking collapses it. A patient-scoped or tenant-scoped query over
500 documents retrieving 5 needs d ≥ 11. At 768 you have roughly 70× headroom.

---

## 4. Does IRIS reproduce the geometry faithfully?

I built a dedicated IRIS 2026.1 container with two arms per experiment: one table with no index
(forcing brute-force `VECTOR_COSINE`) and one with `AS HNSW(Distance='Cosine')`.

The first test uses the *fitted* vectors from §2 — vectors that provably rank LIMIT perfectly.
Any shortfall would mean information present in the geometry was not making it back out.

| vectors | docs | dims | numpy exact | **IRIS exact** | IRIS HNSW |
|---|---:|---:|---:|---:|---:|
| fitted | 46 | 768 | 1.0000 | **1.0000** | 1.0000 |

Storage fidelity was checked by storing each vector, then asking IRIS for the cosine of the
stored vector against the one sent — arithmetic performed entirely inside the database:

> worst \|1 − cos\| = **0.000e+00**, across all 50,046 vectors in the largest run.

Bit-exact. `%Embedding.Config` holds zero rows, confirming no embedding model was involved
anywhere — these are vectors computed externally and inserted.

This result is what makes the rest of the study possible. Because exact search is faithful, every
number measured afterwards is attributable to the embedding model or to the approximation
strategy, and the two can be reasoned about separately from the database.

---

## 5. Three real encoders, including one you might be paying for

Running the same 46 documents and 1,000 real LIMIT queries through actual embedding models:

| encoder | dims | params | IRIS exact recall@2 |
|---|---:|---:|---:|
| all-MiniLM-L6-v2 | 384 | 22M | 0.1620 |
| BAAI/bge-base-en-v1.5 | 768 | 109M | 0.1715 |
| **OpenAI text-embedding-3-small** | **1536** | — | **0.2510** |

The paper's own models on the same data, for comparison: Qwen3 Embedding (4096d) 19.0,
Snowflake Arctic L (1024d) 19.4, E5-Mistral (4096d) 29.5, Gemini Embedding (3072d) 33.7.

All three land inside that band — which is the point. A mainstream commercial 1536-dimensional
encoder reaches **25.1%** on 46 documents. Going from 384 to 1536 dimensions and from 22M to a
commercial-scale model gained 9 points. This is the paper's thesis holding on a model the
authors did not test: the ceiling here is structural, not a question of picking a better
embedder.

BGE was given its trained retrieval prefix and CLS pooling rather than mean pooling. Both
choices favour BGE; omitting them would have understated the dense arm and biased the
comparison toward its own conclusion.

In every case **IRIS exact recall equalled numpy's to four decimals.** The database reproduces
the encoder's behaviour precisely. Which also means a theoretically perfect vector index would
still score 0.2510 here — this particular ceiling is not reachable from inside the index, and
that is useful to know before spending effort there.

---

## 6. Quantifying the case the paper leaves open: HNSW

The paper's stated limitation #2 is that it provides **no bound for the approximate-search
case**. Every figure it reports is exact search. Production systems generally use HNSW. So this
is the gap worth filling, and it needs a corpus where the answer is provably representable —
otherwise encoder effects and index effects are inseparable.

I padded the fitted 46 gold documents with *hard* distractors (interpolated between gold pairs,
renormalised), re-verifying after padding that exact recall was still exactly 1.000000.

| docs | numpy | IRIS exact | **IRIS HNSW** | difference | HNSW build |
|---:|---:|---:|---:|---:|---:|
| 20,046 | 1.0000 | 1.0000 | **0.8507** | **−0.1493** | 45.0s |
| 50,046 | 1.0000 | 1.0000 | **0.8894** | **−0.1106** | 51.6s |

Context first: **trading some recall for a large speed gain is precisely what approximate
nearest-neighbour indexing is for.** A graph walk that visited every node would not be
approximate. So these are not defects — they are the trade-off, measured on a corpus chosen to
be near the hard end of the range. The paper's analysis stops at exact search, so as far as I
can tell there was no published figure here at all.

**The first surprise: the trade-off improved as the corpus grew.** I expected the opposite.
2.5× the documents and recall went *up* — more nodes evidently give the proximity graph better
connectivity, so the greedy walk has more routes into the gold neighbourhood. Index build time
is clearly sublinear too.

The remaining misses, though, sit deeper:

| | queries losing a gold doc | over-fetch to recover | as % of corpus |
|---|---:|---:|---:|
| 20,046 docs | 29% | ~500 rows | 2.5% |
| 50,046 docs | 22.1% | up to 2,000 rows | **4.0%** |

Fewer queries are affected, but those that are need a deeper candidate pool. If you run a
reranker behind vector search, that is the number to size it from.

Three things worth knowing if you tune this:

- **The tuning surface is build-time.** `CREATE INDEX ... AS HNSW(...)` takes `Distance`,
  `M` (2–100, default 16) and `efConstruction` (> M, default 64). All my figures are at
  defaults, so they describe the default configuration rather than the best achievable. The
  `M` × `efConstruction` sweep is the obvious next experiment and I have not run it.
- The documented default search algorithm is **ACORN-1** [[3]](#ref3), designed for combined
  vector-and-predicate search — directly relevant if your queries filter before ranking, as
  patient-scoped or tenant-scoped retrieval does.
- The documentation notes that the performance benefit "outweighs the small loss in precision
  due to approximation" [[5]](#ref5). On a typical corpus that holds comfortably. LIMIT is not
  typical — it is built to maximise exactly this kind of confusion — so the 11–15% here should
  be read as an upper-range figure, and as a reason to measure your own corpus rather than to
  assume either number.

At 46 documents, incidentally, the HNSW difference is **+0.0000** at every dimension tested.
The graph is small enough that the walk reaches everything. This is a scale effect, which also
means scoped queries over small candidate sets are largely unaffected.

---

## 7. What works — and the second surprise

The paper names three escapes: sparse retrieval, multi-vector, and cross-encoder reranking.
IRIS ships one of them in the box: **iFind**. So I put the same 46 documents in a text table
with `%iFind.Index.Analytic` and asked the same 1,000 questions.

| method | where | recall@2 | ms/query |
|---|---|---:|---:|
| MiniLM 384d, exact | IRIS `VECTOR_COSINE` | 0.1620 | 33 |
| OpenAI 1536d, exact | IRIS `VECTOR_COSINE` | 0.2510 | — |
| BM25 (my reproduction) | local Python | 0.9915 | — |
| **iFind Analytic** | **IRIS native** | **0.9895** | **0.41** |
| BM25 as published [[1]](#ref1) | — | 0.978 | — |

My BM25 reproduces the paper's baseline, and **IRIS's own full-text index matches it** — 6× the
dense arm's accuracy at 80× lower latency. For this class of workload the platform already
contains the answer; it is a question of reaching for the right index.

A practical note that cost me time: the iFind rank procedure is auto-generated as
`[package].[class]_[index]Rank` and must be called with **`%ID`**, not the table's own id column
— they differ by an offset, and the wrong one silently mis-pairs scores:

```sql
SELECT TOP 2 DocId, LIMITX.DocText_bodyftRank(%ID, 'Joshua Trees') AS r
FROM LIMITX.DocText
WHERE %ID %FIND search_index(bodyft, 'Joshua Trees')
ORDER BY r DESC
```

Then the obvious step: fuse both arms with Reciprocal Rank Fusion. **This is where I was
surprised the second time.**

| fusion | MiniLM 384 | BGE 768 | OpenAI 1536 |
|---|---:|---:|---:|
| vector only | 0.1620 | 0.1715 | 0.2510 |
| iFind only | 0.9895 | 0.9895 | 0.9895 |
| **RRF, equal weight** | **0.9865** | **0.9885** | **0.9875** |
| RRF, weighted 1:50 | 0.9900 | 0.9895 | 0.9895 |
| cascade (iFind first, vector fills) | 0.9900 | 0.9895 | 0.9895 |

**Equal-weight RRF scored slightly below iFind alone** — on all three encoders. Shallower fusion
is markedly worse: at depth 5 per arm, 0.5680.

The mechanism is simple once seen. RRF credits both arms equally, so a 16%-accurate arm's
top-ranked candidate earns the same `1/(C+1)` as a 99%-accurate arm's correct hit. When the arms
are that far apart in reliability, equal weighting dilutes the stronger one. Weighting or
cascading fixes it immediately.

The lesson is not "don't fuse" — it is **fusion weights are a parameter, and on a given workload
they should reflect which arm is actually carrying the signal.** Note too that tripling the dense
arm's standalone recall (0.1620 → 0.2510) moved the fused ceiling not at all, because iFind
already returns both gold documents for 999 of 1,000 queries.

---

## 8. The community has already built the escape routes

Before publishing I checked **`intersystems-community/iris-vector-rag`** [[4]](#ref4), and the
most useful thing I can say about this whole exercise is that **every escape the paper names is
already implemented there, as a ready IRIS pipeline.** If you have this workload, these are
valid implementation choices today — you do not need to build them:

| paper's escape | published recall@2 on LIMIT-small [[1]](#ref1) | implementation in `iris-vector-rag` |
|---|---:|---|
| sparse / BM25 | **97.8** (best of any method tested) | `integrations/ivg_bm25.py`, `pipelines/ivg_bm25_backend.py` |
| multi-vector (ColBERT) | **83.5** (GTE-ModernColBERT) | `pipelines/colbert_iris/` — in-database MaxSim, PLAID, and a `ColBERTSearch.cls` stored procedure |
| cross-encoder reranking | resolves the task completely | `pipelines/basic_rerank.py`, `retrieval/rerank.py`, `docs/guides/custom_reranker_guide.md` |
| rank fusion | — | `pipelines/multi_query_rrf.py`, `pipelines/_hybrid_utils.py` |
| full-text | **98.95** (measured here) | `docs/IFIND_FUZZY_MATCHING.md`, `scripts/simple_ifind_setup.py` |

That is a genuinely strong position for the platform. The paper's conclusion is that
single-vector dense retrieval has a structural ceiling and that sparse, multi-vector and
reranking are the ways past it — and all three exist as working IRIS pipelines, with the
multi-vector one implemented *inside the database* rather than bolted on.

On chronology, since I wondered: the repository **predates the paper** (created 2025-06-21; the
paper is arXiv 2508.21038, August 2025), and no commit message references the paper, LIMIT or
its authors. The reranking, RRF and hybrid modules landed 2025-11-09 and the BM25 integration
2026-10-10. This looks like ordinary retrieval-quality engineering arriving at the same
conclusions independently, which is arguably the stronger signal.

One configuration note that connects to §7. Their fusion defaults to unweighted RRF with the
standard constant:

```python
rrf_scores[doc_id] += 1.0 / (rank + self.rrf_k)   # rrf_k = 60
```

That is the right general-purpose default, and on balanced workloads it is what you want. The
hybrid GraphRAG retriever also accepts an explicit `fusion_weights` argument — and on
recall-of-specific-facts workloads like this one, where the arms differ sharply in reliability,
that is the knob my ablation says to reach for.

---

## 9. Practical takeaways

**IRIS reproduces the geometry faithfully.** Exact search matched numpy to four decimals at
384, 768 and 1536 dimensions, with bit-exact storage. If retrieval quality is disappointing,
the arithmetic is not where to look first.

**Some ceilings are not reachable from inside the index.** A perfect index still scores 25.1%
on this dataset. The paper's contribution is showing that this is structural rather than a
model-quality problem, which is worth knowing before investing in a larger embedder.

**The HNSW trade-off is a scale effect.** Zero difference at 46 documents, 11–15% at 20k–50k
on an adversarial corpus, with build-time knobs (`M`, `efConstruction`) to tune against it. If
recall matters, measure your own corpus — and if you run a reranker, size its candidate pool
from the over-fetch numbers rather than guessing.

**Filtering before ranking buys a lot.** The dimension bound scales with *n per ranking
problem*, so patient-scoped or tenant-scoped queries have enormous headroom at 768 dimensions,
and the HNSW effect largely disappears at small candidate-set sizes. ACORN, the documented
default algorithm, is built for exactly this filter-then-rank pattern.

**Reach for iFind when the query hinges on a specific term.** Drug name, allergen, code, value.
It is already installed, ~80× faster here, and on this workload far more accurate than any
embedding model tested.

**Treat fusion weights as a parameter.** Equal-weight RRF underperformed the stronger arm alone
in every configuration tested. Weight or cascade.

And the honest caveat: **LIMIT is adversarial for dense retrieval and close to trivial for
lexical matching.** Entity names appear verbatim in the documents. On queries involving
paraphrase, synonymy or clinical abbreviation — *"Lopressor"* where the record says *"metoprolol
tartrate"* — the dense arm carries far more weight and these ratios move substantially. What this
study establishes is narrower but solid: on recall-of-specific-facts workloads, a full-text index
contributes most of the accuracy, fusion weights should reflect that, and IRIS ships everything
needed to build it.

The dimension bound in the paper is unreachable at 768. The encoder ceiling and the
approximation trade-off are both measurable, and now there is a reproducible method and a
container to measure them in.

**Code, Docker setup and full results:**
https://github.com/adelelsayed/embedding-limits-on-iris

---

## References

<a name="ref1"></a>**[1]** Weller, O., Boratko, M., Naim, I., Lee, J. *On the Theoretical
Limitations of Embedding-Based Retrieval.* ICLR 2026 — arXiv:2508.21038 —
https://arxiv.org/abs/2508.21038
*(Row-wise order-preserving rank and the margin bound; the LIMIT dataset; free-embedding
critical-n Table 6; BM25 at 97.8 recall@2 against 19.0–54.3 for single-vector models; stated
limitation #2, that no bound is given for approximate search.)*

<a name="ref2"></a>**[2]** google-deepmind/limit — `code/free_embedding_experiment.py` and
`data/limit-small/` — https://github.com/google-deepmind/limit
*(The authors' reference implementation. Confirms the average-over-positives InfoNCE form,
temperature 0.1, optax Adam at lr 0.01, patience 1,000, and the max-accuracy-observed success
criterion. Text and code only — no precomputed embeddings are released.)*

<a name="ref3"></a>**[3]** Patel, L., Kraft, P., Guestrin, C., Zaharia, M. *ACORN:
Performant and Predicate-Agnostic Search Over Vector Embeddings and Structured Data.*
arXiv:2403.04871 — https://arxiv.org/abs/2403.04871
*(Named in the IRIS documentation as the default search algorithm behind `AS HNSW(...)`.)*

<a name="ref4"></a>**[4]** intersystems-community/iris-vector-rag —
https://github.com/intersystems-community/iris-vector-rag
*(MIT. BM25, cross-encoder reranking, ColBERT with in-database MaxSim and PLAID, multi-query
RRF and iFind integration — ready implementations of every mitigation the paper names. Created
2025-06-21; reranking/RRF modules 2025-11-09; BM25 integration 2026-10-10.)*

<a name="ref5"></a>**[5]** InterSystems IRIS documentation, *Using Vector Search* —
https://docs.intersystems.com/irislatest/csp/docbook/DocBook.UI.Page.cls?KEY=GSQL_vecsearch
*(`VECTOR_COSINE`, and `CREATE INDEX ... AS HNSW(Distance, M, efConstruction)`.)*

<a name="ref6"></a>**[6]** Malkov, Y. A., Yashunin, D. A. *Efficient and Robust Approximate
Nearest Neighbor Search Using Hierarchical Navigable Small World Graphs.* arXiv:1603.09320 —
https://arxiv.org/abs/1603.09320

---

*Test environment: InterSystems IRIS Community 2026.1 (Build 234U) in Docker, a dedicated
instance on non-default ports. Encoders: all-MiniLM-L6-v2 and BAAI/bge-base-en-v1.5 locally on
CPU, OpenAI text-embedding-3-small via API (total API cost for the published numbers: $0.0002).
All harness code, including the free-embedding fitter and the in-container measurement scripts,
is at https://github.com/adelelsayed/embedding-limits-on-iris*
