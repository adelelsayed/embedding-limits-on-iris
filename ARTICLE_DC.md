# Implementing the Embedding-Retrieval Limits Paper on InterSystems IRIS

An ICLR 2026 paper proves there are retrieval tasks no single-vector embedding model can
solve, at any dimension you can afford. I implemented its experiment on IRIS vector search —
reproducing the authors' own results first, then measuring where IRIS sits against them, then
extending the work into the one case the paper explicitly leaves open. The results surprised
me twice.

<!--break-->

---

## 1. The claim, and why it is not hand-waving

*On the Theoretical Limitations of Embedding-Based Retrieval* [[1]](#ref1) makes an
uncomfortable argument. Take a query-document relevance matrix **A** — rows are queries,
columns are documents, a 1 means the document is relevant. Ask whether some set of
*d*-dimensional query and document vectors can score every relevant document above every
irrelevant one, for every row. The paper shows the answer is governed by the matrix's
**row-wise order-preserving rank**, which is sandwiched by sign-rank on one side and
real/global rank on the other:

```
rank_±(2A-J) - 1  ≤  rank_rop(A) = rank_rt(A)  ≤  rank_gt(A)  ≤  rank_±(2A-J)
```

The practical form is a margin bound. If every *k*-subset of *n* documents must be realised
with margin γ, then `C(n,k) ≤ (1 + 1/γ)^d`, so

```
d  ≥  log C(n,k) / log(1 + 1/γ)
```

This is not about model quality. It says that for some relevance patterns, no training run,
no architecture, and no amount of data produces a *d*-dimensional single-vector embedding that
ranks correctly — because the geometry cannot hold the answer.

To make it concrete they built **LIMIT**: 50,000 documents of the form *"Geneva Durben likes
Quokkas, River Otters, Tapirs…"* and 1,000 queries of the form *"Who likes Joshua Trees?"*,
each with exactly 2 relevant documents. The queries saturate all C(46,2) = 1,035 pairs over a
46-document relevant core, with the remaining ~49,954 documents as padding. It is deliberately
adversarial, and it is brutal: state-of-the-art embedders score **19–54% recall@2** on 46
documents, while BM25 scores **97.8%**.

---

## 2. First: is my implementation trustworthy?

Before measuring IRIS I had to reproduce the paper's own result, or any IRIS number I produced
would be measuring my optimiser rather than the database.

The paper reports a *critical n* per dimension — the largest corpus whose every 2-subset can be
realised by **free embeddings**, vectors optimised directly with no text encoder at all. That is
the best case any embedding model could hope for. Their Table 6 gives d=4 → 10, d=6 → 19,
d=8 → 28, d=10 → 36, d=12 → 47.

My first attempt was wrong, in an instructive way. I used `logsumexp` over the positive set,
which is dominated by the single best positive: one gold document ranked first drives the loss
to ~0 even when the second sits at rank 46. **Loss read 0.0000 while recall was 0.65.** The fix
is to average over positives, and after it the loss floors at exactly ln 2 ≈ 0.693 for k=2,
which is the signature of two positives sharing the probability mass.

DeepMind later released their reference implementation [[2]](#ref2), and it confirms the
corrected form precisely:

```python
logits = jnp.dot(q_embeds, d_embeds.T) / temperature
log_probs = jax.nn.log_softmax(logits, axis=1)
return -jnp.sum(log_probs * mask) / jnp.maximum(jnp.sum(mask), 1.0)
```

With their loss, their temperature (0.1), their optimiser (Adam, lr 0.01), their patience
(1,000) and their *max-accuracy-observed* success criterion:

| d | paper's n | mine | |
|---:|---:|---:|---|
| 4 | 10 | **10** | exact |
| 6 | 19 | **19** | exact |
| 8 | 28 | 36 | +8 |
| 10 | 36 | 46 | +10 |
| 12 | 47 | ≥59 | ceiling |

**One finding worth passing on to anyone reproducing this.** Their search over *n* is a
galloping-then-binary search, which assumes success is monotone in *n*. It is not. At d=4 my
runs solve n ∈ {4,5,6,7,**9**,10} and fail at n=8. A binary search brackets [7, 11], tests the
midpoint 8, sees it fail, collapses the upper half, and reports **7** — never evaluating 9 or
10. Free-embedding fitting is a non-convex optimisation whose success depends on how the random
initialisation meets that particular qrel geometry, so adding a document can make the problem
*easier*. I replaced the bisection with an exhaustive scan.

---

## 3. A detour that saves effort: 768 dimensions is not the binding constraint

The obvious first question is whether IRIS's typical 768-dimensional vectors are "enough". The
free-embedding threshold extrapolates to roughly **1.7 million documents** at d=768. Testing
that bound directly would need all C(n,2) pairs realised as queries:

| | LIMIT ships | a true d=768 test needs |
|---|---:|---:|
| documents | 50,000 | ~1,709,800 |
| queries | 1,000 | 1,461,707,037,549 |

The documents are the easy part — 1.7M × 768 × float64 is only 10.5 GB, which IRIS would hold
without complaint. The **1.5 trillion queries** are not. And the theorem itself is vacuous up
there: at d=768 and γ=0.1 it permits n up to about e⁹²¹.

So the dimension bound is untestable at 768 by any dataset, and it is *not* what bites in
practice. Free embeddings at 768 dimensions could separate 1.7M documents; real encoders fail
on 46. **That gap — roughly 37,000× — is the actual finding**, and it lives in the text-to-vector
map, not in the dimension count. Which leaves two things that *are* measurable in IRIS: the
encoder, and the approximate index.

---

## 4. Is IRIS faithful? (Yes — and this part matters)

I built a dedicated IRIS 2026.1 container, two arms per experiment: one table with no index
(forcing brute-force `VECTOR_COSINE`) and one with `AS HNSW(Distance='Cosine')`.

The first test uses the *fitted* vectors from §2 — vectors that provably can rank LIMIT
perfectly. If IRIS returns anything less than 1.0, the database is losing information that the
geometry contains.

| vectors | docs | dims | numpy exact | **IRIS exact** | IRIS HNSW |
|---|---:|---:|---:|---:|---:|
| fitted | 46 | 768 | 1.0000 | **1.0000** | 1.0000 |

Storage fidelity was checked by storing each vector, then asking IRIS for the cosine of the
stored vector against the one sent — arithmetic done entirely inside the database:

> worst \|1 − cos\| = **0.000e+00**, over all 50,046 vectors in the largest run.

Bit-exact. And `%Embedding.Config` holds **zero rows**, confirming no embedding model was
involved anywhere — these are vectors I computed and inserted.

This is a genuinely good result and deserves saying plainly: **IRIS's exact vector search is
mathematically faithful.** It does not round, drift, or lose representable information. Every
number that follows is therefore about something other than IRIS's arithmetic.

---

## 5. Three real encoders, including one you might be paying for

Run the same 46 documents and 1,000 real LIMIT queries through actual embedding models:

| encoder | dims | params | IRIS exact recall@2 |
|---|---:|---:|---:|
| all-MiniLM-L6-v2 | 384 | 22M | 0.1620 |
| BAAI/bge-base-en-v1.5 | 768 | 109M | 0.1715 |
| **OpenAI text-embedding-3-small** | **1536** | — | **0.2510** |

For comparison, the paper's own models on the same data: Qwen3 Embedding (4096d) 19.0,
Snowflake Arctic L (1024d) 19.4, E5-Mistral (4096d) 29.5, Gemini Embedding (3072d) 33.7.

All three of mine land inside that band. A mainstream commercial 1536-dimensional encoder —
the kind a real IRIS deployment is most likely running — manages **25.1%** on 46 documents.
Going from 384 to 1536 dimensions and from 22M to a commercial-scale model bought 9 points,
and left 75 points on the table.

BGE was given its trained retrieval prefix and CLS pooling rather than mean pooling. Both
choices favour BGE; skipping them would have understated the dense arm and quietly biased this
whole comparison toward its own conclusion.

In every case **IRIS exact recall equalled numpy's to four decimals.** The database reproduces
the encoder's limitation precisely — no better, no worse. Which means a *theoretically perfect*
vector index in IRIS would still score 0.2510. **You cannot reach this failure from inside the
index.**

---

## 6. The measurement the paper does not have: HNSW

The paper's acknowledged limitation #2 is that it provides **no bound for the approximate-search
case**. Every number it reports is exact search. Production IRIS uses HNSW. So this is the gap
worth filling, and it needs a corpus where the answer is provably representable — otherwise
encoder failure and index failure are inseparable.

I padded the fitted 46 gold documents with *hard* distractors (interpolated between gold pairs,
renormalised), re-verifying after padding that exact recall was still exactly 1.000000.

| docs | numpy | IRIS exact | **IRIS HNSW** | penalty | HNSW build |
|---:|---:|---:|---:|---:|---:|
| 20,046 | 1.0000 | 1.0000 | **0.8507** | **−0.1493** | 45.0s |
| 50,046 | 1.0000 | 1.0000 | **0.8894** | **−0.1106** | 51.6s |

**The first surprise: the penalty shrank as the corpus grew.** I expected the opposite. 2.5× the
documents and recall went *up* — more nodes evidently give the proximity graph better
connectivity, so the greedy walk has more routes into the gold neighbourhood. Index build time
is clearly sublinear too.

But the stragglers got harder to rescue:

| | queries losing a gold doc | over-fetch needed to recover | as % of corpus |
|---|---:|---:|---:|
| 20,046 docs | 29% | ~500 rows | 2.5% |
| 50,046 docs | 22.1% | up to 2,000 rows | **4.0%** |

Fewer queries fail, but the ones that do are buried deeper — worse in absolute rows *and* as a
share of the corpus. For a reranking pipeline that is the number that bites: pulling 2,000
candidates out of 50,000 to be confident of catching both gold documents.

Three things worth knowing if you tune this:

- **IRIS exposes no `efSearch`.** The documented `CREATE INDEX ... AS HNSW(...)` parameters are
  `Distance`, `M` (2–100, default 16) and `efConstruction` (> M, default 64). Both tunables are
  *build-time*; there is no documented query-time recall/latency knob. These results are at
  defaults, so −0.1106 is a default-configuration penalty, not a floor.
- The default search algorithm is documented as **ACORN-1** [[3]](#ref3), not textbook HNSW.
- The documentation states that the speed gain "outweighs the small loss in precision due to
  approximation." Measured on a corpus where the answer is exactly representable, that loss is
  **11–15% of recall@2**. Whether that is "small" is a product judgement — but the page offers
  no recall figures to judge with.

At 46 documents, incidentally, the HNSW penalty is **+0.0000** at every dimension tested. The
graph is small enough that the greedy walk reaches everything. The penalty is a scale
phenomenon.

---

## 7. What actually fixes it — and the second surprise

The paper's escapes are sparse retrieval, multi-vector, and cross-encoder reranking. IRIS ships
one of those in the box: **iFind**. So I put the same 46 documents in a text table with
`%iFind.Index.Analytic` and asked the same 1,000 questions.

| method | where | recall@2 | ms/query |
|---|---|---:|---:|
| MiniLM 384d, exact | IRIS `VECTOR_COSINE` | 0.1620 | 33 |
| OpenAI 1536d, exact | IRIS `VECTOR_COSINE` | 0.2510 | — |
| BM25 (my reproduction) | local Python | 0.9915 | — |
| **iFind Analytic** | **IRIS native** | **0.9895** | **0.41** |
| BM25 as published [[1]](#ref1) | — | 0.978 | — |

My BM25 reproduces the paper's baseline, and **IRIS's own full-text search matches it** — 6×
the dense arm at 80× lower latency, on a feature that has shipped for years.

A practical note that cost me time: the iFind rank procedure is auto-generated as
`[package].[class]_[index]Rank` and must be called with **`%ID`, not the table's own id column**
— they differ by an offset here, and using the wrong one silently mis-pairs scores:

```sql
SELECT TOP 2 DocId, LIMITX.DocText_bodyftRank(%ID, 'Joshua Trees') AS r
FROM LIMITX.DocText
WHERE %ID %FIND search_index(bodyft, 'Joshua Trees')
ORDER BY r DESC
```

Then the obvious next step: fuse the two arms with Reciprocal Rank Fusion and get the best of
both. **This is where I was surprised the second time.**

| fusion | MiniLM 384 | BGE 768 | OpenAI 1536 |
|---|---:|---:|---:|
| vector only | 0.1620 | 0.1715 | 0.2510 |
| iFind only | 0.9895 | 0.9895 | 0.9895 |
| **RRF, equal weight** | **0.9865** | **0.9885** | **0.9875** |
| RRF, weighted 1:50 | 0.9900 | 0.9895 | 0.9895 |
| cascade (iFind first, vector fills) | 0.9900 | 0.9895 | 0.9895 |
| **best hybrid vs iFind alone** | **+0.0005** | **+0.0000** | **+0.0000** |

**Equal-weight RRF is worse than keyword search alone — on all three encoders.** And shallower
fusion is dramatically worse: at depth 5 per arm, the hybrid scores 0.5680.

The mechanism is simple once you see it. RRF credits both arms equally, so a 16%-accurate arm's
top-ranked noise earns the same `1/(C+1)` as a 99%-accurate arm's correct hit. Fusing *dilutes*
the good arm. You must weight iFind **50×** before the hybrid stops losing, and the gain at that
point is one query in a thousand — because iFind already returns both gold documents for 999 of
1,000 queries, leaving nothing for the dense arm to contribute.

Note that tripling the dense arm's standalone recall (0.1620 → 0.2510) moved the hybrid ceiling
**not at all**. On this workload, adding vector search to working keyword search is unhelpful
regardless of how good the embedding model is.

---

## 8. The community already built the fixes

Before publishing any of this I checked **`intersystems-community/iris-vector-rag`** [[4]](#ref4),
and it is worth knowing about. It contains, independently, every escape the paper names:

| paper's escape | in the repo |
|---|---|
| sparse / BM25 | `integrations/ivg_bm25.py`, `pipelines/ivg_bm25_backend.py` |
| cross-encoder reranking | `pipelines/basic_rerank.py`, `retrieval/rerank.py`, `docs/guides/custom_reranker_guide.md` |
| multi-vector (ColBERT) | `pipelines/colbert_iris/` incl. in-DB MaxSim and a PLAID implementation |
| rank fusion | `pipelines/multi_query_rrf.py`, `pipelines/_hybrid_utils.py` |
| full-text | `docs/IFIND_FUZZY_MATCHING.md`, `scripts/simple_ifind_setup.py` |

On whether this was a response to the paper: **the repository predates it** (created 2025-06-21;
the paper is arXiv 2508.21038, August 2025), and no commit message references the paper, LIMIT,
or its authors. The reranking, RRF and hybrid modules landed 2025-11-09 and the BM25 integration
2026-10-10 — after the paper, but the evidence points to ordinary RAG-quality engineering rather
than a reaction to it. Two independent lines of work converging on the same answer is arguably
the stronger signal.

One thing to flag constructively, given §7. Their fusion defaults to unweighted RRF with the
standard constant:

```python
rrf_scores[doc_id] += 1.0 / (rank + self.rrf_k)   # rrf_k = 60
```

That is exactly the configuration my ablation shows *losing* to keyword search alone when one
arm is much weaker than the other. The hybrid GraphRAG retriever does accept `fusion_weights`,
so the capability is there — it is the default that is worth revisiting for recall-of-specific-
fact workloads.

---

## 9. What I would tell an IRIS team

**IRIS vector search is not the weak link.** Exact search is bit-faithful and reproduces numpy
to four decimals at 384, 768 and 1536 dimensions. If your retrieval is bad, the index is almost
certainly not why.

**You cannot fix this inside the vector index.** A perfect index still scores 25.1% here. The
limitation is in the embedding, and the paper's point is that it is not a quality problem you
can train away.

**The HNSW penalty is real, undocumented, and a scale phenomenon.** Zero at 46 documents, 11–15%
at 20k–50k, with only build-time knobs (`M`, `efConstruction`) to trade against it. If recall
matters, measure your own corpus — and budget for over-fetching, which needed 4% of the corpus
in my worst case.

**Reach for iFind before reaching for a better model.** It is already installed, it is 80×
faster, and on recall-of-specific-facts workloads it is 4× more accurate than a commercial
embedding model.

**Do not assume hybrid means better.** Equal-weight RRF made things worse in every configuration
I tested. Weight the arms, or cascade them.

And the honest caveat: **LIMIT is adversarial for dense retrieval and trivially easy for lexical
matching.** Entity names appear verbatim in the documents, so term matching is near-exact. On
queries with paraphrase, synonymy or clinical abbreviation — *"Lopressor"* where the record says
*"metoprolol tartrate"* — the vector arm carries far more weight and these ratios move
substantially. What this work establishes is narrower but solid: on recall-of-specific-facts
workloads, IRIS's vector search alone is insufficient, IRIS's own iFind solves it, and naive
fusion of the two is worse than iFind alone.

The dimension bound in the paper is unreachable at 768. The encoder gap and the approximation
penalty are not. Those are the two you can measure in your own database — and now there is a
method for doing it.

---

## References

<a name="ref1"></a>**[1]** Weller, O., Boratko, M., Naim, I., Lee, J. *On the Theoretical
Limitations of Embedding-Based Retrieval.* ICLR 2026 — arXiv:2508.21038 —
https://arxiv.org/abs/2508.21038
*(Row-wise order-preserving rank and the margin bound; the LIMIT dataset; free-embedding
critical-n Table 6; BM25 at 97.8 recall@2 against 19.0–54.3 for single-vector models;
acknowledged limitation #2, that no bound is given for approximate search.)*

<a name="ref2"></a>**[2]** google-deepmind/limit — `code/free_embedding_experiment.py` and
`data/limit-small/` — https://github.com/google-deepmind/limit
*(The authors' reference implementation. Confirms the average-over-positives InfoNCE form,
temperature 0.1, optax Adam at lr 0.01, patience 1,000, and the max-accuracy-observed success
criterion. No precomputed embeddings are released — text and code only.)*

<a name="ref3"></a>**[3]** Patel, L., Kraft, P., Guestrin, C., Zaharia, M. *ACORN:
Performant and Predicate-Agnostic Search Over Vector Embeddings and Structured Data.*
arXiv:2403.04871 — https://arxiv.org/abs/2403.04871
*(Named in the IRIS documentation as the default search algorithm behind `AS HNSW(...)`.)*

<a name="ref4"></a>**[4]** intersystems-community/iris-vector-rag —
https://github.com/intersystems-community/iris-vector-rag
*(MIT. BM25, cross-encoder reranking, ColBERT with in-database MaxSim and PLAID, multi-query
RRF and iFind integration. Created 2025-06-21; reranking/RRF modules 2025-11-09; BM25
integration 2026-10-10.)*

<a name="ref5"></a>**[5]** InterSystems IRIS documentation, *Using Vector Search* —
https://docs.intersystems.com/irislatest/csp/docbook/DocBook.UI.Page.cls?KEY=GSQL_vecsearch
*(`VECTOR_COSINE`, `CREATE INDEX ... AS HNSW(Distance, M, efConstruction)`, and the statement
that the performance benefit "outweighs the small loss in precision due to approximation".)*

<a name="ref6"></a>**[6]** Malkov, Y. A., Yashunin, D. A. *Efficient and Robust Approximate
Nearest Neighbor Search Using Hierarchical Navigable Small World Graphs.* arXiv:1603.09320 —
https://arxiv.org/abs/1603.09320

---

*Test environment: InterSystems IRIS Community 2026.1 (Build 234U) in Docker, a dedicated
instance on non-default ports. Encoders: all-MiniLM-L6-v2 and BAAI/bge-base-en-v1.5 locally on
CPU, OpenAI text-embedding-3-small via API (total API cost for the published numbers:
$0.0002). All harness code, including the free-embedding fitter and the in-container
measurement scripts, is reproducible from the project repository.*
