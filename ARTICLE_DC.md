# Implementing an ICLR 2026 Retrieval Paper on InterSystems IRIS

A recent paper proves that some retrieval tasks are beyond *any* single-vector embedding model,
at any dimension. This article covers what the paper argues, how I implemented its experiment on
IRIS vector search, what the measurements showed, and which of the paper's recommended
alternatives are already available as IRIS pipelines today.

<!--break-->

---

## 1. The paper

**On the Theoretical Limitations of Embedding-Based Retrieval** [[1]](#ref1), by **Orion Weller**
(Google DeepMind and Johns Hopkins University), **Michael Boratko**, **Iftekhar Naim** and
**Jinhyuk Lee** (Google DeepMind). First posted to arXiv on 28 August 2025 as arXiv:2508.21038,
and published as a conference paper at **ICLR 2026**. The code and dataset are released through
Google DeepMind [[2]](#ref2).

It is a short paper with an uncomfortable conclusion, and it has been widely discussed since
publication because the conclusion is structural rather than empirical.

### What it argues

Take a query-document relevance matrix **A** — rows are queries, columns are documents, a 1
means the document is relevant to that query. Ask whether there exists *any* set of
*d*-dimensional query and document vectors that scores every relevant document above every
irrelevant one, for every row.

The authors show this is governed by the matrix's **row-wise order-preserving rank**, bounded on
each side by sign-rank and real/global rank:

```
rank_±(2A-J) - 1  ≤  rank_rop(A) = rank_rt(A)  ≤  rank_gt(A)  ≤  rank_±(2A-J)
```

The usable form is a margin bound. If every *k*-subset of *n* documents must be realised with
margin γ, then `C(n,k) ≤ (1 + 1/γ)^d`, which rearranges to:

```
d  ≥  log C(n,k) / log(1 + 1/γ)
```

The consequence is the part worth sitting with. **For certain relevance patterns, no training
run, no architecture and no volume of data produces a *d*-dimensional single-vector embedding
that ranks correctly.** The geometry simply cannot hold the answer. This is a property of
single-vector embeddings as a representation — every store that uses them inherits it
identically, whether that is IRIS, pgvector, FAISS or Pinecone. It is not a database
characteristic.

### The dataset they built to show it

To make the argument concrete rather than theoretical, the authors constructed **LIMIT**: 50,000
documents of the form *"Geneva Durben likes Quokkas, River Otters, Tapirs…"*, and 1,000 queries
of the form *"Who likes Joshua Trees?"*, each with exactly two relevant documents. The queries
saturate all C(46,2) = 1,035 pairs over a 46-document relevant core, with the remainder as
padding.

It is deliberately adversarial — built to require exactly the combinations the bound makes
expensive — and the published results are stark:

| method | recall@2 on LIMIT-small |
|---|---:|
| BM25 (sparse, not an embedder) | **97.8** |
| GTE-ModernColBERT (multi-vector) | 83.5 |
| Promptriever Llama3 (4096d) | 54.3 |
| GritLM (4096d) | 38.4 |
| Gemini Embedding (3072d) | 33.7 |
| E5-Mistral (4096d) | 29.5 |
| Qwen3 Embedding (4096d) | 19.0 |

Dense single-vector models between 19 and 54. A fifty-year-old sparse method at 97.8. The
authors' reading is that **sparse retrieval, multi-vector representations and cross-encoder
reranking** are the ways past the ceiling — and that increasing embedding dimension is not.

---

## 2. Why 768 dimensions is not the binding constraint

The first question an IRIS developer will ask is whether the typical 768-dimensional vector is
"enough". It is worth answering early, because it redirects the whole investigation.

The paper's free-embedding threshold — the largest corpus whose every 2-subset can be realised
when vectors are optimised directly, with no encoder involved — extrapolates to roughly
**1.7 million documents** at d=768. Testing that bound directly would require every C(n,2) pair
realised as a query:

| | LIMIT provides | a true d=768 test needs |
|---|---:|---:|
| documents | 50,000 | ~1,709,800 |
| queries | 1,000 | 1,461,707,037,549 |

The documents are the easy part — 1.7M × 768 × float64 is 10.5 GB, which IRIS would hold without
complaint. The 1.5 trillion queries are not. And the theorem is vacuous that high anyway: at
d=768 with γ=0.1 it permits *n* up to roughly e⁹²¹.

So **the dimension bound is unreachable at 768 and is not what limits real systems.** Free
embeddings at 768 dimensions could separate 1.7M documents; real encoders struggle at 46. That
gap — around 37,000× — is the actual finding, and it lives in the text-to-vector mapping rather
than in the dimension count.

A useful corollary for anyone designing retrieval: the bound scales with *n per ranking problem*,
so filtering before ranking collapses it. A patient-scoped or tenant-scoped query over 500
documents retrieving 5 needs d ≥ 11. At 768 that is roughly 70× headroom.

---

## 3. How I implemented it on IRIS

The experiment runs in a dedicated IRIS Community 2026.1 container on non-default ports, with
two tables per measurement: one with no index, forcing brute-force `VECTOR_COSINE`, and one with
`AS HNSW(Distance='Cosine')`.

The design has to separate two questions that are easy to conflate:

1. **Can a *d*-dimensional vector encode the answer at all?** Pure geometry — the paper's
   question, true of every vector store.
2. **Given vectors that *do* encode the answer, does the database return it?** The IRIS question.

Loading an off-the-shelf encoder into any database answers neither, because a shortfall could
always be the model's. So the core arm **uses no language model at all**: it optimises free
vectors by gradient descent directly against the LIMIT relevance matrix until exact cosine top-k
is 100% correct, verifies that in numpy, and only then loads them into IRIS. The vectors are
then provably sufficient by construction, which makes the database's own contribution
measurable. (The fitter was first validated against the authors' published critical-n table,
reproducing their d=4 and d=6 values exactly; details and the replication artifacts are in the
repository.)

Three arms, measured side by side:

| arm | what it is | what it isolates |
|---|---|---|
| **numpy exact** | brute force in Python | ground truth |
| **IRIS exact** | `VECTOR_COSINE`, no index | IRIS arithmetic and fidelity |
| **IRIS HNSW** | same query, HNSW index | the approximation trade-off |

On top of that, four comparison arms on the real LIMIT text: three embedding models, a BM25
reference implementation, IRIS's own iFind full-text index, and rank fusion over the dense and
lexical arms.

---

## 4. Results

### 4.1 IRIS reproduces the geometry faithfully

With the fitted vectors — the ones that provably rank LIMIT perfectly:

| vectors | docs | dims | numpy exact | **IRIS exact** | IRIS HNSW |
|---|---:|---:|---:|---:|---:|
| fitted | 46 | 768 | 1.0000 | **1.0000** | 1.0000 |

Storage fidelity was checked by storing each vector, then asking IRIS for the cosine of the
stored vector against the one sent, with the arithmetic performed entirely inside the database:

> worst \|1 − cos\| = **0.000e+00**, across all 50,046 vectors in the largest run.

Bit-exact. This result is what makes the rest of the study interpretable: because exact search
is faithful, everything measured afterwards is attributable to the embedding model or the
approximation strategy, and can be reasoned about separately from the database.

### 4.2 Encoder scale does not change the outcome

Running the same 46 documents and 1,000 real LIMIT queries through actual models:

| encoder | dims | params | IRIS exact recall@2 |
|---|---:|---:|---:|
| all-MiniLM-L6-v2 | 384 | 22M | 0.1620 |
| BAAI/bge-base-en-v1.5 | 768 | 109M | 0.1715 |
| **OpenAI text-embedding-3-small** | **1536** | — | **0.2510** |

All three land inside the 19–54 band the paper reports for 1024–4096-dimensional models — which
is the point. A mainstream commercial 1536-dimensional encoder reaches 25.1% on 46 documents.
Going from 384 to 1536 dimensions, and from 22M parameters to a commercial-scale model, gained
nine points. The paper's thesis holds on a model the authors did not test.

BGE was given its trained retrieval prefix and CLS pooling rather than mean pooling; both choices
favour BGE, and omitting them would have understated the dense arm.

In every case **IRIS exact recall equalled numpy's to four decimals**, which also means a
theoretically perfect vector index would still score 0.2510 here. This particular ceiling is not
reachable from inside the index — useful to know before investing effort there.

### 4.3 Quantifying the approximate-search case

The paper states as a limitation that it provides **no bound for approximate search** — every
figure it reports is exact. Production systems generally use HNSW, so this is the gap worth
filling, and it needs a corpus where the answer is provably representable.

I padded the fitted 46 gold documents with hard distractors, re-verifying after padding that
exact recall was still 1.000000:

| docs | numpy | IRIS exact | **IRIS HNSW** | difference | HNSW build |
|---:|---:|---:|---:|---:|---:|
| 20,046 | 1.0000 | 1.0000 | **0.8507** | **−0.1493** | 45.0s |
| 50,046 | 1.0000 | 1.0000 | **0.8894** | **−0.1106** | 51.6s |

Context matters here: **trading some recall for a large speed gain is what approximate
nearest-neighbour indexing is for.** A graph walk visiting every node would not be approximate.
These figures are that trade-off measured on a corpus purpose-built to maximise this kind of
confusion, so they sit at the hard end of the range rather than being typical — and as far as I
can tell there was no published figure for this case at all.

**The result that surprised me: the trade-off improved as the corpus grew.** I expected the
opposite. 2.5× the documents and recall went up — more nodes give the proximity graph better
connectivity, so the greedy walk has more routes into the right neighbourhood. Build time is
clearly sublinear too.

The remaining misses sit deeper, though:

| | queries losing a gold doc | over-fetch to recover | as % of corpus |
|---|---:|---:|---:|
| 20,046 docs | 29% | ~500 rows | 2.5% |
| 50,046 docs | 22.1% | up to 2,000 rows | **4.0%** |

If you run a reranker behind vector search, that is the number to size its candidate pool from.

Two practical notes. All these figures are at default `M` (16) and `efConstruction` (64), both
set at index-build time, so they describe the default configuration rather than the best
achievable — an `M` × `efConstruction` sweep is the natural follow-up and I have not run it. And
at 46 documents the HNSW difference is **+0.0000** at every dimension tested: this is a scale
effect, so scoped queries over small candidate sets are largely unaffected.

### 4.4 IRIS already ships what this workload needs

The paper names sparse retrieval as the most effective escape. IRIS ships a full-text index, so
I put the same 46 documents in a text table with `%iFind.Index.Analytic`:

| method | where | recall@2 | ms/query |
|---|---|---:|---:|
| MiniLM 384d, exact | IRIS `VECTOR_COSINE` | 0.1620 | 33 |
| OpenAI 1536d, exact | IRIS `VECTOR_COSINE` | 0.2510 | — |
| BM25 (my reproduction) | local Python | 0.9915 | — |
| **iFind Analytic** | **IRIS native** | **0.9895** | **0.41** |
| BM25 as published [[1]](#ref1) | — | 0.978 | — |

My BM25 reproduces the paper's baseline, and **IRIS's own full-text index matches it** — 6× the
dense arm's accuracy at 80× lower latency. For this class of query the platform already contains
the answer; it is a matter of reaching for the right index.

One syntax note that cost me time: the iFind rank procedure is auto-generated as
`[package].[class]_[index]Rank` and takes **`%ID`**, not the table's own id column — they differ
by an offset, and the wrong one silently mis-pairs scores:

```sql
SELECT TOP 2 DocId, LIMITX.DocText_bodyftRank(%ID, 'Joshua Trees') AS r
FROM LIMITX.DocText
WHERE %ID %FIND search_index(bodyft, 'Joshua Trees')
ORDER BY r DESC
```

### 4.5 Fusion weights are a parameter

The obvious next step is fusing dense and lexical arms with Reciprocal Rank Fusion:

| fusion | MiniLM 384 | BGE 768 | OpenAI 1536 |
|---|---:|---:|---:|
| vector only | 0.1620 | 0.1715 | 0.2510 |
| iFind only | 0.9895 | 0.9895 | 0.9895 |
| **RRF, equal weight** | **0.9865** | **0.9885** | **0.9875** |
| RRF, weighted 1:50 | 0.9900 | 0.9895 | 0.9895 |
| cascade (iFind first, vector fills) | 0.9900 | 0.9895 | 0.9895 |

**Equal-weight RRF scored slightly below the lexical arm alone**, on all three encoders.
Shallower fusion is markedly worse — at depth 5 per arm, 0.5680.

The mechanism is simple once seen: RRF credits both arms equally, so a 16%-accurate arm's
top-ranked candidate earns the same `1/(C+1)` as a 99%-accurate arm's correct hit. When arms
differ that much in reliability, equal weighting dilutes the stronger one. Weighting or
cascading fixes it immediately.

The lesson is not that fusion is unhelpful — it is that **fusion weights should reflect which
arm is actually carrying the signal on your workload.**

---

## 5. Other implementation options on IRIS

While working on this I went through
[`intersystems-community/iris-vector-rag`](https://github.com/intersystems-community/iris-vector-rag)
[[4]](#ref4), which catalogues and implements the full range of vector-search approaches
available on IRIS. It turns out to cover **every alternative the paper recommends**, as working
pipelines. If you have this class of workload, these are valid implementation choices today and
there is no need to build them from scratch:

| the paper's recommended alternative | its published recall@2 [[1]](#ref1) | implementation in `iris-vector-rag` |
|---|---:|---|
| sparse / BM25 | **97.8** — best of any method tested | `integrations/ivg_bm25.py`, `pipelines/ivg_bm25_backend.py` |
| multi-vector (ColBERT) | **83.5** | `pipelines/colbert_iris/` — in-database MaxSim, PLAID, and a `ColBERTSearch.cls` stored procedure |
| cross-encoder reranking | resolves the task | `pipelines/basic_rerank.py`, `retrieval/rerank.py`, `docs/guides/custom_reranker_guide.md` |
| rank fusion | — | `pipelines/multi_query_rrf.py`, `pipelines/_hybrid_utils.py` |
| full-text | **98.95** — measured here | `docs/IFIND_FUZZY_MATCHING.md`, `scripts/simple_ifind_setup.py` |

That is a strong position for the platform. The paper's conclusion is that single-vector dense
retrieval has a structural ceiling and that sparse, multi-vector and reranking are the routes
past it — and all three exist as IRIS pipelines, with the multi-vector implementation running
*inside* the database rather than bolted alongside it.

Worth noting on timing: the repository **predates the paper** (created June 2025; the paper
appeared that August), and no commit references it. This looks like retrieval-quality
engineering arriving at the same conclusions independently, which is arguably the more
reassuring signal.

Their fusion uses unweighted RRF with the standard constant of 60, which is the right
general-purpose default. The hybrid retriever also accepts an explicit `fusion_weights`
argument — and on skewed workloads like the one in §4.5, that is the parameter to reach for.

---

## 6. Conclusions

**The dimension bound is real but not what limits IRIS deployments.** At 768 dimensions it
permits corpora far larger than anything you will index, and scoped queries have enormous
headroom beyond that. The paper's value is in explaining *why* a better embedder sometimes
does not help.

**IRIS reproduces the geometry faithfully.** Exact search matched brute-force numpy to four
decimals at 384, 768 and 1536 dimensions, with bit-exact storage across 50,046 vectors. If
retrieval quality disappoints, the arithmetic is not where to look.

**Some ceilings are not reachable from inside the index.** A perfect index still scores 25.1% on
this dataset, because exact search already returns everything the vectors encode.

**The HNSW trade-off is a scale effect** — nil at 46 documents, 11–15% at 20k–50k on an
adversarial corpus, tunable through `M` and `efConstruction`. Measure your own corpus, and size
reranker candidate pools from the over-fetch figures rather than guessing.

**Reach for iFind when a query hinges on a specific term** — a drug name, an allergen, a code, a
value. It is already installed, ~80× faster here, and on this workload considerably more
accurate than any embedding model tested.

**Treat fusion weights as a parameter**, not a default.

And the necessary caveat: **LIMIT is adversarial for dense retrieval and close to trivial for
lexical matching** — entity names appear verbatim in the documents. On queries involving
paraphrase, synonymy or clinical abbreviation — *"Lopressor"* where the record says *"metoprolol
tartrate"* — the dense arm carries far more weight and these ratios shift substantially. What
this study establishes is narrower but solid: on recall-of-specific-facts workloads, a full-text
index contributes most of the accuracy, fusion weights should reflect that, and IRIS ships
everything needed to build it.

**Code, Docker setup and full results:**
https://github.com/adelelsayed/embedding-limits-on-iris

---

## References

<a name="ref1"></a>**[1]** Weller, O., Boratko, M., Naim, I., Lee, J. *On the Theoretical
Limitations of Embedding-Based Retrieval.* ICLR 2026 — arXiv:2508.21038 (28 August 2025) —
https://arxiv.org/abs/2508.21038
*(Row-wise order-preserving rank and the margin bound; the LIMIT dataset; free-embedding
critical-n; BM25 at 97.8 recall@2 against 19.0–54.3 for single-vector models; the stated
limitation that no bound is given for approximate search.)*

<a name="ref2"></a>**[2]** google-deepmind/limit — https://github.com/google-deepmind/limit
*(The authors' reference implementation and the LIMIT data. Text and code only — no precomputed
embeddings are released.)*

<a name="ref3"></a>**[3]** Patel, L., Kraft, P., Guestrin, C., Zaharia, M. *ACORN: Performant
and Predicate-Agnostic Search Over Vector Embeddings and Structured Data.* arXiv:2403.04871 —
https://arxiv.org/abs/2403.04871
*(Named in the IRIS documentation as the default search algorithm behind `AS HNSW(...)`;
designed for combined vector-and-predicate search, which is relevant when queries filter before
ranking.)*

<a name="ref4"></a>**[4]** intersystems-community/iris-vector-rag —
https://github.com/intersystems-community/iris-vector-rag
*(MIT. A catalogue of vector-search implementation options on IRIS: BM25, cross-encoder
reranking, ColBERT with in-database MaxSim and PLAID, multi-query RRF and iFind integration.
Created June 2025.)*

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
