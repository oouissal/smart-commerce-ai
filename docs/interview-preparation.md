# Technical Interview Preparation

**15 questions** with concise, technically deep answers. Every answer reflects the **actual implementation** in this repository — implemented behaviour is stated as fact, and anything not built is explicitly labelled _future work_.

**Legend:** ✅ implemented and verified in this repo · 🚧 not implemented, described as future work

---

### 1. Why CLIP?

**✅ Implemented — `backend/app/ml/image_encoder.py`**

CLIP's image tower gives a **512-d projection trained for image–text alignment**, so a single model can embed images into a space where text queries are also meaningful. For visual search that means the representation captures _concepts_ ("running shoe", "office chair") rather than low-level statistics.

The practical reasons, in order of weight:

1. **It's a strong general-purpose image embedder with no training data.** Zero-shot, no fine-tuning, weights downloaded once from the HuggingFace Hub (`openai/clip-vit-base-patch32`).
2. **Fixed, known dimensionality read from config** — `config.projection_dim` at construction, never hard-coded. If the model id changes via `SCA_CLIP_MODEL_NAME`, the dimension follows.
3. **It leaves the door open to text→image search.** The text tower exists in the same checkpoint; only image→image is exposed today. 🚧

**Honest counterpoint you should volunteer:** CLIP costs **90.213 ms/image** to encode versus the histogram's **9.423 ms** — ~9.6× — and the benchmark shows search itself is only ~1 ms. So CLIP's cost is real but is paid on upload/query, not per search. That's why `SCA_IMAGE_BACKEND=auto` takes CLIP when available.

---

### 2. How do image embeddings work in this system?

**✅ Implemented — two encoders behind one contract**

Both produce **L2-normalised unit vectors**, which is what makes them interchangeable.

**HistogramEncoder — 64 dims** (`app/ml/image_features.py`):

| Step           | Detail                                                                                                         |
| -------------- | -------------------------------------------------------------------------------------------------------------- |
| Decode         | Pillow → RGB; `InvalidImageError` on corrupt input                                                             |
| Resize         | 128×128 bilinear                                                                                               |
| Colour block   | 16 bins × 3 RGB channels over `[0,1]` → 48 dims, L2-normalised                                                 |
| Gradient block | `np.gradient` on greyscale → magnitude-weighted orientation histogram, 16 bins over `[0°,180°)`, L2-normalised |
| Combine        | Concatenate (64) → L2-normalise → unit vector                                                                  |

Fully deterministic: no weights, no downloads, no randomness.

**ClipEncoder — 512 dims** (`app/ml/image_encoder.py`): `CLIPModel` + `CLIPProcessor` → resize/crop to 224×224 → `torch.inference_mode()` CPU inference, batched at `CLIP_BATCH_SIZE = 64` → L2-normalise. **A zero or non-finite vector raises instead of being accepted.**

**The invariant worth stating:** the query is embedded by `MLRegistry.encode_visual()`, which returns _the same encoder instance that built the index_ — so dimension mismatch is impossible **by construction**, not by convention.

---

### 3. Why FAISS?

**✅ Implemented — `app/ml/vector_index.py`**

Two honest reasons, and one people usually assume:

1. **Memory.** FAISS stores `float32`, NumPy here uses `float64` — measured at **exactly 2× less**: 4.88 → 2.44 MB (64-dim) and 39.06 → 19.53 MB (512-dim) at 10k vectors; 195.31 → 97.66 MB at 50k.
2. **It's the industry-standard substrate.** When the catalogue outgrows exact scan, FAISS already provides IVF/PQ/HNSW-family structures — swapping the backend is a config change because both satisfy the same `VectorIndexLike` protocol.
3. **It is _not_ faster here, and the project says so.** At 10k, FAISS is slower (0.4062 vs 0.3793 ms); at 50k/512-dim still slower (6.764 vs 5.044 ms). The benchmark reports the crossover rather than assuming it.

**Interview trap to avoid:** don't say "FAISS is faster." Say "at our scale FAISS buys memory, not speed — the speed win appears only with approximate structures beyond exact flat search."

---

### 4. FAISS versus NumPy — when would you pick each?

**✅ Both implemented, selectable via `SCA_VECTOR_INDEX_BACKEND`**

| Concern             | `VectorIndex` (NumPy)                                        | `FaissVectorIndex` (FAISS)         |
| ------------------- | ------------------------------------------------------------ | ---------------------------------- |
| Storage             | `float64`, capacity-doubling matrix                          | `float32`, `IndexFlatIP`           |
| Similarity          | Exact dot product on unit vectors                            | Exact inner product                |
| Top-k               | `np.argpartition` → O(n) selection                           | FAISS search, `k + 64` over-fetch  |
| Tie-break           | `(-score, id)` ascending id, incl. ties at the k-th boundary | Same, guaranteed by the over-fetch |
| Scores              | Clipped to `[-1,1]`                                          | Clipped to `[-1,1]`                |
| Speed @10k          | **0.3793 ms**                                                | 0.4062 ms                          |
| Memory @10k (512-d) | 39.06 MB                                                     | **19.53 MB**                       |

**Pick NumPy when** the catalogue is under ~50k vectors and latency matters — it's simpler, has no extra dependency, and is measurably faster.

**Pick FAISS when** footprint matters, or when you're about to move to approximate search.

**The detail that impresses:** both are _exact_, so for a given encoder the quality metrics must be **byte-identical** — and they are (`histogram+numpy` and `histogram+faiss` both report 0.3210 / 0.2751 / 0.1529). That's used as a built-in correctness signal: if they ever diverged, something broke.

**Why the `k + 64` over-fetch?** FAISS decides its own k-th boundary, which would make the ascending-id tie-break nondeterministic. Pulling 64 extra candidates and sorting afterwards reproduces the NumPy path's documented contract exactly.

---

### 5. Cosine similarity versus Euclidean distance?

**✅ Implemented — cosine everywhere, and here's why it's equivalent here**

Every vector from both encoders is **L2-normalised to unit length**. For unit vectors:

```
cosine(a, b) = a·b / (‖a‖‖b‖) = a·b          (‖a‖ = ‖b‖ = 1)
‖a − b‖²    = 2 − 2(a·b)                        (parallelogram law)
```

So the two induce **the same ranking** — cosine is a monotonic function of Euclidean distance on the unit sphere. The implementation therefore uses the dot product, which is cheaper: `matrix @ query` with `np.argpartition`, no square roots at query time.

Consequences worth mentioning:

- **Inner product _is_ cosine here**, which is why FAISS's `IndexFlatIP` (inner product) and NumPy's dot product return comparable scores.
- **Scores are clipped to `[-1, 1]`** in both backends — a numerical guard, since float error can push a theoretical 1.0 to 1.0000000002.
- **Where you _would_ need Euclidean:** if vectors weren't normalised (e.g. raw bag-of-words counts), magnitude would leak into the ranking. L2-normalisation is what removes it.

---

### 6. How does embedding caching work?

**✅ Implemented — `CachedImageEncoder` in `app/ml/image_encoder.py`**

A wrapper around any encoder that persists vectors to disk:

```
cache path = artifacts/embeddings/<encoder.key>/<sha256(bytes)>.npy
```

- **On hit:** `np.load` and return — the model never runs. `encode_many()` deliberately delegates per item so a hit stays a single file read.
- **On miss:** encode, then write **atomically** (temp file + `os.replace`).
- **Self-healing:** an entry with the wrong shape or non-finite values is discarded and re-encoded rather than trusted.
- **`encoder.key` is part of the path** — e.g. `clip-openai--clip-vit-base-patch32` — so switching histogram ↔ CLIP can never reuse the other model's vector, and changing the model id invalidates cleanly.

**Why it matters measurably:** encoding dominates cost (90 ms/image for CLIP vs ~1 ms search). The cache turns a rebuild into I/O for images that already exist. Note the benchmark's encoding figures are a **cold pass**; a warm rebuild re-encodes only changed bytes. (Reported as a limitation, not hidden.)

---

### 7. What is content-addressed caching, and why use it here?

**✅ Implemented — SHA-256 over the raw image bytes**

"Content-addressed" means the **key is derived from the data itself**, not from a name or an id you hope someone updates:

```
key = sha256(image bytes) + encoder.key
```

Properties that fall out structurally:

| Property                      | Why                                                                                                                                                                                            |
| ----------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **No invalidation bugs**      | If the bytes didn't change, the embedding is still correct — there is no stale entry to expire. If the bytes _did_ change, the hash changes, so the old entry is simply never looked up again. |
| **Deduplication**             | The same image uploaded twice, or reached via two product ids, is encoded once.                                                                                                                |
| **Correct under concurrency** | Two processes racing on the same key both write equivalent content; `os.replace` is atomic on POSIX and Windows, so readers see a complete array or no file.                                   |
| **Model-safe**                | Folding `encoder.key` into the path prevents the classic bug of serving a 64-dim histogram vector to a 512-dim CLIP query.                                                                     |

**The trade-off to state:** any change to the model (or to the hashing scheme) cold-starts the entire cache — correctness first, warmth second.

**Contrast for context:** the _registry_ uses a different mechanism — a DB fingerprint `(product count, interaction count, max updated_at)` — because catalogue rows aren't content-addressable. Two different invalidation problems, two appropriate mechanisms.

---

### 8. How do you evaluate a retrieval system?

**✅ Implemented — `backend/scripts/evaluate_search.py` as the single source**

The evaluation contract in this project:

1. **Ground truth is external and fixed.** For CIFAR-10, "relevant" means _same class label_, read from dataset metadata — **never produced by the model being evaluated**. Circular evaluation is the classic way retrieval benchmarks lie.
2. **Disjoint splits.** Gallery = train split (10 000), queries = test split (2 000), so **a query is never its own match**.
3. **Rank the whole gallery, score at multiple k.** `K_VALUES = (1, 3, 5, 10)`.
4. **Aggregate over all 2 000 queries** — mean, not best-case.
5. **Report a baseline.** Random P@1 = 0.1 (10 classes), so 0.3210 can be read as 3.2× better than chance rather than in a vacuum.
6. **One implementation.** The visual benchmark **imports** `precision_at_k`, `recall_at_k`, `ndcg_at_k`, `average_precision`, `_score_queries` from `evaluate_search.py` instead of reimplementing them — the two evaluators cannot drift apart.

**What I'd add for production (🚧):** multiple seeds with confidence intervals, human or attribute-based relevance on a product-domain set, and recall@k against an ANN index to measure the approximation's cost.

---

### 9. What does Precision@1 measure?

**✅ Implemented — `precision_at_k()`**

```
P@k = | R[1..k] ∩ Relevant | / k
```

At k=1 it reduces to: _is the single top-ranked item relevant?_ Averaged over 2 000 queries.

**Why it's the right headline metric for this product:** the UI's first card is what the user sees. P@1 answers "how often is the first thing we show correct?" directly — it doesn't reward a good tail.

**Measured:** histogram **0.3210**, CLIP **0.8905**, random **0.1000**.

**Its blind spot — say this unprompted:** P@1 ignores everything below rank 1 and ignores _ordering_ within the top k. Two systems with identical P@1 can differ hugely in quality, which is exactly why NDCG@10 and mAP@10 are reported alongside it. Also note P@1 **equals** NDCG@1 by construction (with one result there's nothing to discount) — the report shows 0.3210/0.3210 and 0.8905/0.8905, a useful consistency check.

---

### 10. What does NDCG@10 measure?

**✅ Implemented — `ndcg_at_k()`**

```
DCG@k  = Σ  rel(i) / log2(rank + 1)          i in 1..k
IDCG@k = Σ  1 / log2(rank + 1)               rank in 1..min(|Relevant|, k)
NDCG@k = DCG@k / IDCG@k
```

With binary relevance, a relevant item at rank 1 contributes **1.0**, rank 2 **0.631**, rank 3 **0.500**.

**Two things it adds over P@k:**

1. **Position matters.** The same relevant items ranked higher score better — P@10 treats rank 1 and rank 10 identically.
2. **Normalised to [0,1] by the ideal ranking**, so scores are comparable across queries with different numbers of relevant items.

**Measured:** NDCG@10 histogram **0.2751**, CLIP **0.8759**.

**A detail worth being able to explain:** NDCG@10 comes out _slightly higher_ than P@10 for both encoders (0.2751 vs 0.2659; 0.8759 vs 0.8722). That's not a coincidence or a bug — with ~1 000 relevant items per class, IDCG assumes a full ideal top-10, so NDCG@10 reduces to the discount-weighted hit rate over the ideal gain. Reading it: **the relevant items are marginally concentrated toward the top of the list rather than uniformly spread across it.** If they were clustered at ranks 8–10 instead, NDCG would fall _below_ P@10. Being comfortable explaining that direction is better than being surprised by it.

---

### 11. What does mAP@10 measure?

**✅ Implemented — `average_precision()`, averaged by `_score_queries()`**

```
AP@10 = ( Σ P@rank(i) for each relevant item at rank i ≤ 10 ) / min(|Relevant|, 10)
mAP   = mean of AP@10 over all queries
```

Average precision sums precision **at each position where a relevant item appears**. A system that puts a relevant item at rank 1 scores higher than one that buries it at rank 10 — _even if both return the same number of relevant items_.

**It's the most demanding of the four** because it needs **both** precision and good ordering across the whole list.

**Measured:** histogram **0.1529**, CLIP **0.8351** — a **5.46×** gap, the widest of any metric.

**Why the gap is widest here — the interpretation to give:** mAP punishes the histogram hardest because a colour histogram can surface a same-class image by luck of palette but rarely _ranks_ all its matches above non-matches. CLIP recognises the object, so its relevant items cluster at the top. Precision-only metrics hide that distinction; mAP exposes it.

**Naming note:** the report field is `map`; the UI labels it **mAP@10** because `max(K_VALUES) = 10`.

---

### 12. How do you trade off latency against retrieval quality?

**✅ Measured directly — this is the project's central result**

| Combo             |        P@1 | Mean search latency |      Encode cost |
| ----------------- | ---------: | ------------------: | ---------------: |
| histogram + numpy |     0.3210 |       **0.3793 ms** | **9.423 ms/img** |
| histogram + faiss |     0.3210 |           0.4062 ms |     9.423 ms/img |
| clip + numpy      | **0.8905** |           1.0414 ms |    90.213 ms/img |
| clip + faiss      |     0.8905 |           1.8245 ms |    90.213 ms/img |

**The counter-intuitive finding:** search is _never_ the bottleneck. Even the slowest combo answers in **1.82 ms** (~550 queries/s/core), while **encoding dominates by ~50–90×**. So the real trade-off is not "search slower for better results" — it's "pay 90 ms once per image on upload/query, then get 2.8× better P@1 on every subsequent search."

**How the project keeps the trade-off honest:**

- Quality is **identical across index backends for a given encoder** — because both are exact. Changing the index must not change the ranking, and it doesn't.
- The knob is **configuration, not code**: `SCA_IMAGE_BACKEND` and `SCA_VECTOR_INDEX_BACKEND`.
- The **active engine is reported in every response** (`SearchResponse.engine`) and read-only in `/monitoring/summary`, so nobody has to guess which trade-off is live.

**What's deliberately not done (🚧):** no quality/latency curve over a recall knob — that requires an ANN index first.

---

### 13. CPU versus GPU inference?

**✅ CPU-only today, by design — GPU is 🚧**

Current state, verbatim from the report's environment block: `torch 2.16.0+cpu`, `cuda_available: false`, `torch_cuda_available: false`, **8 logical cores**, peak RSS **1420.59 MB**, whole benchmark **1339.8 s**.

**Why CPU-first was the right call here:**

1. **Portability.** The demo, tests and CI run anywhere — no driver, no CUDA wheel, no GPU bill. CLIP ViT-B/32 is small enough that CPU inference is usable.
2. **The bottleneck is measured, not assumed.** At 90 ms/image CPU, encoding 10 000 images takes ~15 min — acceptable for an offline build and for interactive single-image queries.
3. **Batching already exists.** `CLIP_BATCH_SIZE = 64` under `torch.inference_mode()`. The path to GPU is largely operational: move the model to `cuda`, move batches with them, set `SCA_ML_TORCH_NUM_THREADS` aside in favour of device selection. 🚧

**What I'd measure before claiming a win (🚧):** GPU throughput at realistic batch sizes, the host→device transfer cost per single-image query (which can erase the gain for k=1), and whether the _cache_ already makes the question moot for repeated images.

**A nuance to raise:** for a **single** query image, GPU often loses to CPU because kernel launch + transfer overhead exceeds ~90 ms of compute. GPU wins on _throughput_ (batched gallery builds), not _latency_ (interactive queries) — and the expensive path here is the gallery build, which is offline.

---

### 14. What are the scalability limitations?

**✅ Known and documented — `docs/architecture.md` §10**

| Limitation                     | Concretely                                                                                             | Why it exists                                                  |
| ------------------------------ | ------------------------------------------------------------------------------------------------------ | -------------------------------------------------------------- |
| **Process-local registry**     | Each worker holds its own index + embedding cache; N workers = N copies of memory and N warm-up builds | The registry is an in-process `_Snapshot`, deliberately simple |
| **Rebuild is O(n) on refresh** | A fingerprint change re-walks the catalogue (cache hits make it I/O-bound, not compute-bound)          | Correctness-first invalidation; no persisted index             |
| **Exact search only**          | Cost is O(n·d) per query — linear in catalogue size                                                    | Exactness chosen deliberately at 10k–50k; no ANN knob to tune  |
| **Single-node SQLite**         | Fine for a demo catalogue; concurrent writers will contend                                             | Demo-scale persistence with a full Alembic path                |
| **Encoding dominates**         | 90 ms/image CLIP, CPU-only                                                                             | No GPU path yet; mitigated by the content-addressed cache      |

**Numbers that bound it:** at 50k × 512-dim, exact search is **5.044 ms** (NumPy) and the index is **195.31 MB** (97.66 MB FAISS). Extrapolating linearly, 1M vectors would be ~100 ms/query and ~4 GB — that's the point where exact scan stops being acceptable and ANN becomes necessary.

**What I'd do first, in order (🚧):**

1. **Persist the index** — startup becomes O(1) instead of O(n).
2. **HNSW/IVF behind the same `VectorIndexLike` protocol** — the abstraction already isolates it; add a _measured_ recall-vs-latency curve rather than a guess.
3. **Move the registry out of process memory** (shared store or single index service) so workers stop duplicating it.

---

### 15. What would you improve for production?

**✅ What already exists to build on** — 12-gate CI (ruff, mypy, alembic, pip-audit, ≥80% coverage both sides, Prettier/ESLint/tsc, production build, optional Playwright), a uniform error envelope, rate limiting (600/min), optional API key, upload validation (size + extension + MIME + magic bytes), path-traversal guards, request IDs, and an atomic snapshot concurrency model.

**🚧 Roadmap, ordered by leverage:**

| #   | Improvement                               | Why it's next                                                                                                                                                |
| --- | ----------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| 1   | **Persist embeddings/index**              | Removes the O(n) warm-up; today every restart re-derives state                                                                                               |
| 2   | **HNSW/IVF with measured recall@k**       | The unlock for catalogues beyond ~10⁶ vectors; must ship with its own evaluation, not a claim                                                                |
| 3   | **Product-domain benchmark**              | CIFAR-10 class labels are a **proxy** for relevance; a real catalogue needs human or attribute-based judgements                                              |
| 4   | **Statistical rigour**                    | Multiple seeds, confidence intervals, significance tests — currently a single run at seed 7 with no error bars                                               |
| 5   | **GPU inference**                         | Batched gallery builds; measure whether k=1 interactive queries actually benefit                                                                             |
| 6   | **Sentence-transformers semantic search** | `sentence-transformers` is already in `requirements-ml.txt` and `ENGINE_TFIDF = "tfidf"` is named as the current engine — but **only TF-IDF is wired up** 🚧 |
| 7   | **Multi-modal query API**                 | CLIP's text tower is unused by the endpoints; text→image would reuse the same index                                                                          |
| 8   | **Horizontal scaling**                    | Registry is process-local; needs a shared vector store                                                                                                       |

**The answer that lands:** _"I'd start with #3, not #1."_ A more scalable index on a benchmark whose relevance labels don't match the domain optimises the wrong thing — measurement before mechanism.

---

## Quick-recall sheet

**The four headline numbers:** P@1 **0.3210 → 0.8905** · NDCG@10 **0.2751 → 0.8759** · mAP@10 **0.1529 → 0.8351** · encode **9.423 → 90.213 ms/img**

**The two counter-intuitive facts:** FAISS is **slower** here but uses **half the memory** · search (**≤1.82 ms**) is never the bottleneck, **encoding is** (~90 ms)

**The correctness signal:** identical quality across index backends, because both are exact.

**The honesty line:** _CIFAR-10, class-label relevance, CPU-only, one seed — these results do not generalise to a production catalogue, and the project says so._

**Files to be able to point at:**

| Topic          | File                                                                  |
| -------------- | --------------------------------------------------------------------- |
| Encoders       | `backend/app/ml/image_encoder.py`, `backend/app/ml/image_features.py` |
| Indexes        | `backend/app/ml/vector_index.py`                                      |
| Cache/registry | `backend/app/ml/registry.py`                                          |
| Metrics        | `backend/scripts/evaluate_search.py`                                  |
| Benchmark      | `backend/scripts/benchmark_visual_search.py`                          |
| Benchmark UI   | `frontend/src/components/BenchmarkSection.tsx`                        |
| Gates          | `scripts/test-all.mjs`                                                |
