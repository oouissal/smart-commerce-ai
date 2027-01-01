# Benchmark Results — Visual Search

**Report:** `visual-search-bench-v1_20270101.json`
**Generated:** 2027-01-01T00:18:33Z
**Served by:** `GET /api/v1/benchmark/visual-search` (status `completed`)
**Produced by:** [`backend/scripts/benchmark_visual_search.py`](../backend/scripts/benchmark_visual_search.py)

> Every number on this page was read from that report through the live API. Nothing is estimated, rounded up, or carried over from another run.

---

## 1. What was measured

| Parameter            | Value                                                                     |
| -------------------- | ------------------------------------------------------------------------- |
| Dataset              | **CIFAR-10**                                                              |
| Gallery              | **10 000** images — _train split_                                         |
| Queries              | **2 000** images — _test split_                                           |
| Split relationship   | **Disjoint** — a query is never its own match                             |
| Classes              | **10**                                                                    |
| Relevance definition | **Same class label**, taken from dataset metadata, _never model-produced_ |
| Random baseline P@1  | **0.1** (10 classes)                                                      |
| `k` values           | 1, 3, 5, 10 (`K_VALUES = (1, 3, 5, 10)`)                                  |
| Seed                 | 7                                                                         |
| Scale study          | 50 000 random unit vectors                                                |

### Environment

| Component         | Value                                            |
| ----------------- | ------------------------------------------------ |
| Python            | 3.13.7                                           |
| Platform          | Windows 11 (10.0.26300)                          |
| CPU               | Intel64 Family 6 Model 189 · **8 logical cores** |
| NumPy             | 2.2.1                                            |
| PyTorch           | 2.16.0+**cpu** (`cuda_available: false`)         |
| transformers      | 5.27.1                                           |
| FAISS             | installed                                        |
| CLIP dependencies | installed                                        |
| **Peak RSS**      | **1 420.59 MB**                                  |
| **Wall clock**    | **1 339.8 s (22.3 min)**                         |

---

## 2. Metric definitions

All metric functions live in a single file — [`backend/scripts/evaluate_search.py`](../backend/scripts/evaluate_search.py) — which the benchmark _imports_ rather than duplicates, so the two evaluators cannot drift apart.

For a query with retrieved ranking `R` and relevant set `Relevant`:

### Precision@k — P@k

```
P@k = | R[1..k] ∩ Relevant | / k
```

_Of the top k items returned, what fraction are relevant?_

Reported as the mean over all 2 000 queries. It answers: **"if I show the user the first k results, how often are they right?"** It penalises irrelevant items in the visible list and does not care where in the top k they appeared.

### Recall@k — R@k

```
R@k = | R[1..k] ∩ Relevant | / |Relevant|
```

_Of everything relevant, what fraction did we surface in the top k?_

Because CIFAR-10 has ~1 000 gallery items per class and k ≤ 10, recall@k is structurally tiny — **0.0027 at k=10 for histogram** means ~2.7 of the ~1 000 relevant items were found. This is expected, not a defect: with a 10 000-item gallery and 10 classes, no top-10 list can recall much of a class. It is included for completeness and should be read alongside P@k, not instead of it.

### NDCG@k

```
DCG@k  = Σ  rel(i) / log2(rank + 1)          for i in 1..k
IDCG@k = Σ  1 / log2(rank + 1)               for rank in 1..min(|Relevant|, k)
NDCG@k = DCG@k / IDCG@k
```

_How well were the relevant items ordered, relative to the best possible ordering?_

With binary relevance, a relevant item at rank 1 contributes 1.0, at rank 2 contributes 0.631, at rank 3 contributes 0.500, and so on. Unlike P@k, **position matters**: putting the same relevant items higher improves the score. Normalising by the ideal DCG puts it on `[0, 1]` so different queries are comparable.

### mAP@10

```
AP@10 = ( Σ P@rank(i) for each relevant item at rank i ≤ 10 ) / min(|Relevant|, 10)
mAP   = mean of AP@10 over all queries
```

_Across the whole top-10 list, how good was the ranking, rewarding relevant items that appear early?_

Average precision sums precision **at each position where a relevant item appears**, so a system that ranks one relevant item first scores higher than one that buries it at rank 10 — even if both return the same number of relevant items. This is the single most demanding of the four: it requires _both_ precision and good ordering. The report field is named `map`; the frontend labels it **mAP@10** because `max(K_VALUES)` is 10.

### Mean search latency

`mean_latency_ms` — the average wall-clock time of `index.search(query, k)` over all 2 000 queries, measured with `time.perf_counter()` per query. It covers **search only**, not encoding.

---

## 3. Retrieval quality

| Metric      | Histogram (64-d) | CLIP (512-d) |     Δ |
| ----------- | ---------------: | -----------: | ----: |
| **P@1**     |           0.3210 |   **0.8905** | 2.77× |
| P@3         |           0.2923 |   **0.8823** | 3.02× |
| P@5         |           0.2772 |   **0.8797** | 3.17× |
| P@10        |           0.2659 |   **0.8722** | 3.28× |
| **NDCG@1**  |           0.3210 |   **0.8905** | 2.77× |
| NDCG@3      |           0.2985 |   **0.8842** | 2.96× |
| NDCG@5      |           0.2862 |   **0.8818** | 3.08× |
| **NDCG@10** |           0.2751 |   **0.8759** | 3.18× |
| **mAP@10**  |           0.1529 |   **0.8351** | 5.46× |
| R@1         |           0.0003 |   **0.0009** | 3.00× |
| R@3         |           0.0009 |   **0.0026** | 2.89× |
| R@5         |           0.0014 |   **0.0044** | 3.14× |
| R@10        |           0.0027 |   **0.0087** | 3.22× |

_Random baseline P@1 = 0.1000._

### Reading these numbers

**The histogram encoder beats random by 3.2×.** At P@1 = 0.3210 against a 0.1 baseline, a colour-and-gradient histogram does capture genuine visual signal — same-class CIFAR-10 images often share palettes and textures. It is a real baseline, not a strawman.

**CLIP is 2.8× better at P@1 and 5.5× better at mAP@10.** The gap widens as the metric gets stricter. mAP@10 is where the difference is most dramatic (0.1529 → 0.8351), because CLIP not only finds more relevant items but _orders_ them correctly — a semantic model recognises the object, while a histogram only recognises its colour distribution.

**Both encoders degrade gently as k grows.** CLIP's P@1 → P@10 falls only 0.8905 → 0.8722 (−2.1 %), meaning its top-10 list is nearly as reliable as its top-1. Histogram falls 0.3210 → 0.2659 (−17.2 %), indicating its weaker matches degrade faster as you go deeper.

**NDCG and P@1 are identical at k=1** for both encoders (0.3210 / 0.8905). That is a correctness check: with one result, discounted cumulative gain reduces exactly to precision.

---

## 4. Latency, build time and index footprint

| Combo                 | Mean search latency | Index build (10 k) | Structural index |
| --------------------- | ------------------: | -----------------: | ---------------: |
| **histogram + numpy** |       **0.3793 ms** |        **0.115 s** |          4.88 MB |
| histogram + faiss     |           0.4062 ms |            0.153 s |      **2.44 MB** |
| **clip + numpy**      |           1.0414 ms |        **0.192 s** |         39.06 MB |
| clip + faiss          |           1.8245 ms |            0.223 s |     **19.53 MB** |

_Structural index = the vector storage itself (NumPy `nbytes`, or `n × dim × 4` bytes for FAISS float32). It excludes process overhead._

### Observations

- **Search is never the bottleneck.** Even the slowest combination answers in **1.82 ms** — at that rate a single core serves ~550 queries/second. The dashboard, network and product lookup dominate end-to-end latency.
- **Quality is identical across index backends for a given encoder.** `histogram+numpy` and `histogram+faiss` report byte-identical metrics (0.3210 / 0.2751 / 0.1529), as do `clip+numpy` and `clip+faiss` (0.8905 / 0.8759 / 0.8351). **This is the expected and desirable result**: both indexes are exact, so changing the index must not change the ranking. It is a direct correctness signal.
- **FAISS halves memory, and costs latency at this scale.** 4.88 → 2.44 MB and 39.06 → 19.53 MB (exactly 2×, from float64 → float32), while search gets _slower_: 0.3793 → 0.4062 ms (+7 %) and 1.0414 → 1.8245 ms (+75 %).
- **Build time favours NumPy slightly** — FAISS adds index-construction overhead that does not pay back at 10 000 vectors.

---

## 5. Encoding cost (one-off)

| Encoder   | Dim | Gallery (10 000) |     Per image | Queries (2 000) |     Per image |
| --------- | --: | ---------------: | ------------: | --------------: | ------------: |
| histogram |  64 |         94.228 s |  **9.423 ms** |        17.493 s |  **8.747 ms** |
| clip      | 512 |        902.125 s | **90.213 ms** |       100.442 s | **50.221 ms** |

CLIP is **~9.6× more expensive per image** for the gallery pass and **~5.7× for queries**. (The query pass is faster per image for CLIP because the first batch pays one-off warm-up costs spread across only 2 000 images.)

This is where the real trade-off lives: **search costs ~1 ms, encoding costs ~90 ms.** In production, encoding happens on upload and on query; index search happens on every request. For a read-heavy workload CLIP's encoding cost is amortised over many searches, which is exactly why it is the default when available.

---

## 6. Scale study — 50 000 random unit vectors

Isolated index scaling with **no model involved**: random unit vectors, so only index behaviour is measured.

| Dim | Backend |       Build |  Mean search | Structural index |
| --: | ------- | ----------: | -----------: | ---------------: |
|  64 | numpy   | **0.570 s** | **1.025 ms** |         24.41 MB |
|  64 | faiss   |     0.692 s |     1.462 ms |     **12.21 MB** |
| 512 | numpy   | **0.935 s** | **5.044 ms** |        195.31 MB |
| 512 | faiss   |     0.998 s |     6.764 ms |     **97.66 MB** |

### What this shows

- **FAISS never wins on raw speed here.** At 50 k vectors it is still ~1.3–1.4× _slower_ than NumPy in both dimensions. `IndexFlatIP` is a brute-force scan with packing and dispatch overhead; NumPy's BLAS-backed `matmul` is extremely well optimised for this size.
- **FAISS consistently wins on memory — exactly 2×** (12.21 vs 24.41 MB, 97.66 vs 195.31 MB), purely from float32 vs float64.
- **Latency scales with dimension, not with index choice:** 64→512 dims multiplies search time ~5× for both backends (1.025 → 5.044 ms NumPy).
- **The crossover FAISS is built for lies well beyond 50 000 vectors.** Its advantage appears with IVF/HNSW-style structures on datasets where exact scan becomes O(n·d) prohibitive — not with exact flat indexes at this scale.

**Honest conclusion: at 10 k–50 k vectors on CPU, NumPy is the faster exact index and FAISS is the more compact one.** The project ships both and lets configuration decide, rather than assuming FAISS is faster because it is the industry standard.

---

## 7. Encoder trade-offs

| Dimension                  | Histogram                   | CLIP                                         |
| -------------------------- | --------------------------- | -------------------------------------------- |
| **P@1 quality**            | 0.3210                      | **0.8905**                                   |
| **Encoding cost**          | **9.423 ms/img**            | 90.213 ms/img                                |
| **Vector size**            | **64 dims**                 | 512 dims                                     |
| **Index footprint (10 k)** | **4.88 MB**                 | 39.06 MB                                     |
| **Dependencies**           | **NumPy + Pillow**          | torch + transformers + ~600 MB weights       |
| **Determinism**            | **Fully deterministic**     | Deterministic given fixed weights            |
| **Runs without network**   | **Yes**                     | First run downloads weights                  |
| **Semantic understanding** | No — colour/edge statistics | **Yes** — learned concepts                   |
| **Failure mode**           | Never fails                 | Falls back under `auto`, raises under `clip` |

### When each is the right choice

**Choose histogram when:** you need a zero-dependency, instantly available baseline; the environment has no ML stack; explainability and determinism matter more than accuracy; or you are establishing a floor that CLIP must beat.

**Choose CLIP when:** accuracy is the product requirement; the ~90 ms/image encoding cost is acceptable (it is paid on upload/query, not per search); and ~600 MB of weights and a torch dependency are acceptable in the deployment.

The default `SCA_IMAGE_BACKEND=auto` takes CLIP when it can, so an unconfigured installation gets the accurate path — while still degrading to a working system rather than a crash.

---

## 8. Limitations

These constraints are real and should be stated alongside any number from this report.

1. **Single dataset.** Everything here is CIFAR-10 — 32×32 natural images across 10 coarse classes. **These results do not generalize to other datasets**, and certainly not to a production product catalogue with thousands of fine-grained categories.
2. **Class labels as relevance.** "Relevant" means _same CIFAR-10 class_. This is a proxy. Real product similarity is multi-faceted (style, colour, use, brand) and cannot be captured by a single categorical label.
3. **Disjoint split, but same distribution.** Gallery and queries come from the same dataset and pre-processing, so there is no domain shift between them.
4. **Exact search only.** Both indexes are brute-force. The numbers say nothing about ANN recall trade-offs, because no ANN index is implemented.
5. **CPU-only.** `cuda_available: false`. GPU latency would differ substantially — CLIP especially.
6. **One machine.** 8 logical cores, Windows 11, `Intel64 Family 6 Model 189`. Latency figures are not portable to other hardware.
7. **Warm-cache effects.** The content-addressed embedding cache means a repeat run re-encodes fewer images. Encoding timings here reflect a full cold pass; a warm rebuild would be much faster for CLIP.
8. **No error bars.** Each figure is a single run at seed 7. There is no repeated-trial variance, confidence interval, or significance test.
9. **Small k.** Only k ≤ 10 is evaluated. Behaviour at k = 50 or 100 is unmeasured.
10. **Latency is search-only.** `mean_latency_ms` excludes encoding, image decoding, database lookup and network — end-to-end request latency is higher.

---

## 9. Reproducing this run

```bash
cd backend
pip install -r requirements.txt -r requirements-ml.txt

# Full run: ~22 minutes on the machine described above
python scripts/benchmark_visual_search.py

# Useful flags
python scripts/benchmark_visual_search.py --skip-clip      # histogram only
python scripts/benchmark_visual_search.py --skip-scale     # skip the 50k study
python scripts/benchmark_visual_search.py --gallery-size 5000 --query-size 500
python scripts/benchmark_visual_search.py --torch-threads 8
```

Reports are written to `artifacts/reports/` and are **git-ignored** — committed snapshots go stale and can leak local machine information. The API reads whichever report is present and reports its status (`completed` / `running` / `failed` / `not_found`).

To view the numbers the UI is rendering:

```bash
curl -s http://127.0.0.1:8000/api/v1/benchmark/visual-search | jq '.report.combos'
```

---

## 10. Summary

| Question                                | Answer from this run                                                                              |
| --------------------------------------- | ------------------------------------------------------------------------------------------------- |
| Does CLIP beat the histogram?           | **Yes, 2.8× at P@1** (0.8905 vs 0.3210), and the gap widens for stricter metrics (5.5× at mAP@10) |
| What does CLIP cost?                    | **~9.6× encoding time**, 8× index memory, 512-dim vs 64-dim                                       |
| Does FAISS beat NumPy?                  | **Not on speed at this scale** — it is 7–75 % slower per query; it wins on memory (exactly 2×)    |
| Does the index change the ranking?      | **No** — quality is byte-identical across backends, as it must be for exact search                |
| Is search the bottleneck?               | **No** — worst case 1.82 ms/query; encoding at 90 ms/image dominates                              |
| Can these numbers be quoted as general? | **No** — CIFAR-10, class-label relevance, one CPU, single seed, no confidence intervals           |
