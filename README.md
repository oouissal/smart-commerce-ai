# Smart Commerce AI

**An image-retrieval research platform with pluggable encoders, interchangeable vector indexes, and an honest, reproducible CIFAR-10 benchmark.**

Upload a product photo, get back visually similar products ranked by cosine similarity. Behind it sits a FastAPI service that lets you swap the _encoder_ (deterministic histogram ↔ CLIP ViT-B/32) and the _index_ (NumPy ↔ FAISS) independently, measure what each combination actually costs in quality, latency and memory, and read the numbers straight off a benchmark report instead of a marketing claim.

<p align="center">
  <img src="docs/screenshots/dashboard.png" alt="Smart Commerce AI dashboard showing live KPIs and the completed visual search benchmark" width="850">
</p>

![CI](https://github.com/oouissal/smart-commerce-ai/actions/workflows/ci.yml/badge.svg)
![Python 3.13](https://img.shields.io/badge/python-3.13-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.170-009688?logo=fastapi&logoColor=white)
![React 19](https://img.shields.io/badge/React-19-61DAFB?logo=react&logoColor=black)

---

## Table of contents

1. [Problem statement](#1-problem-statement)
2. [Solution and key capabilities](#2-solution-and-key-capabilities)
3. [Architecture overview](#3-architecture-overview)
4. [Technology stack](#4-technology-stack)
5. [Visual search pipeline](#5-visual-search-pipeline)
6. [Encoder comparison](#6-encoder-comparison)
7. [Indexing and caching strategy](#7-indexing-and-caching-strategy)
8. [API overview](#8-api-overview)
9. [Installation and setup](#9-installation-and-setup)
10. [Running the backend and frontend](#10-running-the-backend-and-frontend)
11. [Testing](#11-testing)
12. [Benchmark methodology and real results](#12-benchmark-methodology-and-real-results)
13. [Engineering decisions and trade-offs](#13-engineering-decisions-and-trade-offs)
14. [Future improvements](#14-future-improvements)

---

## 1. Problem statement

Visual similarity is not the same as colour similarity, and neither is the same as semantic similarity. A naive "find similar products" feature usually fails in one of three ways:

- **It conflates appearance with meaning.** Two red objects are not similar just because they are both red; a red mug and a red sports car are unrelated.
- **It hard-codes one representation.** Once an embedding model is baked into the index, changing it means rebuilding everything, and nobody can say what the switch was worth.
- **It reports no numbers.** Retrieval quality is asserted rather than measured, so there is no way to tell whether a change helped.

This project treats those as engineering problems with measurable answers:

| Question                                           | How this project answers it                                                                                                                       |
| -------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------- |
| Is CLIP worth its latency over a colour histogram? | Both are benchmarked on the same disjoint CIFAR-10 split — **P@1 0.8905 vs 0.3210** at **1.04 ms vs 0.38 ms** per query                           |
| Does FAISS beat NumPy?                             | Measured at 10 k and at 50 k vectors: FAISS uses **half the memory**, and at 50 k vectors it is _slower_ — the crossover is reported, not assumed |
| Did anything regress?                              | A 12-gate suite runs lint, types, migrations, dependency audit, coverage and E2E on every push                                                    |

---

## 2. Solution and key capabilities

**Two encoders, two indexes, one contract.** Every encoder produces L2-normalised unit vectors; every index accepts `(id, vector)` and returns top-`k` `(id, score)` sorted by descending score with ascending id as a deterministic tie-break. Swapping either side is a configuration change, not a code change.

| Capability                            | Detail                                                                                                                                                   |
| ------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Visual search**                     | `POST /api/v1/search/visual` — upload an image, get ranked products with cosine scores                                                                   |
| **Text search**                       | `POST /api/v1/search/semantic` — TF-IDF cosine over product documents, with relational filters applied _before_ ranking                                  |
| **Pluggable encoders**                | `SCA_IMAGE_BACKEND=auto \| histogram \| clip`                                                                                                            |
| **Pluggable indexes**                 | `SCA_VECTOR_INDEX_BACKEND=auto \| numpy \| faiss`                                                                                                        |
| **Content-addressed embedding cache** | SHA-256 of image bytes → on-disk `.npy`; only genuinely changed images are ever re-encoded                                                               |
| **Reproducible benchmark**            | `backend/scripts/benchmark_visual_search.py` measures quality, latency, build time, memory and peak RSS into a JSON report                               |
| **Transparent API surface**           | Every error uses one envelope `{"error": {code, message, details}}`; the active encoder and index are reported read-only in `/api/v1/monitoring/summary` |
| **Full-stack observability**          | Dashboard renders live KPIs, the benchmark report, category breakdowns, price statistics and pipeline state — no hard-coded numbers                      |

**What deliberately does _not_ exist:** no approximate nearest-neighbour index, no GPU inference, no fabricated metrics. Where a number appears, it came from the API.

---

## 3. Architecture overview

```mermaid
flowchart LR
    U["User / Browser"] --> FE["React 19 SPA<br/>Vite · TypeScript"]
    FE -->|"POST /api/v1/search/visual<br/>(multipart image)"| API["FastAPI<br/>validation · error envelope"]

    API --> RE["MLRegistry<br/>atomic snapshot cache"]
    RE --> ENC{"Encoder"}
    ENC --> H["HistogramEncoder<br/>64-dim"]
    ENC --> C["ClipEncoder<br/>512-dim"]

    H & C --> CACHE["CachedImageEncoder<br/>SHA-256 → .npy"]
    CACHE --> IDX{"Vector index"}
    IDX --> NP["VectorIndex<br/>NumPy float64"]
    IDX --> FA["FaissVectorIndex<br/>IndexFlatIP float32"]

    NP & FA --> RANK["Top-k by cosine<br/>id ascending tie-break"]
    RANK --> RES["SearchResponse<br/>results · count · engine"]
    RES --> FE

    DB[("SQLite + Alembic")] --> RE
    B["benchmark_visual_search.py"] --> RPT[("JSON report")]
    RPT --> API
    B --> Q["Quality · Latency · Memory"]
```

The data plane and the measurement plane are separate: the API serves the catalogue, while the benchmark script is an offline consumer that writes a report the API only _reads_.

Full detail, including the concurrency model and cache-invalidation flow: **[docs/architecture.md](docs/architecture.md)**.

---

## 4. Technology stack

### Backend

| Layer            | Choice                       | Version               |
| ---------------- | ---------------------------- | --------------------- |
| Web framework    | FastAPI + Starlette          | 0.170.2 / 1.11.2      |
| Server           | Uvicorn                      | 0.34.0                |
| ORM / migrations | SQLAlchemy 2.0 + Alembic     | 2.0.36 / 1.14.0       |
| Validation       | Pydantic + pydantic-settings | 2.10.4 / 2.7.1        |
| Numerics         | NumPy, pandas, scikit-learn  | 2.2.1 / 2.2.3 / 1.6.0 |
| Imaging          | Pillow                       | 13.0.0                |
| Persistence      | SQLite                       | —                     |

Optional ML extras (`backend/requirements-ml.txt`): **torch 2.16.0 (CPU)**, **transformers 5.27.1**, **sentence-transformers 6.3.0**, **faiss-cpu 1.16.1**.

> The core install runs the histogram encoder and NumPy index with no ML dependencies at all. CLIP and FAISS are opt-in and degrade loudly — never silently.

### Frontend

| Layer      | Choice                                      | Version   |
| ---------- | ------------------------------------------- | --------- |
| UI         | React + React DOM                           | 19.1      |
| Routing    | React Router                                | 7.6       |
| Build      | Vite + TypeScript                           | 6.3 / 5.8 |
| Unit tests | Vitest + Testing Library + jsdom            | 5.1       |
| E2E        | Playwright (Chromium, real API, no mocking) | 1.52      |
| Quality    | ESLint 9, Prettier 3.5                      | —         |

### Quality gates

`scripts/test-all.mjs` runs **12 gates**: ruff lint · ruff format · mypy · alembic upgrade · alembic drift · pip-audit · pytest ≥80 % · eslint · tsc · prettier · vitest coverage ≥80 % · production build. An optional `--e2e` flag adds Playwright.

---

## 5. Visual search pipeline

```mermaid
flowchart TD
    A["Upload<br/>JPEG / PNG / WebP ≤ 5 MiB"] --> B["Validate<br/>extension + MIME + magic bytes"]
    B --> C["Decode to RGB<br/>Pillow"]
    C --> D["Encode with the SAME encoder<br/>that built the index"]
    D --> E{"Cache lookup<br/>SHA-256(bytes) + encoder key"}
    E -->|hit| F["Load .npy from disk"]
    E -->|miss| G["Run encoder"]
    G --> H["Atomic write<br/>tmp → os.replace"]
    F --> I["L2-normalise → unit vector"]
    H --> I
    I --> J["index.search(query, k=limit)"]
    J --> K["Map ids → products"]
    K --> L["SearchResponse<br/>results, count, engine"]
```

Three properties are enforced rather than assumed:

1. **Query and catalogue always use the same encoder.** The query is embedded by `MLRegistry.encode_visual()`, which returns the very encoder that produced the index — so dimensions can never mismatch.
2. **Validation happens before any ML work.** Size limit, extension, declared MIME type and decoded magic bytes are checked first; a `.txt` file never reaches the model.
3. **The endpoint is deliberately synchronous.** Decoding and embedding are CPU-bound, so FastAPI runs it in its threadpool instead of blocking the event loop — the opposite of what a naïve `async def` would do.

---

## 6. Encoder comparison

|                | **HistogramEncoder**                                        | **ClipEncoder**                                                         |
| -------------- | ----------------------------------------------------------- | ----------------------------------------------------------------------- |
| Source         | `backend/app/ml/image_features.py`                          | `backend/app/ml/image_encoder.py`                                       |
| Dimensionality | **64**                                                      | **512**                                                                 |
| Construction   | 16 bins × 3 RGB channels + 16 gradient-orientation bins     | CLIP ViT-B/32 projection head                                           |
| Input handling | Resize to 128×128 (bilinear)                                | `CLIPProcessor` resize/crop to 224×224                                  |
| Normalisation  | Each block L2-normalised, concatenated, L2-normalised again | Output L2-normalised; zero/non-finite vectors rejected                  |
| Dependencies   | NumPy + Pillow only                                         | torch + transformers (~600 MB weights, downloaded once)                 |
| Runtime        | ~**9.4 ms** per gallery image                               | ~**90.2 ms** per gallery image                                          |
| Availability   | Always                                                      | Requires `requirements-ml.txt`; `auto` falls back with a logged warning |
| Semantics      | Colour and edge _texture_                                   | Learned visual _concepts_                                               |

**The histogram encoder is not a toy placeholder.** It is a deterministic, dependency-free baseline that makes the CLIP result interpretable: without it, "P@1 = 0.8905" has no reference point. Its **0.3210** against a **0.1 random baseline** shows it does capture real signal — just far less of it.

`build_image_encoder()` implements the selection policy:

| `SCA_IMAGE_BACKEND` | Behaviour                                                                     |
| ------------------- | ----------------------------------------------------------------------------- |
| `histogram`         | Always the deterministic encoder                                              |
| `clip`              | CLIP, or a `RuntimeError` naming the exact install command                    |
| `auto` _(default)_  | CLIP when dependencies and weights load, otherwise histogram + logged warning |

CLIP weight loading is memoised **for success and failure alike**, so a broken model configuration costs one attempt per process instead of one per index rebuild.

---

## 7. Indexing and caching strategy

### Two index backends, one contract

|                         | **VectorIndex** (NumPy)                       | **FaissVectorIndex** (FAISS)              |
| ----------------------- | --------------------------------------------- | ----------------------------------------- |
| Structure               | Dense `float64` matrix, capacity doubling     | `IndexFlatIP`, `float32`                  |
| Similarity              | Exact — `matrix @ query`                      | Exact — brute-force inner product         |
| Top-k                   | `np.argpartition` → O(n) selection            | FAISS search, over-fetching 64 candidates |
| Tie-breaking            | Ascending id, incl. ties at the k-th boundary | Same, guaranteed by the over-fetch        |
| Score range             | Clipped to `[-1, 1]`                          | Clipped to `[-1, 1]`                      |
| Memory (64-dim × 10 k)  | 4.88 MB                                       | 2.44 MB                                   |
| Memory (512-dim × 10 k) | 39.06 MB                                      | 19.53 MB                                  |

Both are **exact** indexes. There is no ANN structure here — which is the honest choice at 10 k vectors, and the benchmark shows exactly where that stops being cheap (see §12).

Because both vectors are L2-normalised, the inner product _is_ cosine similarity, so both backends return comparable scores.

### Content-addressed embedding cache

```mermaid
flowchart LR
    B["Image bytes"] --> S["SHA-256"]
    S --> K["key = sha256 + encoder.key<br/>e.g. clip-openai--clip-vit-base-patch32"]
    K --> P["artifacts/embeddings/&lt;key&gt;/&lt;digest&gt;.npy"]
    P -->|exists & valid shape & finite| HIT["Return cached vector<br/>model never runs"]
    P -->|miss / corrupt| MISS["Encode → atomic write<br/>tmp file + os.replace"]
```

Design points that matter:

- **The encoder key is part of the cache path**, so switching histogram ↔ CLIP can never reuse a vector from the other model, and changing the model id invalidates cleanly.
- **Writes are atomic.** A concurrent rebuild never observes a half-written array; a crashed write leaves a `.tmp` file, not a corrupt `.npy`.
- **Corruption is self-healing.** A cache entry with the wrong shape or non-finite values is discarded and re-encoded rather than trusted.
- **Cache hits skip the model entirely** — `encode_many()` deliberately delegates per-item so a hit costs one `np.load`.

### Registry cache invalidation

Derived structures live in one immutable `_Snapshot` swapped in atomically, so a reader never sees a new visual index paired with an old recommender. Freshness is checked two ways: an explicit `mark_dirty()` after API writes, and a cheap DB fingerprint `(product count, interaction count, max updated_at)` that also picks up ETL writes made outside the API. The fingerprint is captured **before** the data is read — capturing it after could pin a newer fingerprint onto older data and treat it as fresh forever.

---

## 8. API overview

All business routes are mounted under **`/api/v1`** with an identical legacy alias at `/api` (hidden from the OpenAPI document). Health probes stay unauthenticated at `/api/health` and `/api/v1/health`. Interactive docs: **`/api/docs`**.

| Method              | Endpoint                                    | Purpose                                                                       |
| ------------------- | ------------------------------------------- | ----------------------------------------------------------------------------- |
| GET                 | `/health`, `/health/ready`                  | Liveness and readiness probes                                                 |
| GET                 | `/products`                                 | Paginated catalogue (`page`, `page_size`, `search`, `category`, price bounds) |
| GET                 | `/products/categories`                      | Distinct categories                                                           |
| GET                 | `/products/{id}`                            | Single product                                                                |
| POST / PUT / DELETE | `/products[/{id}]`                          | Catalogue mutation                                                            |
| POST                | `/search/semantic`                          | TF-IDF cosine text search                                                     |
| POST                | `/search/visual`                            | Image upload → ranked visual matches                                          |
| GET                 | `/images/{product_id}`                      | Product image bytes                                                           |
| GET                 | `/recommendations[/{user_id}]`              | Collaborative recommendations                                                 |
| POST                | `/price/predict`                            | Gradient-boosting price estimate                                              |
| POST / GET          | `/pricing/simulate`, `/pricing/simulations` | Pricing what-if simulation                                                    |
| GET                 | `/analytics/summary`                        | Category breakdown, price stats, top-rated                                    |
| GET                 | `/monitoring/summary`                       | Pipeline state + active encoder/index backends                                |
| GET                 | `/monitoring/pipeline-runs`                 | Pipeline run history                                                          |
| GET                 | `/benchmark/visual-search`                  | Benchmark status and full report                                              |

### Error envelope

Every failure — validation, not-found, payload-too-large, rate-limit, internal — uses one shape:

```json
{ "error": { "code": "validation_error", "message": "…", "details": {} } }
```

The frontend never parses response bodies ad hoc; it normalises through `ApiError` in [`frontend/src/api/client.ts`](frontend/src/api/client.ts).

### Security and limits

- Optional API key (`SCA_API_KEY`), enforced by `require_api_key` only when configured
- Rate limiting: 600 requests/minute (configurable)
- Uploads: 5 MiB cap, extensions `.jpg .jpeg .png .webp`, MIME checked against extension
- Image paths resolved through `safe_image_path()` to block path traversal
- CORS restricted to the Vite dev origins by default

---

## 9. Installation and setup

### Prerequisites

- **Python 3.13+** (`requires-python = ">=3.13"`)
- **Node.js 20+**
- No GPU required — CLIP runs CPU-only

### 1. Backend

```bash
cd backend
python -m venv .venv

# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
pip install -r requirements-dev.txt      # tests, lint, types, load tests
pip install -r requirements-ml.txt       # OPTIONAL: CLIP + FAISS
```

### 2. Database and data

```bash
cd backend
alembic upgrade head                     # apply migrations
python scripts/generate_dataset.py       # build the demo catalogue
python scripts/seed_database.py          # load it into SQLite
python scripts/train_price_model.py      # train the price estimator
```

> **Nothing large is committed.** `data/` and `artifacts/` are git-ignored — the catalogue, CIFAR-10, model weights, embeddings and benchmark reports are all generated or downloaded by the scripts above.

### 3. Frontend

```bash
cd frontend
npm install
```

---

## 10. Running the backend and frontend

**Terminal 1 — API** (uvicorn on `127.0.0.1:8000`):

```bash
cd backend
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

Or, cross-platform, from `frontend/`:

```bash
node scripts/start-backend.mjs
```

**Terminal 2 — UI** (Vite on `127.0.0.1:5173`, proxies `/api` → `:8000`):

```bash
cd frontend
npm run dev
```

Open **http://127.0.0.1:5173**.

| URL              | Page                                                  |
| ---------------- | ----------------------------------------------------- |
| `/`              | Dashboard — KPIs, benchmark, architecture, live state |
| `/products`      | Catalogue with filters and pagination                 |
| `/products/{id}` | Product detail with recommendations                   |
| `/search`        | Text search                                           |
| `/search/image`  | **Visual search**                                     |
| `/price`         | Price estimate                                        |
| `/analytics`     | Category breakdown and price statistics               |

### Choosing the encoder and index

```bash
# Deterministic baseline, no ML dependencies
SCA_IMAGE_BACKEND=histogram SCA_VECTOR_INDEX_BACKEND=numpy

# CLIP embeddings over FAISS
SCA_IMAGE_BACKEND=clip SCA_VECTOR_INDEX_BACKEND=faiss
```

Defaults are `auto` for both: CLIP and FAISS when available, with a logged fallback otherwise.

---

## 11. Testing

### Everything at once

```bash
node scripts/test-all.mjs          # 12 gates
node scripts/test-all.mjs --e2e    # + Playwright
```

### Individual suites

```bash
# Backend — 681 tests, 94.21 % statement coverage
cd backend
pytest --cov=app --cov-branch --cov-report=term-missing

# Frontend — 111 tests across 16 files, 84.04 % branch coverage
cd frontend
npm run lint && npm run typecheck && npm run format:check
npm run test:coverage

# End-to-end — 7 specs against the real API, no network mocking
cd frontend
npm run e2e
```

### Test layout

| Location                     | Covers                                             |
| ---------------------------- | -------------------------------------------------- |
| `backend/tests/api/`         | Endpoint contracts, error envelope, pagination     |
| `backend/tests/ml/`          | Encoders, indexes, cache, recommender, price model |
| `backend/tests/pipelines/`   | ETL stages and validation                          |
| `backend/tests/security/`    | Upload validation, path traversal, auth            |
| `backend/tests/database/`    | Migrations and repositories                        |
| `backend/tests/performance/` | Locust load tests                                  |
| `frontend/src/**/__tests__/` | Component and page unit tests                      |
| `frontend/tests/e2e/`        | 7 Playwright specs, real backend                   |

E2E tests boot both servers via `playwright.config.ts` and assert against live API responses — for example that dashboard KPIs match `/api/v1/analytics/summary`, and that an unknown product id renders the backend's error envelope rather than a blank page.

---

## 12. Benchmark methodology and real results

> Full write-up with per-metric definitions, the scale study and limitations: **[docs/benchmark-results.md](docs/benchmark-results.md)**

### Method

- **Dataset:** CIFAR-10 · **gallery 10 000** (train split) · **queries 2 000** (test split) — _disjoint_, so a query is never its own match
- **Relevance:** same class label, taken from dataset metadata and **never model-produced**
- **Random baseline:** P@1 = **0.1** (10 classes)
- **Seed:** 7 · **k:** 10 · **Metrics:** `K_VALUES = (1, 3, 5, 10)`
- **Report:** `visual-search-bench-v1_20270101.json`, generated 2027-01-01T00:18:33Z, served read-only by `GET /api/v1/benchmark/visual-search`

### Retrieval quality

| Metric      | Histogram (64-d) | CLIP (512-d) |
| ----------- | ---------------: | -----------: |
| **P@1**     |           0.3210 |   **0.8905** |
| P@3         |           0.2923 |   **0.8823** |
| P@5         |           0.2772 |   **0.8797** |
| P@10        |           0.2659 |   **0.8722** |
| **NDCG@10** |           0.2751 |   **0.8759** |
| NDCG@5      |           0.2862 |   **0.8818** |
| **mAP@10**  |           0.1529 |   **0.8351** |
| R@10        |           0.0027 |   **0.0087** |

### Latency, build time and index footprint

| Combo             | Mean search latency | Index build | Structural index |
| ----------------- | ------------------: | ----------: | ---------------: |
| histogram + numpy |       **0.3793 ms** |     0.115 s |          4.88 MB |
| histogram + faiss |           0.4062 ms |     0.153 s |      **2.44 MB** |
| clip + numpy      |           1.0414 ms | **0.192 s** |         39.06 MB |
| clip + faiss      |           1.8245 ms |     0.223 s |     **19.53 MB** |

### Encoding cost (one-off, per image)

| Encoder   | Dim | Gallery (10 000) |     Per image | Queries (2 000) |     Per image |
| --------- | --: | ---------------: | ------------: | --------------: | ------------: |
| histogram |  64 |         94.228 s |  **9.423 ms** |        17.493 s |  **8.747 ms** |
| clip      | 512 |        902.125 s | **90.213 ms** |       100.442 s | **50.221 ms** |

### What the numbers say

- **CLIP is ~2.8× more accurate at P@1** (0.8905 vs 0.3210) and **~3.1× more expensive to encode** (90.2 vs 9.4 ms/image). Quality here dominates latency: at 1.04 ms per query, search is never the bottleneck — encoding is.
- **At 10 k vectors FAISS is _slower_ than NumPy** (0.4062 vs 0.3793 ms) while using **half the memory** (2.44 vs 4.88 MB). FAISS earns its keep on footprint first, speed later.
- **The 50 k scale study confirms it:** at 512-dim, FAISS searches in 6.764 ms vs NumPy's 5.044 ms — still slower — but at **97.66 MB vs 195.31 MB**.
- **Peak RSS 1 420.59 MB, wall clock 1 339.8 s (22.3 min)** for the whole run.

**These results are specific to CIFAR-10 with class-label relevance.** They do not generalise to arbitrary product catalogues, and the benchmark makes no such claim.

---

## 13. Engineering decisions and trade-offs

| Decision                                      | Why                                                                                     | What it costs                                                                                   |
| --------------------------------------------- | --------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------- |
| **Exact search, no ANN**                      | At 10 k–50 k vectors, brute force is fast enough and _exact_ — no recall@k knob to tune | Linear in n; an ANN index is needed beyond ~10⁶ vectors                                         |
| **Histogram encoder kept alongside CLIP**     | A dependency-free deterministic baseline makes the CLIP number interpretable            | Two code paths to maintain                                                                      |
| **`auto` fallback with a warning**            | The demo must run on a laptop with no ML stack                                          | Risk of silently running the weaker encoder — mitigated by reporting `engine` in every response |
| **Sync `visual_search` endpoint**             | Image decode + embed is CPU-bound; FastAPI's threadpool keeps the event loop free       | Tied to worker count under load                                                                 |
| **Cache keyed on content hash + encoder key** | Correctness first: stale vectors are impossible by construction                         | A model change cold-starts the whole cache                                                      |
| **Immutable `_Snapshot` swapped atomically**  | Readers never observe a torn build (new index + old recommender)                        | A rebuild allocates a fresh structure                                                           |
| **Fingerprint captured before reading**       | Prevents pinning a newer fingerprint onto older data                                    | One extra cheap aggregate query per TTL window                                                  |
| **Tie-break by ascending id everywhere**      | Reproducible rankings and testable snapshots                                            | FAISS must over-fetch 64 candidates to honour it                                                |
| **`float64` NumPy / `float32` FAISS**         | NumPy keeps full precision; FAISS halves memory                                         | Scores can differ between backends by ~1e-7                                                     |
| **No licence file**                           | Not chosen yet — nothing to claim                                                       | Reuse terms are undefined                                                                       |

---

## 14. Future improvements

**Implemented-but-unfinished**

- **Sentence-transformers semantic search.** `sentence-transformers` is already in `requirements-ml.txt` and `ENGINE_TFIDF = "tfidf"` is named as the current engine, but only TF-IDF is wired up.
- **Benchmark report lifecycle.** Reports are regenerated locally and git-ignored; there is no retention or archival policy.

**Not implemented — genuine future work**

- **Approximate nearest neighbours** (HNSW / IVF) once the catalogue passes ~10⁶ vectors, with a measured recall-vs-latency curve rather than a guess.
- **GPU inference.** `cuda_available: false` throughout; batching already exists (`CLIP_BATCH_SIZE = 64`), so the path is mostly operational.
- **Embedding persistence.** Vectors are rebuilt from the catalogue on snapshot refresh; a persisted index would make startup O(1) instead of O(n).
- **Multi-modal retrieval.** CLIP enables text→image search; only image→image is exposed today.
- **Benchmark on a product-domain dataset.** CIFAR-10 class labels are a proxy for relevance; a real catalogue needs human or attribute-based judgements.
- **Horizontal scaling.** The registry is process-local; multiple workers each hold their own index and cache.

---

## Screenshots

Captured from the running application (Chromium, 1440×900) — not mockups.

|                                                                                                     |                                                                              |
| --------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------- |
| **Dashboard** — live KPIs, the completed benchmark, retrieval architecture, top categories/products | [`docs/screenshots/dashboard.png`](docs/screenshots/dashboard.png)           |
| **Benchmark** — retrieval quality, encoding cost, 50k scale check                                   | [`docs/screenshots/benchmark.png`](docs/screenshots/benchmark.png)           |
| **Text search** — TF-IDF results with live count                                                    | [`docs/screenshots/text-search.png`](docs/screenshots/text-search.png)       |
| **Image search** — upload state with drop zone                                                      | [`docs/screenshots/image-search.png`](docs/screenshots/image-search.png)     |
| **Visual search results** — 12 products ranked by cosine score with the active engine badge         | [`docs/screenshots/search-results.png`](docs/screenshots/search-results.png) |
| **Product detail** — pricing, recommendations                                                       | [`docs/screenshots/product-detail.png`](docs/screenshots/product-detail.png) |

---

## Repository layout

```
smart-commerce-ai/
├── backend/
│   ├── app/
│   │   ├── api/            # 9 routers: products, search, price, benchmark, …
│   │   ├── ml/             # encoders, vector index, registry, recommender, price model
│   │   ├── pipeline/       # ETL: extract → transform → validate → load
│   │   ├── config.py       # pydantic-settings, SCA_* env vars
│   │   └── main.py         # app factory, routes, error handlers
│   ├── alembic/            # 2 migrations
│   ├── scripts/            # benchmark, evaluation, dataset, seeding
│   └── tests/              # 681 tests
├── frontend/
│   ├── src/
│   │   ├── components/     # BenchmarkSection, ArchitecturePanel, ProductCard, …
│   │   ├── pages/          # Dashboard, Products, Search, ImageSearch, Price, Analytics
│   │   └── api/client.ts   # ApiError normalisation
│   └── tests/e2e/          # 7 Playwright specs
├── docs/                   # architecture, benchmark results, demo, interview prep
├── scripts/test-all.mjs    # 12-gate suite
└── .github/workflows/ci.yml
```

---

## Further reading

| Document                                                       | Contents                                                       |
| -------------------------------------------------------------- | -------------------------------------------------------------- |
| [docs/architecture.md](docs/architecture.md)                   | Full system diagram, request lifecycle, concurrency model      |
| [docs/benchmark-results.md](docs/benchmark-results.md)         | Metric definitions, complete results, scale study, limitations |
| [docs/demo-script.md](docs/demo-script.md)                     | 2–3 minute live demonstration script                           |
| [docs/interview-preparation.md](docs/interview-preparation.md) | 15 technical questions with deep answers                       |
