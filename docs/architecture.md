# System Architecture

This document describes the **actual** implementation of Smart Commerce AI. Every component named here exists in the repository and is linked to its source file; nothing is aspirational.

---

## 1. High-level system

```mermaid
flowchart TB
    subgraph CLIENT["Client"]
        U["User / Browser"]
        FE["React 19 SPA<br/>React Router · Vite<br/>frontend/src"]
    end

    subgraph EDGE["HTTP layer"]
        PROXY["Vite dev proxy<br/>/api → 127.0.0.1:8000"]
        API["FastAPI application<br/>backend/app/main.py<br/>CORS · rate limit · error envelope"]
    end

    subgraph SERVICE["Application services"]
        PRODUCTS["ProductRepository<br/>app/repositories.py"]
        REGL["MLRegistry<br/>app/ml/registry.py"]
        PRICE["PricePredictor<br/>app/ml/price_model.py"]
        REC["Recommender<br/>app/ml/recommender.py"]
        SEM["TextEmbedder<br/>TF-IDF cosine<br/>app/ml/text_embeddings.py"]
    end

    subgraph ENCODERS["Encoder layer"]
        ENC{"build_image_encoder()<br/>app/ml/image_encoder.py"}
        HIST["HistogramEncoder<br/>64-dim<br/>app/ml/image_features.py"]
        CLIP["ClipEncoder<br/>512-dim<br/>ViT-B/32 · CPU"]
        CACHE["CachedImageEncoder<br/>SHA-256 → .npy<br/>content-addressed"]
    end

    subgraph INDEXES["Index layer"]
        FACT{"create_vector_index()<br/>app/ml/vector_index.py"}
        NPI["VectorIndex<br/>NumPy float64<br/>argpartition top-k"]
        FAI["FaissVectorIndex<br/>IndexFlatIP float32"]
    end

    subgraph DATA["Persistence"]
        DB[("SQLite<br/>SQLAlchemy 2.0")]
        ALEMBIC[("Alembic<br/>2 migrations")]
        IMG[("data/images/")]
        ART[("artifacts/<br/>embeddings · models · reports")]
    end

    subgraph MEASURE["Offline measurement plane"]
        BENCH["benchmark_visual_search.py<br/>backend/scripts/"]
        EVAL["evaluate_search.py<br/>shared metric definitions"]
        RPT[("JSON report<br/>artifacts/reports/")]
    end

    U --> FE
    FE --> PROXY --> API

    API --> PRODUCTS
    API --> REGL
    API --> PRICE
    API --> REC
    API --> SEM

    REGL --> ENC
    ENC --> HIST
    ENC --> CLIP
    ENC --> CACHE
    CACHE --> ART

    REGL --> FACT
    FACT --> NPI
    FACT --> FAI

    DB --> PRODUCTS
    ALEMBIC --> DB
    IMG --> REGL

    BENCH --> EVAL
    BENCH --> RPT
    RPT --> API
```

### Two planes

| Plane                 | Path                                                                        | Direction                             |
| --------------------- | --------------------------------------------------------------------------- | ------------------------------------- |
| **Data plane**        | Browser → FastAPI → registry → encoder → index → `SearchResponse`           | Synchronous, per request              |
| **Measurement plane** | `benchmark_visual_search.py` → JSON report → `GET /benchmark/visual-search` | Offline, write-once, API only _reads_ |

The benchmark never runs inside a request. It is a separate CLI that produces a report file the API serves verbatim.

---

## 2. Request lifecycle — visual search

```mermaid
sequenceDiagram
    participant B as Browser
    participant A as FastAPI<br/>POST /search/visual
    participant R as MLRegistry
    participant E as Encoder
    participant I as Vector Index
    participant D as SQLite

    B->>A: multipart/form-data (image, limit)
    activate A
    A->>A: size ≤ 5 MiB<br/>extension + MIME + magic bytes
    A->>D: read catalogue products
    A->>R: ensure_fresh(session)
    activate R
    R->>R: fingerprint check<br/>(count, count, max updated_at)
    alt snapshot stale
        R->>D: read products + interactions
        R->>E: encode every indexed image
        E->>E: cache lookup / encode
        R->>R: build index, swap _Snapshot atomically
    end
    deactivate R
    A->>R: encode_visual(payload)
    R->>E: same encoder that built the index
    E-->>R: unit vector
    R-->>A: query vector
    A->>I: search(query, k=limit)
    I-->>A: [(product_id, cosine_score), …]
    A->>D: map ids → products
    A-->>B: SearchResponse {results, count, engine}
    deactivate A
```

Key invariants:

- **Same encoder both sides.** `encode_visual()` returns the cached encoder instance, so query and catalogue vectors are dimension-compatible _by construction_, not by convention.
- **Validation precedes ML.** A rejected file never touches Pillow or the model.
- **Sync endpoint.** `visual_search()` is `def`, not `async def` — image decode and embedding are CPU-bound and belong in FastAPI's threadpool.

---

## 3. Encoder layer

```mermaid
flowchart LR
    SRC["Image source<br/>bytes | path"] --> POL{"build_image_encoder()<br/>SCA_IMAGE_BACKEND"}

    POL -->|histogram| HE["HistogramEncoder"]
    POL -->|clip| CHK{"clip_available()<br/>torch + transformers?"}
    CHK -->|yes| GCE["get_clip_encoder()<br/>memoised singleton"]
    CHK -->|no| ERR["RuntimeError<br/>names install command"]
    POL -->|auto| AUTO{"deps + weights load?"}
    AUTO -->|yes| GCE
    AUTO -->|no| WARN["histogram + logged warning"]

    HE --> WRAP["not wrapped"]
    GCE --> WRAP2["CachedImageEncoder<br/>SHA-256 + encoder key"]
    WRAP2 --> OUT["ImageEncoder<br/>name · dim · key"]
    WRAP --> OUT
```

### HistogramEncoder — 64 dimensions

Source: [`backend/app/ml/image_features.py`](../backend/app/ml/image_features.py)

| Step           | Detail                                                                                                          |
| -------------- | --------------------------------------------------------------------------------------------------------------- |
| Decode         | Pillow → RGB; `InvalidImageError` on corrupt input                                                              |
| Resize         | 128 × 128, bilinear                                                                                             |
| Colour block   | 16 bins × 3 channels over `[0, 1]` → 48 dims, L2-normalised                                                     |
| Gradient block | `np.gradient` on greyscale → magnitude-weighted orientation histogram, 16 bins over `[0°, 180°)`, L2-normalised |
| Combine        | Concatenate (64) → L2-normalise → unit vector                                                                   |

Fully deterministic: no weights, no downloads, no randomness.

### ClipEncoder — 512 dimensions

Source: [`backend/app/ml/image_encoder.py`](../backend/app/ml/image_encoder.py)

| Step       | Detail                                                                                             |
| ---------- | -------------------------------------------------------------------------------------------------- |
| Load       | `CLIPModel` + `CLIPProcessor` from `openai/clip-vit-base-patch32`, weights memoised per model name |
| Dimension  | Read from `config.projection_dim` at construction — never hard-coded                               |
| Preprocess | `CLIPProcessor` resize/crop/normalise to 224 × 224                                                 |
| Inference  | `torch.inference_mode()`, CPU, batched at `CLIP_BATCH_SIZE = 64`                                   |
| Normalise  | L2-normalise; a zero or non-finite vector raises instead of being accepted                         |

**Failure is memoised too.** A machine without weights pays the failed attempt once per process, not once per rebuild.

### CachedImageEncoder

Wraps any non-histogram encoder:

```
cache path = artifacts/embeddings/<encoder.key>/<sha256(bytes)>.npy
```

- **Atomic write:** temp file + `os.replace` — a concurrent rebuild never reads a partial array
- **Self-healing:** wrong shape or non-finite values → discarded and re-encoded
- **Cache hits skip the model** entirely (`encode_many` delegates per item)

---

## 4. Index layer

```mermaid
flowchart LR
    Q["Query unit vector"] --> N{"SCA_VECTOR_INDEX_BACKEND"}
    N -->|numpy / auto without faiss| NP["VectorIndex<br/>float64 matrix"]
    N -->|faiss / auto with faiss| FP["FaissVectorIndex<br/>IndexFlatIP float32"]

    NP --> S1["scores = clip(M @ q, -1, 1)<br/>argpartition → top-k<br/>sort by (-score, id)"]
    FP --> S2["index.search(q, k+64)<br/>clamp scores<br/>sort by (-score, id)"]

    S1 --> R["[(id, score), …]"]
    S2 --> R
```

Both backends satisfy the `VectorIndexLike` protocol ([`app/ml/vector_index.py`](../backend/app/ml/vector_index.py)):

```python
def __len__(self) -> int: ...
dimension: int | None
ids: list[int]
backend: str
def add(self, item_id: int, vector) -> None: ...
def remove(self, item_id: int) -> None: ...
def clear(self) -> None: ...
def search(self, query, k: int = 10) -> list[tuple[int, float]]: ...
```

| Concern    | NumPy                                                       | FAISS                                            |
| ---------- | ----------------------------------------------------------- | ------------------------------------------------ |
| Similarity | Exact dot product on unit vectors = cosine                  | Exact inner product (`IndexFlatIP`)              |
| Storage    | `float64`, capacity-doubling matrix                         | `float32`                                        |
| Top-k      | `np.argpartition` O(n), then include all tied with the k-th | FAISS search with `k + FAISS_TIE_OVERFETCH` (64) |
| Tie-break  | `(-score, id)` ascending id                                 | Same, guaranteed by over-fetch                   |
| Scores     | Clipped to `[-1, 1]`                                        | Clipped to `[-1, 1]`                             |

**Why over-fetch?** FAISS returns only the k-th boundary it chooses. Ties at that boundary would make the ascending-id rule non-deterministic, so 64 extra candidates are pulled and the sort is applied afterwards — the same contract the NumPy path implements explicitly.

---

## 5. Registry and cache invalidation

Source: [`backend/app/ml/registry.py`](../backend/app/ml/registry.py)

```mermaid
flowchart TB
    REQ["Any request"] --> EF["ensure_fresh(session)"]
    EF --> DIRTY{"mark_dirty flag?"}
    DIRTY -->|yes| REFRESH
    DIRTY -->|no| TTL{"fingerprint TTL<br/>elapsed?"}
    TTL -->|not yet| OK["serve snapshot"]
    TTL -->|elapsed| FP["fingerprint =<br/>(products, interactions, max updated_at)"]
    FP --> MATCH{"matches snapshot?"}
    MATCH -->|yes| OK
    MATCH -->|no| REFRESH["refresh_locked()"]
    REFRESH --> CAP["1. capture fingerprint<br/>BEFORE reading data"]
    CAP --> READ["2. read products + interactions"]
    READ --> ENC["3. encode images (cache-backed)"]
    ENC --> BUILD["4. build text embedder<br/>+ recommender"]
    BUILD --> SWAP["5. atomic _Snapshot swap"]
    SWAP --> OK
```

### Concurrency model

| Mechanism                          | Purpose                                                                                                                                                                                                                               |
| ---------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Immutable `_Snapshot`              | Readers see a complete old snapshot or a complete new one — never a new index paired with an old recommender                                                                                                                          |
| `threading.RLock`                  | Rebuilds and predictor loading serialise; two requests never build concurrently                                                                                                                                                       |
| **Fingerprint before read**        | If a write lands mid-rebuild, the cached fingerprint stays _older_ than the data and the next check detects it. Capturing after the read could pin a _newer_ fingerprint onto _older_ data, treating stale data as fresh indefinitely |
| `registry_fingerprint_ttl_seconds` | Skips the DB round-trip between requests (default 1.0 s; `0` re-checks every request, used in tests)                                                                                                                                  |
| Encoder retained across `reset()`  | Loading CLIP weights costs seconds and depends only on configuration, not data                                                                                                                                                        |

### Snapshot contents

```python
@dataclass(frozen=True)
class _Snapshot:
    visual_index: VectorIndexLike
    visual_backend: str        # encoder:  "histogram" | "clip"
    index_backend: str         # index:    "numpy" | "faiss"
    text_embedder: TextEmbedder | None
    text_products: tuple[Product, ...]
    recommender: Recommender | None
    fingerprint: tuple[int, int, str] | None
```

The two backend names are surfaced **read-only** in `GET /api/v1/monitoring/summary`, so a client can always tell what actually served a result. There is no API to switch them at runtime — that is a deliberate configuration boundary.

---

## 6. Search paths

### Visual

```
POST /api/v1/search/visual   (multipart: file, limit 1..100)
  → size / extension / MIME validation
  → registry.encode_visual(bytes)          # same encoder as the index
  → index.search(vector, k=limit)
  → map ids → Product rows
  → SearchResponse { query, results[], count, engine }
```

### Semantic (text)

```
POST /api/v1/search/semantic   { query, category?, min_price?, max_price?, limit }
  → relational filters applied FIRST (narrow the candidate set)
  → TextEmbedder over the filtered set only
  → cosine similarity
  → if max score ≤ 0 → zero results (no term overlap, never noise)
  → sort by (-score, id)
  → SearchResponse { …, engine: "tfidf" }
```

Filtering before ranking is a correctness decision: a price filter that only _re-ranked_ the top-k would return items outside the requested range.

---

## 7. Evaluation and benchmark components

```mermaid
flowchart LR
    DS["CIFAR-10<br/>artifacts/datasets/"] --> B["benchmark_visual_search.py"]
    SPLIT["gallery = train[:10000]<br/>queries = test[:2000]<br/>disjoint"] --> B
    B --> ENC2["encode_phase()"]
    B --> IQ["index_quality_phase()"]
    B --> SC["scale_benchmark()<br/>50 000 random unit vectors"]
    B --> MEM["peak_rss_mb()<br/>Windows GetProcessMemoryInfo"]
    IQ --> MET["evaluate_search.py<br/>_score_queries()"]
    MET --> OUT["report JSON"]
    OUT --> SERVE["GET /api/v1/benchmark/visual-search"]
    OUT --> UI["BenchmarkSection.tsx"]
```

| Component          | File                                                                                              | Responsibility                                                                                            |
| ------------------ | ------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------- |
| Benchmark runner   | [`backend/scripts/benchmark_visual_search.py`](../backend/scripts/benchmark_visual_search.py)     | Dataset load, encoding, index build, quality + latency + memory                                           |
| Metric definitions | [`backend/scripts/evaluate_search.py`](../backend/scripts/evaluate_search.py)                     | **Single source** for `precision_at_k`, `recall_at_k`, `ndcg_at_k`, `average_precision`, `_score_queries` |
| Report endpoint    | [`backend/app/api/benchmark.py`](../backend/app/api/benchmark.py)                                 | Status + report, read-only                                                                                |
| Report renderer    | [`frontend/src/components/BenchmarkSection.tsx`](../frontend/src/components/BenchmarkSection.tsx) | Displays values verbatim; never computes or invents one                                                   |

The benchmark **imports** its metric functions from `evaluate_search.py` rather than reimplementing them, so the search evaluator and the visual benchmark cannot drift apart.

---

## 8. Frontend architecture

```mermaid
flowchart TD
    MAIN["main.tsx"] --> APP["App.tsx<br/>ambient background · header · route table"]
    APP --> R1["/ → Dashboard"]
    APP --> R2["/products → Products"]
    APP --> R3["/products/:id → ProductDetail"]
    APP --> R4["/search → Search"]
    APP --> R5["/search/image → ImageSearch"]
    APP --> R6["/price → Price"]
    APP --> R7["/analytics → Analytics"]
    APP --> R8["* → NotFound"]

    R1 --> BS["BenchmarkSection"]
    R1 --> AP["ArchitecturePanel"]
    R1 --> SC2["StatCard · CategoryBreakdown"]
    R5 --> IU["ImageUploader"]
    R5 --> SR["ScoredResults"]
    R4 --> SB["SearchBar"]
    R2 --> PC["ProductCard · Pagination"]
    SR --> PC
    PC --> PD["ProductDetail"]

    CLIENT["api/client.ts<br/>ApiError envelope"] -.used by all.- R2 & R4 & R5 & R6 & R7
```

Cross-cutting:

- **[`api/client.ts`](../frontend/src/api/client.ts)** — normalises every backend error into `ApiError { code, status, message, details }`; UI never parses bodies itself
- **[`Reveal.tsx`](../frontend/src/components/Reveal.tsx)** — IntersectionObserver entrance animation, disabled under `prefers-reduced-motion`
- **[`AnimatedBackground.tsx`](../frontend/src/components/AnimatedBackground.tsx)** — static conic base, three transform-only orbs, grid mask, vignette; deliberately _not_ a rotating full-screen gradient (that would repaint a viewport-sized texture every frame)

---

## 9. Configuration surface

All settings are pydantic-settings, read from `SCA_*` environment variables ([`backend/app/config.py`](../backend/app/config.py)):

| Variable                               | Default                        | Controls                             |
| -------------------------------------- | ------------------------------ | ------------------------------------ |
| `SCA_IMAGE_BACKEND`                    | `auto`                         | `auto` \| `histogram` \| `clip`      |
| `SCA_VECTOR_INDEX_BACKEND`             | `auto`                         | `auto` \| `numpy` \| `faiss`         |
| `SCA_CLIP_MODEL_NAME`                  | `openai/clip-vit-base-patch32` | CLIP model id                        |
| `SCA_ML_TORCH_NUM_THREADS`             | `0` (torch default)            | CPU thread count                     |
| `SCA_MAX_UPLOAD_BYTES`                 | 5 MiB                          | Upload cap                           |
| `SCA_API_KEY`                          | _(empty)_                      | Enables API-key enforcement when set |
| `SCA_RATE_LIMIT_PER_MINUTE`            | `600`                          | Rate limiting                        |
| `SCA_REGISTRY_FINGERPRINT_TTL_SECONDS` | `1.0`                          | Cache revalidation cadence           |
| `SCA_CORS_ORIGINS`                     | Vite dev origins               | CORS allow-list                      |

`auto` on both axes means **the project runs with zero ML dependencies** — histogram encoder over NumPy — and upgrades itself when `requirements-ml.txt` is present.

---

## 10. Known architectural limits

- **Process-local registry.** Each worker holds its own index and embedding cache; there is no shared or persisted vector store.
- **Rebuild on refresh.** A fingerprint change re-encodes the catalogue (cache hits make this cheap, but it is still O(n) I/O).
- **Exact search only.** Correct and fast at 10 k–50 k; linear beyond.
- **Single-node SQLite.** Fine for a demo catalogue, not for concurrent writers at scale.
- **No ANN, no GPU, no multi-modal query API** — CLIP's text tower is unused by the search endpoints.
