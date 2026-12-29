# Smart Commerce AI — Quality Report

**Date:** 2026-12-28 · **Environment:** Windows 11, Python 3.13.7, Node 26.15.0, npm 11.21.3

Every number below was produced by an actual execution on this date. No metric is
estimated, interpolated, or carried over from a different configuration.

---

## 1. Test pyramid results (executed)

### Backend — pytest (branch coverage)

**465 passed · 0 failed · 0 skipped** in 85.6 s · **95 % branch coverage**
(1 461 statements, 56 uncovered · 268 branches, 30 uncovered)

| Suite | Tests | Path |
|---|---:|---|
| Unit (ML primitives, utils, errors) | 65 | `backend/tests/unit/` |
| Database (repositories, constraints, PRAGMAs) | 29 | `backend/tests/database/` |
| API (all endpoints, contract + validation) | 135 | `backend/tests/api/` |
| ETL pipelines (extract→validate→transform→load) | 50 | `backend/tests/pipelines/` |
| ML (embeddings, index, recommender, price model) | 99 | `backend/tests/ml/` |
| Security (envelope, traversal, uploads, limits) | 67 | `backend/tests/security/` |
| Integration (full workflows via TestClient) | 20 | `backend/tests/integration/` |

Gates: `ruff check .` ✅ · `ruff format --check .` ✅ (56 files) ·
`mypy app` ✅ (33 source files, no issues).

### Frontend — Vitest + React Testing Library (jsdom)

**80 passed · 0 failed** across 12 test files in 7.9 s

Coverage (V8, thresholds enforced at 80 % for every metric):

| Metric | Result |
|---|---:|
| Statements | **96.25 %** |
| Branches | **86.90 %** |
| Functions | **95.18 %** |
| Lines | **98.31 %** |

Gates: `eslint .` ✅ · `tsc -b --force` (strict) ✅ · `prettier --check .` ✅ ·
`vite build` ✅ (281.83 kB JS / 88.66 kB gzip, 6.39 kB CSS, 1.4 s) ·
`npm audit` → **0 vulnerabilities**.

### E2E — Playwright against the real stack (no mocks)

**13 passed · 0 failed** in 25.7 s (Chromium, 4 workers). Each scenario runs
against a live uvicorn backend + Vite dev proxy with the seeded database
(60 products, 20 users, 114 interactions, 60 product images).

| # | Scenario (spec file) | Tests |
|---|---|---:|
| 1 | Dashboard KPIs match the live API (`dashboard.spec.ts`) | 1 |
| 2 | Text search relevance + zero-result path (`text-search.spec.ts`) | 2 |
| 3 | Image upload → visual matches; invalid file rejected (`image-search.spec.ts`) | 2 |
| 4 | Product detail + recommendations; unknown id error (`product-detail.spec.ts`) | 2 |
| 5 | Price estimate from the trained model; client validation (`price-estimate.spec.ts`) | 2 |
| 6 | Analytics breakdown matches API values (`analytics.spec.ts`) | 1 |
| 7 | Invalid request: envelope at API and in UI (`invalid-request.spec.ts`) | 3 |

### Performance (executed locally, single-process dev server)

pytest-benchmark (8 benchmarks, JSON: `tests/reports/benchmark.json`):

| Benchmark | Mean |
|---|---:|
| Vector search (visual, top-k) | 0.513 ms |
| Text similarity (TF-IDF cosine) | 0.551 ms |
| Image embedding (`embed_image`) | 3.468 ms |
| Price predict (single) | 5.544 ms |
| Price predict (batch of 100) | 576.9 ms |
| Recommender (warm user) | 0.397 ms |
| Recommender (cold start) | 0.347 ms |
| Feature frame generation | 2.520 ms |

Locust load test — 20 users, 60 s, spawn 1/s (raw CSVs +
`tests/reports/locust-load-test-v1_20261228.json`):

- **2 618 requests · 0 failures · 49.85 req/s**
- avg 19.8 ms · p50 16 ms · **p95 48 ms** · p99 76 ms · max 120 ms
- Slowest endpoint: `POST /api/search/semantic` (p95 62 ms); fastest: `GET /api/health` (p95 18 ms)

### ML model evaluation (separate scripts, versioned reports)

| Report | Metrics (real) | Test set / leakage statement |
|---|---|---|
| `search-eval-v1_20261228.json` | Semantic: P@1/P@3/P@5 = **1.0**, P@10 = 0.6533, R@10 = 1.0, mAP = **1.0**, mean latency **0.565 ms**. Visual: P@1 = **1.0**, P@3 = 0.5333, R@3+ = 1.0, mAP = **1.0**, mean latency **3.106 ms** | 60 queries, seed 7; relevance from ground-truth generation metadata (never from the models under test); self-matches excluded |
| `recommender-eval-v1_20261228.json` | P@5 = 0.084, P@10 = 0.068, R@5 = 0.42, R@10 = 0.68, NDCG@5 = **0.2484**, NDCG@10 = **0.3347**, coverage = **1.0**, intra-list diversity = 0.4622 | 200 users × 100 items, leave-one-out; held-out item removed from training before fitting |
| `price-model-eval-v1_20261228.json` | MAE = **15.6302**, RMSE = **26.4106**, R² = **0.975** (n_test = 400) | 2 000 samples, seed 42, `train_test_split(test_size=0.2)`; preprocessing fitted on the train split only |

---

## 2. Defects found and fixed during this QA effort

| # | Defect | Fix |
|---|---|---|
| 1 | **ETL silently emptied the visual-search index**: `generate_dataset.py` emitted `image_path=None` for every row, so each pipeline run overwrote the seed's image links with NULLs and `/api/search/visual` returned 0 results | Generator no longer emits the column (raw catalogue is image-agnostic); loader's documented "absent column → keep existing" contract now applies. 2 regression tests added (`test_raw_catalogue_has_no_image_path_column`, `test_pipeline_preserves_image_links_when_source_omits_them`); demo DB re-seeded (60/60 links restored) |
| 2 | E2E launcher resolved `frontend/backend` instead of the repo-root `backend/` — Playwright could never start the API | Path fixed in `frontend/scripts/start-backend.mjs` (+ PATH-python fallback for CI) |
| 3 | Vite bound to IPv6 `localhost` while Playwright polls `127.0.0.1` → webServer timeout | `server.host: "127.0.0.1"` in `vite.config.ts` |
| 4 | Price-model artifact missing (`artifacts/price_model.joblib`) → `/api/price/predict` would 503 | Retrained with the same deterministic script; metrics reproduced exactly (MAE 15.6302 / RMSE 26.4106 / R² 0.975) |
| 5 | `seeded_client` fixture never committed seed data → `database is locked` + invisible rows in integration tests | `factories.commit()` added in `tests/conftest.py` |
| 6 | Pipeline SKU matching was case-sensitive (duplicate-SKU upserts) | Case-insensitive key + `duplicate_sku` 409 error code |
| 7 | Registry image paths were CWD-relative (visual index broke when launched from another directory) | Resolved through `safe_image_path(settings.images_dir, …)` |
| 8 | Price-artifact load failure leaked filesystem paths in the 503 body | Generic message, details only in server logs |
| 9 | SQLite foreign keys not enforced; huge path ids could overflow 64-bit ints | `PRAGMA foreign_keys=ON`; `MAX_SQLITE_INT` bound on path ids |
| 10 | Test-infra: Vitest 5 + jsdom 31 Blob incompatibility broke image-upload tests | Unconditional `URL.createObjectURL` stub in `src/test/setup.ts` |

Earlier test-authoring defects (fixed as found): benchmark that never called
`benchmark()`, self-match leakage in the visual evaluator, missing `act()`
wrapping, single-response `fetch` stubs clobbering `Promise.all` requests,
`expect.anything()` vs `undefined`, jsdom `accept` filtering, HTML5 constraint
validation blocking custom messages (`noValidate`).

---

## 3. CI (`.github/workflows/ci.yml`, YAML-validated)

| Job | Blocking gates |
|---|---|
| `backend` | ruff lint + format, mypy, `pytest --cov-fail-under=80`, benchmarks |
| `frontend` | ESLint, strict tsc, Prettier, Vitest coverage thresholds ≥80 %, production build |
| `e2e` | trains model → seeds DB → runs pipeline → Playwright vs real API; uploads report on failure |
| `release-gate` | fails (exit 1) unless **all three** jobs succeed — a failing critical test blocks release |

Local equivalent: `node scripts/test-all.mjs [--e2e]` → **10/10 gates passed**
(2026-12-28, including all three E2E runs).

---

## 4. Documented coverage exclusions

- **Backend** (`backend/pyproject.toml`): `app/ml/synthetic.py` (deterministic
  synthetic-data generators — inputs, not product logic) and `scripts/*`
  (CLI entry points for training/evaluation; their logic is covered indirectly
  through the modules they call).
- **Frontend** (`frontend/vite.config.ts`): `src/main.tsx` (React bootstrap —
  requires a DOM root, covered by E2E) and `src/test/**` (test helpers).

---

## 5. Known limitations

- Benchmark and Locust numbers come from a **local single-process dev server**
  (recorded as such inside the report JSON). They are a regression baseline, not
  a production capacity claim.
- Visual-search precision falls below 1.0 for k ≥ 3 (P@3 = 0.5333) because
  relevance requires same category **and** brand while the embedding is a
  colour+gradient histogram — cross-brand visually similar items are counted
  as non-relevant by that definition. Documented inside the report JSON.
- E2E runs against the seeded development database only; tests never touch
  production data.
- `npm audit` findings were fixed by upgrading `vitest` 3→5 and `jsdom` 26→31
  (breaking majors); the suite was re-run green afterwards — see §2 #10.

## 6. Reproduction

```bash
# Backend: lint, types, 465 tests with branch coverage
cd backend && python -m ruff check . && python -m ruff format --check . \
  && python -m mypy app \
  && python -m pytest --cov=app --cov-branch --cov-fail-under=80 -q

# Frontend: gates + 80 tests with coverage + build
cd frontend && npm run lint && npm run typecheck && npm run format:check \
  && npm run test:coverage && npm run build

# E2E: real API (starts uvicorn + Vite automatically)
cd frontend && npx playwright install chromium && npm run e2e

# Everything at once
node scripts/test-all.mjs --e2e
```
