# Live Demo Script — 2 Minutes 20 Seconds

A spoken walkthrough for a technical interviewer. Written to be said out loud, at a natural pace, while driving the running application.

**Setup before you start**

```bash
# Terminal 1
node frontend/scripts/start-backend.mjs
# Terminal 2
cd frontend && npm run dev
# Open http://127.0.0.1:5173
```

Have `http://127.0.0.1:5173` open on the dashboard, and a sample product photo ready to drag into the upload box (any JPEG/PNG under 5 MB — the repo ships `frontend/tests/e2e/fixtures/query.png`).

---

## 0:00–0:20 — Problem and motivation

> "Say you run an online store with thousands of products. A customer uploads a photo of a chair they like — or describes it in words — and expects to see similar items back. The hard part isn't the UI, it's the question _what does 'similar' mean_, and can you prove your answer is good?"

> "Most projects I've seen hard-code one embedding model and never measure anything. I wanted to build it the way I'd build it at work: **pluggable components, a measurable contract, and numbers instead of claims.**"

_Point at the hero: "Pluggable CLIP and histogram encoders over FAISS and NumPy indexes, a content-addressed embedding cache, and an honest CIFAR-10 evaluation."_

---

## 0:20–0:50 — Architecture

> "The system has two planes."

**Data plane** — _walk the architecture panel left to right:_

> "A request hits FastAPI, which validates it, then asks the ML registry for a fresh snapshot. The registry owns the encoder and the index. The encoder produces a unit vector, the index ranks by cosine similarity, and the response comes back with the **active engine named** — so the client always knows what served it."

**Measurement plane** —

> "Separately, an offline benchmark script measures quality, latency and memory, writes a JSON report, and the API only _reads_ it. The benchmark never runs inside a request — that separation is deliberate."

_Open the source line at the bottom of the benchmark panel:_

> "Every number you'll see came from `visual-search-bench-v1_20270101.json`. Nothing is hard-coded in the frontend."

---

## 0:50–1:35 — Live visual search

**Step 1 — navigate.** Click **Visual search**.

> "Notice the nav pill follows me — client-side routing, no full page reload."

**Step 2 — upload.** Drag a photo into the drop zone (or _Choose File_).

> "While that runs: validation happened _before_ any ML work — size cap, extension, MIME type, and decoded magic bytes. A `.txt` renamed to `.png` never reaches the model."

**Step 3 — results.** Wait for the 12 cards.

> "Twelve results, ranked by cosine similarity — **0.832 down to 0.811**, strictly descending. Each card shows a match score and a band so the number isn't meaningless on its own."

**Step 4 — prove it's live.** Open DevTools → Network, re-run the search.

> "That's a real `POST /api/v1/search/visual`. The engine badge says **CLIP ViT-B/32** — 512 dimensions, running CPU-only. If I'd configured the histogram backend, this same UI would say `histogram` and the scores would change. The frontend never decides; it reports what the backend used."

**Optional — show the fallback.** Restart the backend with:

```bash
SCA_IMAGE_BACKEND=histogram node frontend/scripts/start-backend.mjs
```

> "Same endpoint, same UI, different encoder — and the response tells you so. That's the pluggability claim, demonstrated rather than asserted."

---

## 1:35–2:05 — CLIP versus histogram

_Scroll to the benchmark panel → **Retrieval quality**._

> "This is the same 10,000-image gallery, the same 2,000 queries, ranked by each encoder. Ground truth is the CIFAR-10 class label — taken from the dataset, never model-produced."

Point at the four cards:

> "**Histogram + NumPy: P@1 of 0.3210.** A64-dimensional colour-and-gradient histogram — no weights, no downloads, fully deterministic. Against a **0.1 random baseline**, that's 3.2× better than chance, so it captures real signal. It's a genuine baseline, not a strawman."

> "**CLIP: P@1 of 0.8905** — 2.8× better. And the gap _widens_ on stricter metrics: **mAP@10 goes 0.1529 → 0.8351, 5.5×.** That's the interesting part. mAP rewards _ordering_, and CLIP understands the object while the histogram only understands the colour distribution."

> "The cost is right here: **9.4 ms versus 90 ms per image to encode.** But notice — search itself is **0.38 ms versus 1.04 ms**. Encoding is the expensive step, and it happens on upload, not on every keystroke. For a read-heavy service, CLIP's cost amortises over thousands of searches."

---

## 2:05–2:35 — Benchmark results

_Point at the **Encoding cost** table, then the **Index scale check**._

> "Two things I want to flag, because they're the opposite of what you'd expect."

**FAISS is slower here:**

> "At 10,000 vectors, FAISS is _slower_ than NumPy — **0.406 versus 0.379 ms** — while using exactly **half the memory**, 2.44 versus 4.88 MB, purely from float32 versus float64. I kept both backends and let configuration decide, rather than assuming the industry-standard library must be faster."

**The 50k scale study confirms it:**

> "Isolated — random unit vectors, no model involved. At 512 dimensions FAISS still searches in **6.76 ms against NumPy's 5.04**, but holds **97.7 MB against 195.3**. So: NumPy wins on speed, FAISS wins on footprint, and the crossover FAISS is built for lies well beyond 50,000 vectors."

**The correctness signal:**

> "Also worth noticing: `histogram+numpy` and `histogram+faiss` report **identical** quality numbers — 0.3210, 0.2751, 0.1529. They _must_, because both indexes are exact. If those ever diverged, I'd know I'd broken something. It's a built-in regression check."

**Close with the ceiling:**

> "Peak RSS **1.42 GiB**, whole run **22.3 minutes**, CPU-only, no GPU. And these results are CIFAR-10 with class-label relevance — I'm not going to claim they generalise to a production catalogue."

---

## 2:35–2:50 — Engineering decisions and conclusion

> "Three decisions I'd defend in review:"

1. > "**Exact search, no ANN.** At 10–50k vectors brute force is fast enough _and exact_ — no recall knob to tune. I'd add HNSW only when measurements say so."
2. > "**Content-addressed embedding cache.** SHA-256 of the image bytes plus the encoder key, written atomically. Switching encoders can never reuse a vector from the other model, and a crashed write leaves a temp file, not a corrupt index."
3. > "**One metric implementation.** The benchmark _imports_ its metric functions from `evaluate_search.py` instead of duplicating them, so the two evaluators cannot drift apart."

> "And the suite backs it up: **12 gates** — lint, types, migrations, dependency audit, 80% coverage front and back, production build — plus **Playwright against the real API, no mocking**. Last full run was green."

> "The parts I'd build next are honest ones: HNSW with a measured recall-versus-latency curve, GPU inference, and a benchmark on a product-domain dataset — because CIFAR-10 class labels are a proxy, and I'd want real relevance judgements before shipping this to a catalogue."

---

## Appendix — likely follow-up questions

| If asked…                                            | Answer with…                                                                                                                                                                                                          |
| ---------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| "Why CLIP and not a fine-tuned ResNet?"              | CLIP gives a 512-d projection trained for image–text alignment, so the same encoder could later serve text→image search. Only image→image is exposed today — that's a deliberate scope cut, listed under future work. |
| "What happens under load?"                           | The `visual` endpoint is sync on purpose — decode + embed are CPU-bound, so FastAPI runs it in its threadpool rather than blocking the event loop. Rate limiting is 600 req/min.                                      |
| "How do you know the frontend isn't faking numbers?" | It can't: `BenchmarkSection.tsx` renders values from `/api/v1/benchmark/visual-search` verbatim. There is no computation in the component, and no mock data anywhere in `src/`.                                       |
| "Why SQLite?"                                        | Demo-scale catalogue with a full Alembic migration path. The repository layer is ORM-agnostic; swapping to Postgres is a `SCA_DATABASE_URL` change plus a migration.                                                  |
| "What would you change first?"                       | Persist the index so startup is O(1) instead of O(n), then move the registry out of process-local memory so multiple workers share one index.                                                                         |

**Timing check:** the script runs ~2:50 at conversational pace. If you're cut at 2:00, drop the scale-study paragraph (§2:05–2:35) and go straight from the encoder comparison to the conclusion.
