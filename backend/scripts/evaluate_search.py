"""Evaluate semantic & visual search quality on a documented test set.

Ground truth (documented, no leakage):
  * Catalogue: ``n_products`` synthetic products generated with a fixed seed,
    each belonging to a known category (text) / rendering group (images).
  * For a query equal to product *i*, the relevant set is every *other*
    product sharing its category. The query product itself is excluded.
  * Semantic queries are the product documents; visual queries are the exact
    rendered image bytes, so relevance is defined by the same grouping.

Metrics: P@K, R@K, mAP for K in {1, 3, 5, 10} plus mean per-query latency
(ms) measured with ``time.perf_counter`` around the actual search call.

Usage:
    python scripts/evaluate_search.py [--products 60] [--seed 7]
                                      [--out-dir ../tests/reports]

The report is written as versioned JSON: ``search_eval_v1_<date>.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from app.ml.image_features import embed_image
from app.ml.synthetic import make_image_bytes
from app.ml.text_embeddings import TextEmbedder
from app.ml.vector_index import VectorIndex

REPORT_VERSION = "search-eval-v1"
K_VALUES = (1, 3, 5, 10)


def build_catalogue(n_products: int, seed: int) -> list[dict[str, object]]:
    """Deterministic catalogue of products with known category membership."""
    from app.ml.price_model import BRANDS, CATEGORIES

    rng_rows: list[dict[str, object]] = []
    for i in range(n_products):
        category = CATEGORIES[(i * 3 + seed) % len(CATEGORIES)]
        brand = BRANDS[(i + seed) % len(BRANDS)]
        rng_rows.append(
            {
                "id": i,
                "category": category,
                "brand": brand,
                "document": f"{category} {brand} product {i} item",
            }
        )
    return rng_rows


def precision_at_k(retrieved: list[int], relevant: set[int], k: int) -> float:
    top = retrieved[:k]
    if not top:
        return 0.0
    return sum(1 for item in top if item in relevant) / len(top)


def recall_at_k(retrieved: list[int], relevant: set[int], k: int) -> float:
    if not relevant:
        return 0.0
    top = retrieved[:k]
    return sum(1 for item in top if item in relevant) / len(relevant)


def average_precision(retrieved: list[int], relevant: set[int], k: int) -> float:
    if not relevant:
        return 0.0
    hits = 0
    total = 0.0
    for rank, item in enumerate(retrieved[:k], start=1):
        if item in relevant:
            hits += 1
            total += hits / rank
    return total / min(len(relevant), k)


def evaluate_semantic(catalogue: list[dict[str, object]]) -> dict[str, object]:
    embedder = TextEmbedder([str(row["document"]) for row in catalogue])
    latencies: list[float] = []
    per_query: dict[str, list[float]] = {f"p@{k}": [] for k in K_VALUES}
    per_query.update({f"r@{k}": [] for k in K_VALUES})
    ap_at_max_k: list[float] = []

    for i, row in enumerate(catalogue):
        relevant = {
            int(other["id"])
            for other in catalogue
            if other["id"] != row["id"] and other["category"] == row["category"]
        }
        start = time.perf_counter()
        scores = embedder.similarity(str(row["document"]))
        latencies.append((time.perf_counter() - start) * 1000)
        # Deterministic ranking: score desc, id asc for ties. The query
        # product itself is excluded (self-similarity is trivially 1.0).
        order = sorted(
            (idx for idx in range(len(scores)) if idx != i),
            key=lambda idx: (-float(scores[idx]), idx),
        )
        retrieved = order
        for k in K_VALUES:
            per_query[f"p@{k}"].append(precision_at_k(retrieved, relevant, k))
            per_query[f"r@{k}"].append(recall_at_k(retrieved, relevant, k))
        ap_at_max_k.append(average_precision(retrieved, relevant, max(K_VALUES)))

    return {
        "queries": len(catalogue),
        "mean_latency_ms": round(sum(latencies) / len(latencies), 4),
        "p_at_k": {
            k: round(sum(v) / len(v), 4) for k, v in per_query.items() if k.startswith("p@")
        },
        "r_at_k": {
            k: round(sum(v) / len(v), 4) for k, v in per_query.items() if k.startswith("r@")
        },
        "map": round(sum(ap_at_max_k) / len(ap_at_max_k), 4),
    }


def evaluate_visual(catalogue: list[dict[str, object]]) -> dict[str, object]:
    index = VectorIndex()
    payloads: dict[int, bytes] = {}
    for row in catalogue:
        payload = make_image_bytes(
            str(row["category"]), str(row["brand"]), variant=int(row["id"]) % 4
        )
        payloads[int(row["id"])] = payload
        index.add(int(row["id"]), embed_image(payload))

    latencies: list[float] = []
    per_query: dict[str, list[float]] = {f"p@{k}": [] for k in K_VALUES}
    per_query.update({f"r@{k}": [] for k in K_VALUES})
    ap_at_max_k: list[float] = []

    for row in catalogue:
        relevant = {
            int(other["id"])
            for other in catalogue
            if other["id"] != row["id"]
            and other["category"] == row["category"]
            and other["brand"] == row["brand"]
        }
        start = time.perf_counter()
        results = index.search(embed_image(payloads[int(row["id"])]), k=max(K_VALUES) + 1)
        latencies.append((time.perf_counter() - start) * 1000)
        retrieved = [item_id for item_id, _ in results if item_id != row["id"]]
        for k in K_VALUES:
            per_query[f"p@{k}"].append(precision_at_k(retrieved, relevant, k))
            per_query[f"r@{k}"].append(recall_at_k(retrieved, relevant, k))
        ap_at_max_k.append(average_precision(retrieved, relevant, max(K_VALUES)))

    return {
        "queries": len(catalogue),
        "mean_latency_ms": round(sum(latencies) / len(latencies), 4),
        "p_at_k": {
            k: round(sum(v) / len(v), 4) for k, v in per_query.items() if k.startswith("p@")
        },
        "r_at_k": {
            k: round(sum(v) / len(v), 4) for k, v in per_query.items() if k.startswith("r@")
        },
        "map": round(sum(ap_at_max_k) / len(ap_at_max_k), 4),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--products", type=int, default=60)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=BACKEND_DIR.parent / "tests" / "reports",
    )
    args = parser.parse_args()

    catalogue = build_catalogue(args.products, args.seed)
    report = {
        "report": REPORT_VERSION,
        "generated_at": datetime.now(UTC).isoformat(),
        "test_set": {
            "size": len(catalogue),
            "seed": args.seed,
            "relevance": (
                "semantic: same category (query product excluded); "
                "visual: same category AND brand rendering (query excluded)"
            ),
            "leakage": "relevance labels are derived from ground-truth "
            "generation metadata, never from the models under test",
        },
        "k_values": list(K_VALUES),
        "semantic": evaluate_semantic(catalogue),
        "visual": evaluate_visual(catalogue),
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    date = datetime.now(UTC).strftime("%Y%m%d")
    out = args.out_dir / f"{REPORT_VERSION}_{date}.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"\nReport written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
