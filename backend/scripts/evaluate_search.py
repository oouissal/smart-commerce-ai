"""Evaluate semantic & visual search quality on a documented, non-circular test set.

Why this protocol exists
------------------------
The first version of this evaluator queried the catalogue with the *indexed
documents/images themselves*, with relevance defined by a label baked into
those same items — retrieval then reduces to identity matching and mAP is
1.0 by construction. That measures nothing. Version 2 removes every direct
path from query to label:

Ground truth (documented, no leakage):
  * Catalogue: ``n_products`` synthetic products generated with a fixed seed,
    each belonging to a known category. Product documents contain the brand,
    a category-specific noun and free text — **never the category label**.
  * **Semantic queries** are hand-written natural-language phrases (two per
    category) that share topical vocabulary with the documents but are never
    equal to any document and never contain the category label. The relevant
    set for a query is every product in the query's target category.
  * **Visual queries** are *augmented* renderings (brightness, mirror,
    blur — deterministic) of a product image that differs byte-for-byte from
    every indexed image. The relevant set is every product in the source
    category.

Metrics: Precision@K, Recall@K and NDCG@K for K in {1, 3, 5, 10} (plus mAP
at the largest K) and mean per-query latency (ms) measured with
``time.perf_counter`` around the actual search call.

Honest expectations: TF-IDF is lexical, so scores reflect genuine vocabulary
overlap — they will be well below the identity-query numbers of v1, and that
is the point.

Usage:
    python scripts/evaluate_search.py [--products 60] [--seed 7]
                                      [--out-dir ../artifacts/reports]

The report is written as versioned JSON: ``search-eval-v2_<date>.json``.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from PIL import Image, ImageEnhance, ImageFilter, ImageOps

from app.ml.image_features import embed_image
from app.ml.price_model import BRANDS, CATEGORIES
from app.ml.synthetic import make_image_bytes
from app.ml.text_embeddings import TextEmbedder
from app.ml.vector_index import VectorIndex

REPORT_VERSION = "search-eval-v2"
K_VALUES = (1, 3, 5, 10)

#: Category-specific vocabulary. Documents are built from ``nouns`` only —
#: the category key itself never appears in a document or a query.
CATEGORY_TERMS: dict[str, dict[str, object]] = {
    "electronics": {
        "nouns": ["headphones", "speaker", "keyboard", "monitor"],
        "queries": [
            "wireless headphones for listening to music",
            "compact speaker with deep bass",
        ],
    },
    "fashion": {
        "nouns": ["jacket", "sneakers", "backpack", "watch"],
        "queries": [
            "lightweight jacket for cold weather",
            "comfortable sneakers for walking",
        ],
    },
    "home": {
        "nouns": ["lamp", "kettle", "blanket", "shelf"],
        "queries": [
            "warm blanket for the sofa",
            "table lamp with soft light",
        ],
    },
    "sports": {
        "nouns": ["yoga mat", "dumbbell", "helmet", "belt"],
        "queries": [
            "non slip yoga mat for training",
            "protective helmet for cycling",
        ],
    },
    "beauty": {
        "nouns": ["serum", "moisturiser", "shampoo", "mask"],
        "queries": [
            "hydrating serum for the face",
            "gentle shampoo for daily use",
        ],
    },
    "toys": {
        "nouns": ["puzzle", "blocks", "board game", "plush toy"],
        "queries": [
            "wooden blocks for toddlers",
            "strategy board game for adults",
        ],
    },
    "books": {
        "nouns": ["novel", "cookbook", "atlas", "biography"],
        "queries": [
            "cookbook with easy recipes",
            "atlas of world maps",
        ],
    },
    "grocery": {
        "nouns": ["coffee", "olive oil", "green tea", "honey"],
        "queries": [
            "organic green tea leaves",
            "cold pressed olive oil for cooking",
        ],
    },
}


def build_catalogue(n_products: int, seed: int) -> list[dict[str, object]]:
    """Deterministic catalogue with known category membership.

    Documents deliberately exclude the category label so the relevance
    judgement cannot be recovered from the document text itself.
    """
    rows: list[dict[str, object]] = []
    for i in range(n_products):
        category = CATEGORIES[(i * 3 + seed) % len(CATEGORIES)]
        brand = BRANDS[(i + seed) % len(BRANDS)]
        terms = CATEGORY_TERMS[category]
        nouns = terms["nouns"]
        noun = nouns[i % len(nouns)]  # type: ignore[index]
        rows.append(
            {
                "id": i,
                "category": category,
                "brand": brand,
                "noun": noun,
                # No category label anywhere in the document text.
                "document": (
                    f"{brand} {noun} model {i} built with durable materials "
                    f"and covered by a full guarantee"
                ),
            }
        )
    return rows


def build_queries(catalogue: list[dict[str, object]]) -> list[dict[str, object]]:
    """Natural-language queries with ground-truth category targets."""
    present = {str(row["category"]) for row in catalogue}
    queries: list[dict[str, object]] = []
    for category in CATEGORIES:
        if category not in present:
            continue
        for phrase in CATEGORY_TERMS[category]["queries"]:  # type: ignore[index]
            queries.append({"query": phrase, "category": category})
    return queries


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


def ndcg_at_k(retrieved: list[int], relevant: set[int], k: int) -> float:
    """Normalized Discounted Cumulative Gain with binary relevance."""
    if not relevant:
        return 0.0
    dcg = sum(
        (1.0 if item in relevant else 0.0) / math.log2(rank + 1)
        for rank, item in enumerate(retrieved[:k], start=1)
    )
    ideal = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(len(relevant), k) + 1))
    return dcg / ideal if ideal > 0 else 0.0


def _score_queries(
    scored: list[tuple[list[int], set[int], float]],
) -> dict[str, object]:
    """Aggregate per-query (ranking, relevant, latency) into report metrics."""
    latencies = [latency for _, _, latency in scored]
    metrics: dict[str, object] = {
        "queries": len(scored),
        "mean_latency_ms": round(sum(latencies) / len(latencies), 4) if latencies else 0.0,
    }
    aggregations = (
        ("p_at_k", "p", precision_at_k),
        ("r_at_k", "r", recall_at_k),
        ("ndcg_at_k", "ndcg", ndcg_at_k),
    )
    for key, symbol, fn in aggregations:
        metrics[key] = {
            f"{symbol}@{k}": round(
                sum(fn(retrieved, relevant, k) for retrieved, relevant, _ in scored) / len(scored),
                4,
            )
            for k in K_VALUES
        }
    metrics["map"] = round(
        sum(
            average_precision(retrieved, relevant, max(K_VALUES))
            for retrieved, relevant, _ in scored
        )
        / len(scored),
        4,
    )
    return metrics


def evaluate_semantic(catalogue: list[dict[str, object]]) -> dict[str, object]:
    """Rank the catalogue for each natural-language query phrase."""
    embedder = TextEmbedder([str(row["document"]) for row in catalogue])
    by_category: dict[str, set[int]] = {}
    for row in catalogue:
        by_category.setdefault(str(row["category"]), set()).add(int(row["id"]))

    scored: list[tuple[list[int], set[int], float]] = []
    for query in build_queries(catalogue):
        relevant = by_category[str(query["category"])]
        start = time.perf_counter()
        scores = embedder.similarity(str(query["query"]))
        latency = (time.perf_counter() - start) * 1000
        # Deterministic ranking: score desc, id asc for ties.
        order = sorted(range(len(scores)), key=lambda idx: (-float(scores[idx]), idx))
        scored.append((order, relevant, latency))

    return _score_queries(scored)


def augment_query_image(payload: bytes) -> bytes:
    """Deterministically transform a rendered image into a visual query.

    Brightness + horizontal mirror + mild blur: the result is never
    byte-identical to any indexed image, so identity matching cannot score.
    """
    image = Image.open(io.BytesIO(payload)).convert("RGB")
    image = ImageEnhance.Brightness(image).enhance(1.25)
    image = ImageOps.mirror(image)
    image = image.filter(ImageFilter.GaussianBlur(radius=0.8))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def evaluate_visual(catalogue: list[dict[str, object]]) -> dict[str, object]:
    """Rank indexed images for augmented (non-identical) query images."""
    index = VectorIndex()
    payloads: dict[int, bytes] = {}
    for row in catalogue:
        payload = make_image_bytes(
            str(row["category"]), str(row["brand"]), variant=int(row["id"]) % 4
        )
        payloads[int(row["id"])] = payload
        index.add(int(row["id"]), embed_image(payload))

    by_category: dict[str, set[int]] = {}
    for row in catalogue:
        by_category.setdefault(str(row["category"]), set()).add(int(row["id"]))

    scored: list[tuple[list[int], set[int], float]] = []
    for row in catalogue:
        # Query = augmented rendering of this product's image; the relevant
        # set is the whole category (the source product included: it is a
        # genuine match under augmentation, not an identity lookup).
        source_id = int(row["id"])
        query_payload = augment_query_image(payloads[source_id])
        if query_payload == payloads[source_id]:
            raise RuntimeError("visual query must differ from the indexed image")
        relevant = by_category[str(row["category"])]
        start = time.perf_counter()
        results = index.search(embed_image(query_payload), k=len(catalogue))
        latency = (time.perf_counter() - start) * 1000
        retrieved = [item_id for item_id, _ in results]
        scored.append((retrieved, relevant, latency))

    return _score_queries(scored)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--products", type=int, default=60)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=BACKEND_DIR.parent / "artifacts" / "reports",
    )
    args = parser.parse_args()

    catalogue = build_catalogue(args.products, args.seed)
    queries = build_queries(catalogue)
    report = {
        "report": REPORT_VERSION,
        "generated_at": datetime.now(UTC).isoformat(),
        "test_set": {
            "size": len(catalogue),
            "queries": len(queries),
            "seed": args.seed,
            "relevance": (
                "semantic: query target category (all products in it); "
                "visual: source product category under image augmentation"
            ),
            "leakage_controls": [
                "queries are natural-language phrases, never indexed documents",
                "documents never contain the category label used for relevance",
                "visual queries are augmented and byte-different from indexed images",
                "relevance labels come from generation metadata, never from the "
                "models under test",
            ],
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
