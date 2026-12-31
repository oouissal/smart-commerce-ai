"""Evaluate recommender quality with a held-out ground-truth split.

Test set & no-leakage protocol (documented):
  * ``n_users`` x ``n_items`` synthetic interaction matrix, fixed seed.
  * Each user gets ``n_interactions_per_user`` positive items sampled
    deterministically.
  * Leave-one-out: the *last* item per user is held out as ground truth and
    removed from the training interactions given to the recommender, so the
    model can never train on the item it is scored against.
  * Users with a single item cannot be evaluated and are excluded.

Metrics for K in {5, 10}:
  * P@K, R@K, NDCG@K (mean over evaluated users)
  * coverage: fraction of the catalogue recommended to at least one user
  * intra-list diversity: mean pairwise (1 - cosine) between the category
    one-hot vectors of items in each returned list (higher = more diverse)

Usage:
    python scripts/evaluate_recommender.py [--users 200] [--items 100]
        [--seed 11] [--out-dir ../artifacts/reports]

Report: ``recommender_eval_v1_<date>.json``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import UTC, datetime
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from app.ml.recommender import Recommender

REPORT_VERSION = "recommender-eval-v1"
K_VALUES = (5, 10)
N_CATEGORIES = 8


def build_interactions(
    n_users: int, n_items: int, per_user: int, seed: int
) -> dict[int, list[int]]:
    """Deterministic user -> ordered item list (order = engagement recency).

    The graph has *latent structure* so the evaluation measures signal
    recovery, not chance: every item belongs to a category
    (``item % N_CATEGORIES``) and every user has a preferred category. Each
    interaction is drawn from the preferred category with probability
    ``PREFERRED_SHARE``, otherwise uniformly at random.
    """
    preferred_share = 0.75
    rng_state = seed
    graph: dict[int, list[int]] = {}
    for user in range(1, n_users + 1):
        preferred = user % N_CATEGORIES
        items: list[int] = []
        attempts = 0
        while len(items) < per_user and attempts < per_user * 40:
            rng_state = (rng_state * 1103515245 + 12345) % (2**31)
            draw = (rng_state >> 8) / float(1 << 23)
            if draw < preferred_share:
                # Preferred category: offset by 1 so it is never the
                # "uniform" branch's degenerate case.
                rng_state = (rng_state * 1103515245 + 12345) % (2**31)
                offset = ((rng_state >> 8) % (n_items // N_CATEGORIES)) * N_CATEGORIES
                item = (offset + preferred) % n_items + 1
            else:
                item = (rng_state >> 8) % n_items + 1
            if item not in items:
                items.append(item)
            attempts += 1
        if items:
            graph[user] = items
    return graph


def category_of(item_id: int) -> int:
    return item_id % N_CATEGORIES


def ndcg_at_k(retrieved: list[int], relevant: set[int], k: int) -> float:
    dcg = 0.0
    for rank, item in enumerate(retrieved[:k], start=1):
        if item in relevant:
            dcg += 1.0 / math.log2(rank + 1)
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def intra_list_diversity(items: list[int]) -> float:
    """Mean pairwise (1 - cosine) over category one-hot vectors."""
    if len(items) < 2:
        return 0.0
    vectors = []
    for item in items:
        vec = [0.0] * N_CATEGORIES
        vec[category_of(item)] = 1.0
        vectors.append(vec)
    total = 0.0
    pairs = 0
    for i in range(len(vectors)):
        for j in range(i + 1, len(vectors)):
            a, b = vectors[i], vectors[j]
            dot = sum(x * y for x, y in zip(a, b, strict=False))
            norm_a = math.sqrt(sum(x * x for x in a))
            norm_b = math.sqrt(sum(x * x for x in b))
            cosine = dot / (norm_a * norm_b) if norm_a and norm_b else 0.0
            total += 1.0 - cosine
            pairs += 1
    return total / pairs if pairs else 0.0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--users", type=int, default=200)
    parser.add_argument("--items", type=int, default=100)
    parser.add_argument("--per-user", type=int, default=6)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument(
        "--out-dir", type=Path, default=BACKEND_DIR.parent / "artifacts" / "reports"
    )
    args = parser.parse_args()

    graph = build_interactions(args.users, args.items, args.per_user, args.seed)

    # Leave-one-out split: last item is the ground truth, rest is training.
    train_triples: list[tuple[int, int, float]] = []
    ground_truth: dict[int, set[int]] = {}
    for user, items in graph.items():
        if len(items) < 2:
            continue
        held_out = set(items[-1:])
        ground_truth[user] = held_out
        for item in items[:-1]:
            train_triples.append((user, item, 1.0))

    all_items = list(range(1, args.items + 1))
    recommender = Recommender(all_items, train_triples)

    metrics: dict[str, dict[str, float]] = {f"p@{k}": [] for k in K_VALUES}
    metrics.update({f"r@{k}": [] for k in K_VALUES})
    metrics.update({f"ndcg@{k}": [] for k in K_VALUES})
    diversity: list[float] = []
    recommended_anywhere: set[int] = set()

    for user, relevant in ground_truth.items():
        recs = recommender.recommend(user, limit=max(K_VALUES))
        retrieved = [rec.product_id for rec in recs]
        recommended_anywhere.update(retrieved)
        for k in K_VALUES:
            top = retrieved[:k]
            hits = sum(1 for item in top if item in relevant)
            metrics[f"p@{k}"].append(hits / k if top else 0.0)
            metrics[f"r@{k}"].append(hits / len(relevant))
            metrics[f"ndcg@{k}"].append(ndcg_at_k(retrieved, relevant, k))
        diversity.append(intra_list_diversity(retrieved))

    n_evaluated = len(ground_truth)
    report = {
        "report": REPORT_VERSION,
        "generated_at": datetime.now(UTC).isoformat(),
        "test_set": {
            "users": args.users,
            "items": args.items,
            "interactions_per_user": args.per_user,
            "seed": args.seed,
            "structure": "latent category preferences: item category = "
            "item_id % 8, user preference = user_id % 8, 75% of "
            "interactions drawn from the preferred category",
            "split": "leave-one-out (last item per user held out)",
            "leakage": "held-out item removed from training interactions "
            "before the recommender is constructed",
            "evaluated_users": n_evaluated,
            "training_triples": len(train_triples),
        },
        "k_values": list(K_VALUES),
        "metrics": {
            name: round(sum(values) / len(values), 4) if values else 0.0
            for name, values in metrics.items()
        },
        "coverage": round(len(recommended_anywhere) / args.items, 4),
        "intra_list_diversity": round(sum(diversity) / len(diversity), 4) if diversity else 0.0,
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
