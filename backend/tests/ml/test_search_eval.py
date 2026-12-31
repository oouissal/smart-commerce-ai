"""Regression guards for the search-evaluation protocol.

The first evaluator queried the catalogue with the indexed items themselves,
so retrieval was identity matching and mAP was 1.0 by construction. These
tests pin the v2 protocol properties that keep the benchmark honest:

* documents never contain the category label used for relevance;
* queries are never equal to an indexed document and carry no label;
* visual queries are byte-different from every indexed image;
* reported metrics are bounded and reflect genuine (non-zero) signal.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

from app.ml.synthetic import make_image_bytes

_SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "scripts"


def _load_evaluator() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "evaluate_search", _SCRIPTS_DIR / "evaluate_search.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


evaluator = _load_evaluator()


def test_documents_never_contain_the_relevance_label() -> None:
    catalogue = evaluator.build_catalogue(48, seed=7)
    for row in catalogue:
        document = str(row["document"]).lower()
        assert (
            str(row["category"]) not in document
        ), f"document for {row['id']} leaks its relevance label"


def test_queries_are_never_indexed_documents_and_carry_no_label() -> None:
    catalogue = evaluator.build_catalogue(48, seed=7)
    documents = {str(row["document"]) for row in catalogue}
    queries = evaluator.build_queries(catalogue)
    assert queries, "the protocol must define at least one query"
    for entry in queries:
        phrase = str(entry["query"])
        assert phrase not in documents, "a query equals an indexed document"
        assert str(entry["category"]) not in phrase.lower(), "a query leaks its label"


def test_visual_queries_are_byte_different_and_deterministic() -> None:
    payload = make_image_bytes("electronics", "acme", variant=1)
    query = evaluator.augment_query_image(payload)
    assert query != payload, "a visual query must not be the indexed image"
    assert evaluator.augment_query_image(payload) == query, "augmentation must be deterministic"


def test_reported_metrics_are_bounded_and_non_trivial() -> None:
    catalogue = evaluator.build_catalogue(32, seed=7)
    n_queries = len(evaluator.build_queries(catalogue))

    semantic = evaluator.evaluate_semantic(catalogue)
    assert semantic["queries"] == n_queries

    visual = evaluator.evaluate_visual(catalogue)
    assert visual["queries"] == len(catalogue)

    for result in (semantic, visual):
        assert 0.0 <= float(result["map"]) <= 1.0
        expected_keys = {
            "p_at_k": {f"p@{k}" for k in evaluator.K_VALUES},
            "r_at_k": {f"r@{k}" for k in evaluator.K_VALUES},
            "ndcg_at_k": {f"ndcg@{k}" for k in evaluator.K_VALUES},
        }
        for group, keys in expected_keys.items():
            values = result[group]
            assert set(values) == keys
            for value in values.values():
                assert 0.0 <= float(value) <= 1.0
        # Topical signal must exist: with vocabulary overlap / preserved
        # colour hue, relevant items must appear in the top-10.
        assert float(result["ndcg_at_k"]["ndcg@10"]) > 0.0
