"""Unit tests for the CIFAR-10 visual-search benchmark helpers.

The benchmark itself downloads data and runs models, so it is exercised
here only through its pure parts: CIFAR batch loading (against a synthetic
batch file), PNG round-tripping, relevance construction, and the scale
benchmark on small random inputs. The real end-to-end numbers come from
``scripts/benchmark_visual_search.py`` runs, not from this file.
"""

from __future__ import annotations

import importlib.util
import io
import pickle
from pathlib import Path
from types import ModuleType

import numpy as np
from PIL import Image

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "benchmark_visual_search.py"


def _load_benchmark() -> ModuleType:
    spec = importlib.util.spec_from_file_location("benchmark_visual_search", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


bench = _load_benchmark()


def _write_fake_batch(path: Path, n: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    batch = {
        b"data": rng.integers(0, 256, size=(n, 3072), dtype=np.uint8),
        b"labels": [i % 10 for i in range(n)],
    }
    with open(path, "wb") as handle:
        pickle.dump(batch, handle)


def test_load_split_reads_cifar_batch_format(tmp_path: Path) -> None:
    root = tmp_path / "cifar"
    root.mkdir()
    _write_fake_batch(root / "data_batch_1", n=7, seed=1)
    _write_fake_batch(root / "data_batch_2", n=5, seed=2)

    images, labels = bench.load_split(root, ["data_batch_1", "data_batch_2"])

    assert images.shape == (12, 3, 32, 32)
    assert images.dtype == np.uint8
    assert labels.shape == (12,)
    assert labels.dtype == np.int64
    assert set(labels.tolist()) <= set(range(10))


def test_to_png_bytes_roundtrips_pixels() -> None:
    rng = np.random.default_rng(3)
    image = rng.integers(0, 256, size=(3, 32, 32), dtype=np.uint8)

    payload = bench.to_png_bytes(image)

    assert payload.startswith(b"\x89PNG")
    decoded = np.transpose(np.asarray(Image.open(io.BytesIO(payload))), (2, 0, 1))
    np.testing.assert_array_equal(decoded, image)


def test_relevance_sets_partition_the_gallery() -> None:
    labels = np.asarray([0, 1, 0, 2, 1, 0], dtype=np.int64)
    by_class = bench.relevance_sets(labels)

    assert by_class[0] == {0, 2, 5}
    assert by_class[1] == {1, 4}
    assert by_class[2] == {3}
    # Every gallery id belongs to exactly one class set.
    assert set().union(*by_class.values()) == set(range(len(labels)))


def test_evaluate_combo_reports_bounded_metrics() -> None:
    """End-to-end combo evaluation on a tiny synthetic index."""
    from app.ml.vector_index import VectorIndex

    rng = np.random.default_rng(5)
    gallery = rng.normal(size=(40, 8))
    gallery /= np.linalg.norm(gallery, axis=1, keepdims=True)
    gallery_labels = np.asarray([i % 4 for i in range(40)], dtype=np.int64)
    queries = gallery[:10].copy()
    query_labels = gallery_labels[:10].copy()

    index = VectorIndex()
    for item_id, vector in enumerate(gallery):
        index.add(item_id, vector)

    result = bench.evaluate_combo(
        index, queries, query_labels, bench.relevance_sets(gallery_labels), k=10
    )

    assert 0.0 <= float(result["map"]) <= 1.0
    assert result["queries"] == 10
    assert 0.0 <= float(result["p_at_k"]["p@1"]) <= 1.0
    # The query IS a gallery member here, so top-1 must be the exact match
    # (this checks wiring, not model quality).
    assert float(result["p_at_k"]["p@1"]) == 1.0


def test_scale_benchmark_runs_both_backends() -> None:
    report = bench.scale_benchmark(n=300, dim=16, seed=11)

    assert report["n"] == 300 and report["dim"] == 16
    assert "numpy" in report["backends"]
    numpy_stats = report["backends"]["numpy"]
    assert numpy_stats["build_seconds"] > 0
    assert numpy_stats["mean_search_ms"] > 0
    assert numpy_stats["structural_index_mb"] == round(300 * 16 * 8 / (1024 * 1024), 2)
    from app.ml.vector_index import faiss_available

    if faiss_available():
        faiss_stats = report["backends"]["faiss"]
        assert faiss_stats["build_seconds"] > 0
        assert faiss_stats["structural_index_mb"] == round(300 * 16 * 4 / (1024 * 1024), 2)
    else:
        assert "skipped" in report["backends"]["faiss"]


def test_environment_report_is_json_serialisable() -> None:
    import json

    info = bench.environment_report()
    json.dumps(info)  # must not raise
    assert info["cuda_available"] is False
    assert isinstance(info["cpu_count"], int) and info["cpu_count"] >= 1
