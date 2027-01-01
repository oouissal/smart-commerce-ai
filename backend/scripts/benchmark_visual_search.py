"""Benchmark visual search: histogram vs CLIP, numpy vs FAISS — on CIFAR-10.

Why this protocol
-----------------
The Phase 0 audit showed the original search evaluation queried the
catalogue with the indexed items themselves (identity matching, mAP = 1.0 by
construction). This benchmark measures the *actual* retrieval problem:

* **Dataset** — CIFAR-10 (real photographs, 10 classes). The gallery is
  taken from the 50,000-image *train* split and the queries from the
  10,000-image *test* split, so no query can ever be one of its own
  matches (zero identity leakage by construction). Relevance is the class
  label from the dataset metadata — never produced by the models under
  test.
* **Encoders** — the existing deterministic ``histogram`` (64-dim) vs CLIP
  ViT-B/32 (512-dim, CPU-only forward pass), both L2-normalised so cosine
  similarity is comparable.
* **Index backends** — numpy (float64 exact) vs FAISS ``IndexFlatIP``
  (float32 exact) over the same vectors, so backend differences show up
  only as latency/memory, not as different problems.
* **Scale check** — random unit vectors at the two real dimensions (64 and
  512) at N = 50k to show where FAISS actually starts to pay off on this
  machine, without pretending the small demo catalogue needs it.
* **Metrics** — P@K / R@K / NDCG@K (K in 1,3,5,10) and mAP@10, mean search
  latency, encode time, index build time, structural index memory and peak
  process RSS. Everything reported here is measured in this run.

Usage:
    python scripts/benchmark_visual_search.py [--gallery-size 10000]
        [--query-size 2000] [--scale-n 50000] [--skip-clip] [--skip-scale]
        [--torch-threads 0] [--out-dir ../artifacts/reports]

Report: ``visual-search-bench-v1_<date>.json``.
"""

from __future__ import annotations

import argparse
import importlib.util
import io
import json
import os
import pickle
import platform
import sys
import tarfile
import time
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from app.ml.image_encoder import ClipEncoder, HistogramEncoder, ImageEncoder, clip_available
from app.ml.vector_index import (
    create_vector_index,
    faiss_available,
)

REPORT_VERSION = "visual-search-bench-v1"
CIFAR_URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
CIFAR_DIRNAME = "cifar-10-batches-py"
TRAIN_BATCHES = [f"data_batch_{i}" for i in range(1, 6)]
TEST_BATCHES = ["test_batch"]
N_CLASSES = 10


# -- shared metric helpers (same definitions as evaluate_search.py) ---------
_METRICS: Any = None


def _load_metrics() -> Any:
    """Import the metric functions used by evaluate_search.py (single source)."""
    global _METRICS
    if _METRICS is None:
        path = BACKEND_DIR / "scripts" / "evaluate_search.py"
        spec = importlib.util.spec_from_file_location("eval_search_metrics", path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _METRICS = module
    return _METRICS


# -- resource helpers ------------------------------------------------------
def peak_rss_mb() -> float | None:
    """Peak resident set size of this process in MiB (None if unavailable)."""
    try:
        if sys.platform == "win32":
            import ctypes
            from ctypes import wintypes

            class PROCESS_MEMORY_COUNTERS(ctypes.Structure):  # type: ignore[misc]
                _fields_ = [  # noqa: RUF012 - ctypes requires a plain list
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            counters = PROCESS_MEMORY_COUNTERS()
            counters.cb = ctypes.sizeof(counters)
            psapi = ctypes.windll.psapi
            psapi.GetProcessMemoryInfo.argtypes = [
                wintypes.HANDLE,
                ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
                wintypes.DWORD,
            ]
            psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            if psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
                return counters.PeakWorkingSetSize / (1024 * 1024)
            return None
        import resource

        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # ru_maxrss is KiB on Linux, bytes on macOS.
        return rss / 1024 if sys.platform != "darwin" else rss / (1024 * 1024)
    except Exception:
        return None


# -- CIFAR-10 loading ------------------------------------------------------
def ensure_cifar(dataset_dir: Path) -> Path:
    """Download (once) and extract CIFAR-10 into ``dataset_dir``."""
    root = dataset_dir / CIFAR_DIRNAME
    needed = [*TRAIN_BATCHES, *TEST_BATCHES]
    if all((root / name).is_file() for name in needed):
        return root
    dataset_dir.mkdir(parents=True, exist_ok=True)
    archive = dataset_dir / "cifar-10-python.tar.gz"
    if not archive.is_file():
        print(f"Downloading CIFAR-10 (~170 MB) to {archive} ...", flush=True)
        urllib.request.urlretrieve(CIFAR_URL, archive)
    print("Extracting CIFAR-10 ...", flush=True)
    with tarfile.open(archive, "r:gz") as tar:
        tar.extractall(dataset_dir, filter="data")
    if not all((root / name).is_file() for name in needed):
        raise RuntimeError(f"CIFAR-10 extraction incomplete under {root}")
    return root


def load_split(root: Path, files: list[str]) -> tuple[NDArray[np.uint8], NDArray[np.int64]]:
    """Load CIFAR batches as ``(n, 3, 32, 32)`` uint8 images + int64 labels."""
    images: list[NDArray[np.uint8]] = []
    labels: list[NDArray[np.int64]] = []
    for name in files:
        with open(root / name, "rb") as handle:
            batch = pickle.load(handle, encoding="bytes")
        data = np.asarray(batch[b"data"], dtype=np.uint8)
        images.append(data.reshape(-1, 3, 32, 32))
        labels.append(np.asarray(batch[b"labels"], dtype=np.int64))
    return np.concatenate(images), np.concatenate(labels)


def to_png_bytes(image_chw: NDArray[np.uint8]) -> bytes:
    """Encode a (3, 32, 32) CIFAR image as PNG bytes (deterministic)."""
    array = np.transpose(image_chw, (1, 2, 0))
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format="PNG")
    return buffer.getvalue()


# -- evaluation ------------------------------------------------------------
def relevance_sets(gallery_labels: NDArray[np.int64]) -> dict[int, set[int]]:
    """Gallery ids per class — the ground truth for every query of that class."""
    by_class: dict[int, set[int]] = {}
    for item_id, label in enumerate(gallery_labels.tolist()):
        by_class.setdefault(int(label), set()).add(item_id)
    return by_class


def evaluate_combo(
    index: Any,
    query_vectors: NDArray[np.float64],
    query_labels: NDArray[np.int64],
    by_class: dict[int, set[int]],
    k: int,
) -> dict[str, Any]:
    """Rank the gallery for every query; aggregate metrics + search latency."""
    metrics_mod = _load_metrics()
    scored: list[tuple[list[int], set[int], float]] = []
    for row, query_vector in enumerate(query_vectors):
        started = time.perf_counter()
        matches = index.search(query_vector, k=k)
        latency_ms = (time.perf_counter() - started) * 1000
        retrieved = [item_id for item_id, _ in matches]
        scored.append((retrieved, by_class[int(query_labels[row])], latency_ms))
    return metrics_mod._score_queries(scored)


def encode_phase(
    encoder: ImageEncoder,
    gallery_png: list[bytes],
    query_png: list[bytes],
    memory_marks: dict[str, float | None],
    label: str,
) -> tuple[NDArray[np.float64], NDArray[np.float64], dict[str, float]]:
    print(f"  encoding gallery ({len(gallery_png)}) with {label} ...", flush=True)
    started = time.perf_counter()
    gallery_vectors = encoder.encode_many(gallery_png)
    gallery_seconds = time.perf_counter() - started

    print(f"  encoding queries ({len(query_png)}) with {label} ...", flush=True)
    started = time.perf_counter()
    query_vectors = encoder.encode_many(query_png)
    query_seconds = time.perf_counter() - started

    memory_marks[f"after_encode_{label}"] = peak_rss_mb()
    return (
        gallery_vectors,
        query_vectors,
        {
            "gallery_seconds": round(gallery_seconds, 3),
            "query_seconds": round(query_seconds, 3),
            "gallery_ms_per_image": round(gallery_seconds * 1000 / max(len(gallery_png), 1), 3),
            "query_ms_per_image": round(query_seconds * 1000 / max(len(query_png), 1), 3),
            "dim": int(gallery_vectors.shape[1]),
        },
    )


def index_quality_phase(
    encoder_name: str,
    backend: str,
    gallery_vectors: NDArray[np.float64],
    query_vectors: NDArray[np.float64],
    query_labels: NDArray[np.int64],
    gallery_labels: NDArray[np.int64],
    k: int,
    memory_marks: dict[str, float | None],
) -> dict[str, Any]:
    by_class = relevance_sets(gallery_labels)
    index = create_vector_index(backend)

    print(f"  building {backend} index for {encoder_name} ...", flush=True)
    started = time.perf_counter()
    for item_id, vector in enumerate(gallery_vectors):
        index.add(item_id, vector)
    build_seconds = time.perf_counter() - started
    memory_marks[f"after_index_{encoder_name}_{backend}"] = peak_rss_mb()

    print(f"  querying {encoder_name} x {backend} ...", flush=True)
    quality = evaluate_combo(index, query_vectors, query_labels, by_class, k)
    structural_bytes = (
        gallery_vectors.nbytes
        if backend == "numpy"
        else int(gallery_vectors.shape[0] * gallery_vectors.shape[1] * 4)
    )
    return {
        "quality": quality,
        "index_build_seconds": round(build_seconds, 3),
        "structural_index_bytes": structural_bytes,
        "structural_index_mb": round(structural_bytes / (1024 * 1024), 2),
    }


def scale_benchmark(n: int, dim: int, seed: int, k: int = 10) -> dict[str, Any]:
    """Numpy vs FAISS on random unit vectors — pure index scaling, no model."""
    rng = np.random.default_rng(seed)
    vectors = rng.normal(size=(n, dim))
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    queries = rng.normal(size=(50, dim))
    queries /= np.linalg.norm(queries, axis=1, keepdims=True)

    report: dict[str, Any] = {"n": n, "dim": dim, "backends": {}}
    for backend in ("numpy", "faiss"):
        if backend == "faiss" and not faiss_available():
            report["backends"]["faiss"] = {"skipped": "faiss not installed"}
            continue
        index = create_vector_index(backend)
        started = time.perf_counter()
        for item_id, vector in enumerate(vectors):
            index.add(item_id, vector)
        build_seconds = time.perf_counter() - started

        started = time.perf_counter()
        for query in queries:
            index.search(query, k=k)
        search_seconds = time.perf_counter() - started

        structural = n * dim * (8 if backend == "numpy" else 4)
        report["backends"][backend] = {
            "build_seconds": round(build_seconds, 3),
            "mean_search_ms": round(search_seconds * 1000 / len(queries), 3),
            "structural_index_mb": round(structural / (1024 * 1024), 2),
        }
    return report


def environment_report() -> dict[str, Any]:
    info: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "processor": platform.processor() or "unknown",
        "cpu_count": os.cpu_count(),
        "numpy": np.__version__,
        "faiss_installed": faiss_available(),
        "clip_dependencies_installed": clip_available(),
        "cuda_available": False,  # encoders are CPU-only by design
    }
    try:
        import torch

        info["torch"] = torch.__version__
        info["torch_cuda_available"] = torch.cuda.is_available()
    except ImportError:
        info["torch"] = None
    try:
        import transformers

        info["transformers"] = transformers.__version__
    except ImportError:
        info["transformers"] = None
    return info


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gallery-size", type=int, default=10_000)
    parser.add_argument("--query-size", type=int, default=2_000)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--scale-n", type=int, default=50_000)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--skip-clip", action="store_true")
    parser.add_argument("--skip-scale", action="store_true")
    parser.add_argument("--torch-threads", type=int, default=0, help="0 = torch default")
    parser.add_argument(
        "--out-dir", type=Path, default=BACKEND_DIR.parent / "artifacts" / "reports"
    )
    parser.add_argument(
        "--dataset-dir", type=Path, default=BACKEND_DIR.parent / "artifacts" / "datasets"
    )
    args = parser.parse_args()

    if args.torch_threads > 0:
        import torch

        torch.set_num_threads(args.torch_threads)

    run_started = time.perf_counter()
    memory_marks: dict[str, float | None] = {"start": peak_rss_mb()}

    print("== CIFAR-10 visual search benchmark ==", flush=True)
    root = ensure_cifar(args.dataset_dir)
    train_x, train_y = load_split(root, TRAIN_BATCHES)
    test_x, test_y = load_split(root, TEST_BATCHES)
    gallery_x, gallery_labels = train_x[: args.gallery_size], train_y[: args.gallery_size]
    query_x, query_labels = test_x[: args.query_size], test_y[: args.query_size]
    print(
        f"gallery={len(gallery_x)} (train split), queries={len(query_x)} "
        f"(test split, disjoint), classes={N_CLASSES}",
        flush=True,
    )

    gallery_png = [to_png_bytes(image) for image in gallery_x]
    query_png = [to_png_bytes(image) for image in query_x]

    encoders: list[ImageEncoder] = [HistogramEncoder()]
    clip_note: str | None = None
    if args.skip_clip:
        clip_note = "disabled via --skip-clip"
    elif not clip_available():
        clip_note = "optional ML dependencies not installed"
    else:
        try:
            print("loading CLIP weights (first run may download ~600 MB) ...", flush=True)
            encoders.append(ClipEncoder("openai/clip-vit-base-patch32"))
        except Exception as exc:
            clip_note = f"CLIP unavailable: {type(exc).__name__}: {exc}"
    if clip_note:
        print(f"NOTE: skipping CLIP ({clip_note})", flush=True)

    encoded: dict[str, dict[str, Any]] = {}
    vectors: dict[str, tuple[NDArray[np.float64], NDArray[np.float64]]] = {}
    for encoder in encoders:
        gallery_vectors, query_vectors, timings = encode_phase(
            encoder, gallery_png, query_png, memory_marks, encoder.name
        )
        encoded[encoder.name] = timings
        vectors[encoder.name] = (gallery_vectors, query_vectors)

    combos: dict[str, dict[str, Any]] = {}
    backends = ["numpy"] + (["faiss"] if faiss_available() else [])
    for encoder_name, (gallery_vectors, query_vectors) in vectors.items():
        for backend in backends:
            combos[f"{encoder_name}+{backend}"] = index_quality_phase(
                encoder_name,
                backend,
                gallery_vectors,
                query_vectors,
                query_labels,
                gallery_labels,
                args.k,
                memory_marks,
            )

    scale: dict[str, Any] | None = None
    if not args.skip_scale:
        print(f"== scale check: {args.scale_n} random vectors ==", flush=True)
        scale = {
            "dim64": scale_benchmark(args.scale_n, 64, args.seed),
            "dim512": scale_benchmark(args.scale_n, 512, args.seed),
        }
        memory_marks["after_scale"] = peak_rss_mb()

    report = {
        "report": REPORT_VERSION,
        "generated_at": datetime.now(UTC).isoformat(),
        "environment": environment_report(),
        "dataset": {
            "name": "CIFAR-10",
            "gallery_size": len(gallery_x),
            "query_size": len(query_x),
            "classes": N_CLASSES,
            "gallery_source": "train split",
            "query_source": "test split (disjoint — a query is never its own match)",
            "relevance": "same class label (dataset metadata, never model-produced)",
            "random_baseline_p_at_1": round(1.0 / N_CLASSES, 4),
            "seed": args.seed,
        },
        "encoders": encoded,
        "combos": combos,
        "scale_benchmark": scale,
        "clip_skip_reason": clip_note,
        "memory": {
            "peak_rss_mb_marks": memory_marks,
            "final_peak_rss_mb": peak_rss_mb(),
        },
        "wall_clock_seconds": round(time.perf_counter() - run_started, 1),
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    date = datetime.now(UTC).strftime("%Y%m%d")
    out = args.out_dir / f"{REPORT_VERSION}_{date}.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # -- printed summary ---------------------------------------------------
    print("\n== quality (higher is better; random P@1 = 0.100) ==")
    header = f"{'combo':<22} {'P@1':>7} {'P@3':>7} {'P@10':>7} {'NDCG@10':>8} {'mAP@10':>8} {'search ms':>10} {'build s':>8}"
    print(header)
    print("-" * len(header))
    for name, entry in combos.items():
        quality = entry["quality"]
        print(
            f"{name:<22} {quality['p_at_k']['p@1']:>7.4f} "
            f"{quality['p_at_k']['p@3']:>7.4f} {quality['p_at_k']['p@10']:>7.4f} "
            f"{quality['ndcg_at_k']['ndcg@10']:>8.4f} {quality['map']:>8.4f} "
            f"{quality['mean_latency_ms']:>10.3f} {entry['index_build_seconds']:>8.2f}"
        )
    if scale:
        print("\n== scale check (random unit vectors) ==")
        for dim_name, entry in scale.items():
            for backend, stats in entry["backends"].items():
                if "skipped" in stats:
                    print(f"  {dim_name:<7} {backend:<6} skipped ({stats['skipped']})")
                else:
                    print(
                        f"  {dim_name:<7} {backend:<6} build {stats['build_seconds']:>7.2f}s  "
                        f"search {stats['mean_search_ms']:>7.3f} ms  "
                        f"memory {stats['structural_index_mb']:>8.1f} MB"
                    )
    print(f"\npeak RSS: {memory_marks.get('start')} -> {report['memory']['final_peak_rss_mb']} MiB")
    print(f"wall clock: {report['wall_clock_seconds']}s")
    print(f"Report written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
