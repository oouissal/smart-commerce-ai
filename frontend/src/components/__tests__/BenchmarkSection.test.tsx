/**
 * BenchmarkSection state tests — every number here is asserted against the
 * stubbed report body; the component itself must never invent values.
 */

import { screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { BenchmarkSection } from "../BenchmarkSection";
import { stubFetch, stubNetworkFailure } from "../../test/mockFetch";
import { renderWithRouter } from "../../test/renderWithRouter";
import type { VisualBenchmarkStatus } from "../../types";

/** Structurally faithful miniature of the real CIFAR-10 report. */
const REPORT = {
  report: "visual-search-bench-v1",
  generated_at: "2027-01-01T00:18:33+00:00",
  environment: {
    python: "3.13.7",
    platform: "Windows-11",
    processor: "Intel64",
    cpu_count: 8,
    numpy: "2.2.1",
    faiss_installed: true,
    clip_dependencies_installed: true,
    cuda_available: false,
    torch: "2.16.0+cpu",
    torch_cuda_available: false,
    transformers: "5.27.1",
  },
  dataset: {
    name: "CIFAR-10",
    gallery_size: 10000,
    query_size: 2000,
    classes: 10,
    gallery_source: "train split",
    query_source: "test split (disjoint — a query is never its own match)",
    relevance: "same class label (dataset metadata, never model-produced)",
    random_baseline_p_at_1: 0.1,
    seed: 7,
  },
  encoders: {
    histogram: {
      gallery_seconds: 94.228,
      query_seconds: 17.493,
      gallery_ms_per_image: 9.423,
      query_ms_per_image: 8.747,
      dim: 64,
    },
    clip: {
      gallery_seconds: 902.125,
      query_seconds: 100.442,
      gallery_ms_per_image: 90.213,
      query_ms_per_image: 50.221,
      dim: 512,
    },
  },
  combos: {
    "clip+faiss": {
      quality: {
        queries: 2000,
        mean_latency_ms: 1.8245,
        p_at_k: { "p@1": 0.8905, "p@3": 0.8823, "p@5": 0.8797, "p@10": 0.8722 },
        r_at_k: { "r@1": 0.0009 },
        ndcg_at_k: { "ndcg@10": 0.8759 },
        map: 0.8351,
      },
      index_build_seconds: 0.223,
      structural_index_bytes: 20480000,
      structural_index_mb: 19.53,
    },
    "histogram+numpy": {
      quality: {
        queries: 2000,
        mean_latency_ms: 0.3793,
        p_at_k: { "p@1": 0.321 },
        r_at_k: { "r@1": 0.0003 },
        ndcg_at_k: { "ndcg@10": 0.2751 },
        map: 0.1529,
      },
      index_build_seconds: 0.115,
      structural_index_bytes: 5120000,
      structural_index_mb: 4.88,
    },
  },
  scale_benchmark: {
    dim512: {
      n: 50000,
      dim: 512,
      backends: {
        numpy: { build_seconds: 0.935, mean_search_ms: 5.044, structural_index_mb: 195.31 },
        faiss: { build_seconds: 0.998, mean_search_ms: 6.764, structural_index_mb: 97.66 },
      },
    },
  },
  clip_skip_reason: null,
  memory: {
    peak_rss_mb_marks: { start: 58.2 },
    final_peak_rss_mb: 1420.5859375,
  },
  wall_clock_seconds: 1339.8,
};

function statusBody(partial: Partial<VisualBenchmarkStatus>): VisualBenchmarkStatus {
  return {
    status: "completed",
    report: null,
    detail: null,
    report_file: null,
    checked_at: "2027-01-01T01:00:00+00:00",
    ...partial,
  };
}

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("BenchmarkSection", () => {
  it("shows a checking state before the status resolves", () => {
    vi.stubGlobal("fetch", vi.fn().mockReturnValue(new Promise(() => undefined)));
    renderWithRouter(<BenchmarkSection />);
    expect(screen.getByTestId("benchmark-status")).toHaveTextContent("Checking");
    expect(screen.queryByTestId("benchmark-metrics")).not.toBeInTheDocument();
  });

  it("renders the completed report verbatim", async () => {
    stubFetch({
      body: statusBody({ status: "completed", report: REPORT, report_file: "bench.json" }),
    });
    renderWithRouter(<BenchmarkSection />);

    await waitFor(() =>
      expect(screen.getByTestId("benchmark-status")).toHaveTextContent("Completed"),
    );
    expect(screen.getByTestId("benchmark-metrics")).toBeInTheDocument();

    // Dataset facts
    expect(screen.getByText("CIFAR-10")).toBeInTheDocument();
    expect(screen.getByText("10000")).toBeInTheDocument();
    // Real quality numbers from the report
    expect(screen.getByText("0.8905")).toBeInTheDocument();
    expect(screen.getByText("0.3210")).toBeInTheDocument();
    // Derived presentation of real values: 1339.8s → 22.3 min, RSS → 1421 MiB
    expect(screen.getByText("22.3 min")).toBeInTheDocument();
    expect(screen.getByText("1421 MiB")).toBeInTheDocument();
    // Combo + environment disclosure
    expect(screen.getByText("clip+faiss")).toBeInTheDocument();
    expect(screen.getByText(/torch 2\.16\.0\+cpu/)).toBeInTheDocument();
    expect(screen.getByText(/CUDA no/)).toBeInTheDocument();
    expect(screen.getByText("bench.json")).toBeInTheDocument();
  });

  it("shows a live running state with the marker detail", async () => {
    stubFetch({
      body: statusBody({ status: "running", detail: "started 2027-01-01T01:00:00 pid 42" }),
    });
    renderWithRouter(<BenchmarkSection />);

    await waitFor(() =>
      expect(screen.getByTestId("benchmark-status")).toHaveTextContent("Running"),
    );
    expect(screen.getByTestId("benchmark-running")).toBeInTheDocument();
    expect(screen.getByText(/pid 42/)).toBeInTheDocument();
    expect(screen.queryByTestId("benchmark-metrics")).not.toBeInTheDocument();
  });

  it("shows a failed state with the runner detail", async () => {
    stubFetch({
      body: statusBody({ status: "failed", detail: "benchmark exited with code 1" }),
    });
    renderWithRouter(<BenchmarkSection />);

    await waitFor(() => expect(screen.getByTestId("benchmark-status")).toHaveTextContent("Failed"));
    expect(screen.getByTestId("benchmark-failed")).toBeInTheDocument();
    expect(screen.getByText(/exited with code 1/)).toBeInTheDocument();
    expect(screen.queryByTestId("benchmark-metrics")).not.toBeInTheDocument();
  });

  it("shows the not-yet-available state without a report", async () => {
    stubFetch({
      body: statusBody({
        status: "unavailable",
        detail: "No benchmark report found. Run scripts/run_visual_benchmark.ps1 to generate one.",
      }),
    });
    renderWithRouter(<BenchmarkSection />);

    await waitFor(() =>
      expect(screen.getByTestId("benchmark-status")).toHaveTextContent("Not yet available"),
    );
    expect(screen.getByTestId("benchmark-unavailable")).toBeInTheDocument();
    expect(screen.queryByTestId("benchmark-metrics")).not.toBeInTheDocument();
  });

  it("degrades to unavailable when the endpoint cannot be reached", async () => {
    stubNetworkFailure();
    renderWithRouter(<BenchmarkSection />);

    await waitFor(() =>
      expect(screen.getByTestId("benchmark-status")).toHaveTextContent("Not yet available"),
    );
    expect(screen.getByTestId("benchmark-unavailable")).toBeInTheDocument();
    expect(screen.getByText(/Network error/)).toBeInTheDocument();
  });
});
