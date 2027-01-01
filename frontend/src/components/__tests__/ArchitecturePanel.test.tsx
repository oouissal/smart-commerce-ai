/**
 * ArchitecturePanel renders the deployed retrieval pipeline plus the live
 * backend state disclosed by GET /api/monitoring/summary.
 *
 * Every chip, tone and count asserted here comes from the stubbed response —
 * the panel never invents a value, and a failed request degrades to a muted
 * note while the diagram keeps rendering.
 */

import { screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { ArchitecturePanel } from "../ArchitecturePanel";
import { errorEnvelope, stubFetch } from "../../test/mockFetch";
import { renderWithRouter } from "../../test/renderWithRouter";
import type { MonitoringSummary } from "../../types";

const SUMMARY: MonitoringSummary = {
  pipeline: {
    total_runs: 4,
    successful_runs: 3,
    failed_runs: 1,
    last_run_status: "success",
    last_run_finished_at: "2027-01-01T00:00:00+00:00",
  },
  price_predictions_total: 12,
  pricing_simulations_total: 3,
  models: {
    price_model: "available",
    visual_index_vectors: "60",
    semantic_index_products: "60",
    visual_encoder: "clip",
    vector_index_backend: "faiss",
  },
};

afterEach(() => {
  vi.unstubAllGlobals();
});

/** The four `.arch-node` steps, in flow order. */
function flowNodes(): HTMLElement[] {
  return Array.from(document.querySelectorAll<HTMLElement>(".arch-node"));
}

describe("ArchitecturePanel", () => {
  it("renders the five-stage retrieval flow", async () => {
    stubFetch({ body: SUMMARY });
    renderWithRouter(<ArchitecturePanel />);

    await waitFor(() => expect(screen.getByTestId("arch-flow")).toBeInTheDocument());

    const nodes = flowNodes();
    expect(nodes).toHaveLength(5);
    expect(screen.getByText("Image")).toBeInTheDocument();
    expect(screen.getByText("Encoder")).toBeInTheDocument();
    expect(screen.getByText("Embeddings")).toBeInTheDocument();
    expect(screen.getByText("FAISS / NumPy")).toBeInTheDocument();
    expect(screen.getByText("Retrieval results")).toBeInTheDocument();
    // The image, embedding and ranking steps describe structure, not a
    // backend-disclosed value, so they never carry a backend tone.
    expect(nodes[0]).not.toHaveClass("tone-clip");
    expect(nodes[2]).not.toHaveClass("tone-clip");
    expect(nodes[4]).not.toHaveClass("tone-clip");
  });

  it("surfaces the live encoder and index backend from monitoring", async () => {
    stubFetch({ body: SUMMARY });
    renderWithRouter(<ArchitecturePanel />);

    await waitFor(() => expect(screen.getByTestId("arch-live-chip")).toBeInTheDocument());

    expect(screen.getByTestId("arch-live-chip")).toHaveTextContent("live from /monitoring/summary");
    expect(screen.getByText("clip")).toBeInTheDocument();
    expect(screen.getByText("faiss")).toBeInTheDocument();

    const [, encoder, , index] = flowNodes();
    expect(encoder).toHaveClass("tone-clip");
    expect(index).toHaveClass("tone-clip");
  });

  it("maps the histogram encoder and numpy index to their own tone", async () => {
    stubFetch({
      body: {
        ...SUMMARY,
        models: { ...SUMMARY.models, visual_encoder: "histogram", vector_index_backend: "numpy" },
      },
    });
    renderWithRouter(<ArchitecturePanel />);

    await waitFor(() => expect(screen.getByTestId("arch-flow")).toBeInTheDocument());

    const [, encoder, , index] = flowNodes();
    expect(encoder).toHaveClass("tone-hist");
    expect(index).toHaveClass("tone-hist");
  });

  it("adds no tone for a backend it does not recognise", async () => {
    stubFetch({
      body: {
        ...SUMMARY,
        models: { ...SUMMARY.models, visual_encoder: "made-up", vector_index_backend: "other" },
      },
    });
    renderWithRouter(<ArchitecturePanel />);

    await waitFor(() => expect(screen.getByTestId("arch-flow")).toBeInTheDocument());

    const [, encoder, , index] = flowNodes();
    expect(encoder).not.toHaveClass("tone-clip");
    expect(encoder).not.toHaveClass("tone-hist");
    expect(index).not.toHaveClass("tone-clip");
    expect(index).not.toHaveClass("tone-hist");
  });

  it("degrades to placeholders when monitoring omits model details", async () => {
    stubFetch({ body: { ...SUMMARY, models: undefined } });
    renderWithRouter(<ArchitecturePanel />);

    await waitFor(() => expect(screen.getByTestId("arch-semantic-products")).toBeInTheDocument());

    expect(screen.queryByTestId("arch-live-chip")).not.toBeInTheDocument();
    expect(screen.getByTestId("arch-semantic-products")).toHaveTextContent(
      "index size unavailable",
    );
    expect(screen.getByText("encoder not disclosed yet")).toBeInTheDocument();
    expect(screen.getByTestId("arch-facts")).toHaveTextContent("—");
  });

  it("reports the semantic index size when it is disclosed", async () => {
    stubFetch({ body: SUMMARY });
    renderWithRouter(<ArchitecturePanel />);

    await waitFor(() =>
      expect(screen.getByTestId("arch-semantic-products")).toHaveTextContent("60 products indexed"),
    );
  });

  it("lists the live model and pipeline state", async () => {
    stubFetch({ body: SUMMARY });
    renderWithRouter(<ArchitecturePanel />);

    await waitFor(() => expect(screen.getByTestId("arch-facts")).toBeInTheDocument());

    const facts = screen.getByTestId("arch-facts");
    expect(facts).toHaveTextContent("Visual vectors: 60");
    expect(facts).toHaveTextContent("Semantic products: 60");
    expect(facts).toHaveTextContent("Price model: available");
    expect(facts).toHaveTextContent("Pipeline runs: 4");
  });

  it("shows a muted fallback when monitoring cannot be reached", async () => {
    stubFetch(errorEnvelope("service_unavailable", "monitoring endpoint down", 503));
    renderWithRouter(<ArchitecturePanel />);

    await waitFor(() => expect(screen.getByTestId("arch-fallback")).toBeInTheDocument());

    expect(screen.getByTestId("arch-fallback")).toHaveTextContent("could not be reached");
    // The structural diagram still renders — only live values are withheld.
    expect(screen.getByTestId("arch-flow")).toBeInTheDocument();
    expect(screen.queryByTestId("arch-live-chip")).not.toBeInTheDocument();
  });

  it("ignores a monitoring response that arrives after unmount", async () => {
    let resolveFetch: (value: unknown) => void = () => undefined;
    vi.stubGlobal(
      "fetch",
      vi.fn().mockReturnValue(
        new Promise((resolve) => {
          resolveFetch = resolve;
        }),
      ),
    );

    const { unmount } = renderWithRouter(<ArchitecturePanel />);
    unmount();

    resolveFetch({ ok: true, status: 200, json: async () => SUMMARY });
    // Give the pending promise a chance to settle; an unhandled rejection or
    // a post-unmount setState would fail the run.
    await new Promise((resolve) => setTimeout(resolve, 10));
    expect(screen.queryByTestId("architecture-panel")).not.toBeInTheDocument();
  });
});
