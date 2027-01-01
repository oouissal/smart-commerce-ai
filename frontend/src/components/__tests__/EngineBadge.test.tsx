/** EngineBadge renders the backend-disclosed `engine` value, nothing else. */

import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { EngineBadge } from "../EngineBadge";

describe("EngineBadge", () => {
  it("labels the CLIP visual backend", () => {
    render(<EngineBadge engine="clip" />);
    const badge = screen.getByTestId("engine-badge");
    expect(badge).toHaveTextContent("CLIP ViT-B/32");
    expect(badge).toHaveAttribute("data-engine", "clip");
  });

  it("labels the histogram fallback", () => {
    render(<EngineBadge engine="histogram" />);
    expect(screen.getByTestId("engine-badge")).toHaveTextContent("Histogram 64-d");
  });

  it("labels the TF-IDF semantic backend", () => {
    render(<EngineBadge engine="tfidf" />);
    expect(screen.getByTestId("engine-badge")).toHaveTextContent("TF-IDF");
  });

  it("never guesses an unknown engine", () => {
    render(<EngineBadge engine="something-new" />);
    const badge = screen.getByTestId("engine-badge");
    expect(badge).toHaveTextContent("unknown");
    expect(badge).toHaveAttribute("data-engine", "something-new");
  });

  it("renders unknown when the field is absent", () => {
    render(<EngineBadge />);
    expect(screen.getByTestId("engine-badge")).toHaveAttribute("data-engine", "unknown");
  });
});
