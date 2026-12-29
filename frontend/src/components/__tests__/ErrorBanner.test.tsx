import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { ApiError } from "../../api/client";
import { ErrorBanner } from "../ErrorBanner";

describe("ErrorBanner", () => {
  it("renders nothing without an error", () => {
    const { container } = render(<ErrorBanner error={null} />);
    expect(container.firstChild).toBeNull();
  });

  it("shows the message, code and status from the envelope", () => {
    render(<ErrorBanner error={new ApiError("Product 42 not found", "not_found", 404)} />);
    expect(screen.getByTestId("error-message")).toHaveTextContent("Product 42 not found");
    expect(screen.getByTestId("error-code")).toHaveTextContent("not_found (404)");
    expect(screen.getByRole("alert")).toBeInTheDocument();
  });

  it("renders plain errors without a code badge", () => {
    render(<ErrorBanner error={new Error("boom")} />);
    expect(screen.getByTestId("error-message")).toHaveTextContent("boom");
    expect(screen.getByTestId("error-code")).toHaveTextContent("error");
  });

  it("calls onDismiss when the dismiss button is clicked", async () => {
    const onDismiss = vi.fn();
    render(<ErrorBanner error={new Error("boom")} onDismiss={onDismiss} />);
    await userEvent.click(screen.getByRole("button", { name: "Dismiss error" }));
    expect(onDismiss).toHaveBeenCalledTimes(1);
  });

  it("hides the dismiss button when no handler is given", () => {
    render(<ErrorBanner error={new Error("boom")} />);
    expect(screen.queryByRole("button")).not.toBeInTheDocument();
  });
});
