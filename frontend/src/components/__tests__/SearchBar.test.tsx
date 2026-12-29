import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { SearchBar } from "../SearchBar";

describe("SearchBar", () => {
  it("submits the trimmed query", async () => {
    const onSearch = vi.fn();
    render(<SearchBar onSearch={onSearch} />);
    const input = screen.getByRole("searchbox", { name: "Search query" });

    await userEvent.type(input, "  wireless  ");
    await userEvent.click(screen.getByRole("button", { name: "Search" }));

    expect(onSearch).toHaveBeenCalledWith("wireless");
  });

  it("does not submit an empty or whitespace query", async () => {
    const onSearch = vi.fn();
    render(<SearchBar onSearch={onSearch} />);
    await userEvent.click(screen.getByRole("button", { name: "Search" }));
    expect(onSearch).not.toHaveBeenCalled();
  });

  it("keeps the submit button disabled until there is input", () => {
    render(<SearchBar onSearch={vi.fn()} />);
    expect(screen.getByRole("button", { name: "Search" })).toBeDisabled();
  });

  it("submits on Enter", async () => {
    const onSearch = vi.fn();
    render(<SearchBar onSearch={onSearch} />);
    const input = screen.getByRole("searchbox", { name: "Search query" });
    await userEvent.type(input, "shoes{Enter}");
    expect(onSearch).toHaveBeenCalledWith("shoes");
  });

  it("ignores submission while disabled", async () => {
    const onSearch = vi.fn();
    render(<SearchBar onSearch={onSearch} initial="query" disabled />);
    expect(screen.getByRole("button", { name: "Search" })).toBeDisabled();
    await userEvent.click(screen.getByRole("button", { name: "Search" }));
    expect(onSearch).not.toHaveBeenCalled();
  });
});
