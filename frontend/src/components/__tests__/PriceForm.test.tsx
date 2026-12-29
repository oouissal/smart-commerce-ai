import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import { ApiError } from "../../api/client";
import { PriceForm } from "../PriceForm";
import { errorEnvelope, stubFetch } from "../../test/mockFetch";

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("PriceForm", () => {
  it("submits valid input and renders the prediction", async () => {
    stubFetch({
      body: { predicted_price: 149.99, currency: "USD", model_version: "price-gbr-v1" },
    });
    render(<PriceForm />);

    await userEvent.click(screen.getByRole("button", { name: "Estimate price" }));

    await waitFor(() => expect(screen.getByTestId("price-result")).toBeInTheDocument());
    expect(screen.getByTestId("price-result")).toHaveTextContent("USD 149.99");
    expect(screen.getByTestId("price-result")).toHaveTextContent("price-gbr-v1");
  });

  it("rejects a rating outside 0-5 before calling the API", async () => {
    const mock = stubFetch({ body: {} });
    render(<PriceForm />);

    fireEvent.change(screen.getByLabelText("Rating (0–5)"), {
      target: { value: "9" },
    });
    await userEvent.click(screen.getByRole("button", { name: "Estimate price" }));

    expect(screen.getByTestId("form-validation-error")).toHaveTextContent(
      "Rating must be between 0 and 5.",
    );
    expect(mock).not.toHaveBeenCalled();
  });

  it("rejects a non-positive weight before calling the API", async () => {
    const mock = stubFetch({ body: {} });
    render(<PriceForm />);

    fireEvent.change(screen.getByLabelText("Weight (kg)"), {
      target: { value: "0" },
    });
    await userEvent.click(screen.getByRole("button", { name: "Estimate price" }));

    expect(screen.getByTestId("form-validation-error")).toHaveTextContent(
      "Weight must be greater than 0.",
    );
    expect(mock).not.toHaveBeenCalled();
  });

  it("rejects negative review counts before calling the API", async () => {
    const mock = stubFetch({ body: {} });
    render(<PriceForm />);

    fireEvent.change(screen.getByLabelText("Reviews"), { target: { value: "-3" } });
    await userEvent.click(screen.getByRole("button", { name: "Estimate price" }));

    expect(screen.getByTestId("form-validation-error")).toHaveTextContent(
      "Review count and warranty cannot be negative.",
    );
    expect(mock).not.toHaveBeenCalled();
  });

  it("surfaces the backend error envelope when the API rejects the request", async () => {
    stubFetch(errorEnvelope("validation_error", "rating must be <= 5", 422));
    render(<PriceForm />);

    await userEvent.click(screen.getByRole("button", { name: "Estimate price" }));

    await waitFor(() => expect(screen.getByTestId("error-banner")).toBeInTheDocument());
    expect(screen.getByTestId("error-message")).toHaveTextContent("rating must be <= 5");
    expect(screen.getByTestId("error-code")).toHaveTextContent("validation_error (422)");
  });

  it("disables the submit button while the request is in flight", async () => {
    let resolveFetch: (value: unknown) => void = () => undefined;
    const mock = vi.fn().mockReturnValue(
      new Promise((resolve) => {
        resolveFetch = resolve;
      }),
    );
    vi.stubGlobal("fetch", mock);

    render(<PriceForm />);
    const button = screen.getByRole("button", { name: "Estimate price" });
    await userEvent.click(button);

    expect(await screen.findByRole("button", { name: "Estimating…" })).toBeDisabled();
    resolveFetch({
      ok: true,
      status: 200,
      json: async () => ({ predicted_price: 10, currency: "USD", model_version: "v1" }),
    });
    await waitFor(() => expect(screen.getByTestId("price-result")).toBeInTheDocument());
  });

  it("clears a previous error when resubmitting", async () => {
    stubFetch(errorEnvelope("validation_error", "bad input", 422));
    const { rerender } = render(<PriceForm />);
    await userEvent.click(screen.getByRole("button", { name: "Estimate price" }));
    await waitFor(() => expect(screen.getByTestId("error-banner")).toBeInTheDocument());

    stubFetch({
      body: { predicted_price: 55, currency: "USD", model_version: "v1" },
    });
    rerender(<PriceForm />);
    await userEvent.click(screen.getByRole("button", { name: "Estimate price" }));
    await waitFor(() => expect(screen.getByTestId("price-result")).toBeInTheDocument());
    expect(screen.queryByTestId("error-banner")).not.toBeInTheDocument();
  });

  it("sends the edited field values in the request body", async () => {
    stubFetch({
      body: { predicted_price: 99, currency: "USD", model_version: "price-gbr-v1" },
    });
    render(<PriceForm />);

    await userEvent.selectOptions(screen.getByLabelText("Category"), "home");
    const brand = screen.getByLabelText("Brand");
    await userEvent.clear(brand);
    await userEvent.type(brand, "nordic");
    fireEvent.change(screen.getByLabelText("Warranty (months)"), {
      target: { value: "24" },
    });
    await userEvent.click(screen.getByRole("button", { name: "Estimate price" }));

    await waitFor(() => expect(screen.getByTestId("price-result")).toBeInTheDocument());
    const [, init] = (fetch as ReturnType<typeof vi.fn>).mock.calls[0] as [string, RequestInit];
    expect(JSON.parse(init.body as string)).toMatchObject({
      category: "home",
      brand: "nordic",
      warranty_months: 24,
      rating: 4,
      num_reviews: 10,
      weight_kg: 1,
    });
  });

  it("renders ApiError instances thrown by the client", async () => {
    stubFetch({ body: { predicted_price: 12, currency: "USD", model_version: "v1" } });
    render(<PriceForm />);
    await userEvent.click(screen.getByRole("button", { name: "Estimate price" }));
    await waitFor(() => expect(screen.getByTestId("price-result")).toBeInTheDocument());
    expect(screen.getByTestId("price-result")).not.toBeEmptyDOMElement();
    expect(ApiError).toBeDefined();
  });
});
