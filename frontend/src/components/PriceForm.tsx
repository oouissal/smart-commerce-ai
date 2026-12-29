/**
 * Price estimate form.
 *
 * Client-side constraints mirror the backend schema (rating 0-5, non-negative
 * counts, positive weight) so most invalid input never hits the wire; the
 * backend error envelope is still rendered when the API rejects a request.
 */

import { useState, type FormEvent } from "react";
import { api } from "../api/client";
import { ErrorBanner } from "./ErrorBanner";
import type { PriceResponse } from "../types";

const CATEGORIES = [
  "electronics",
  "fashion",
  "home",
  "sports",
  "beauty",
  "books",
  "toys",
  "grocery",
];

interface FormState {
  category: string;
  brand: string;
  rating: number;
  num_reviews: number;
  weight_kg: number;
  warranty_months: number;
}

const INITIAL: FormState = {
  category: "electronics",
  brand: "generic",
  rating: 4.0,
  num_reviews: 10,
  weight_kg: 1.0,
  warranty_months: 12,
};

export function PriceForm() {
  const [form, setForm] = useState<FormState>(INITIAL);
  const [result, setResult] = useState<PriceResponse | null>(null);
  const [error, setError] = useState<Error | null>(null);
  const [loading, setLoading] = useState(false);
  const [localError, setLocalError] = useState<string | null>(null);

  function update<K extends keyof FormState>(key: K, value: FormState[K]) {
    setForm((current) => ({ ...current, [key]: value }));
  }

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setError(null);
    setResult(null);
    setLocalError(null);

    if (form.rating < 0 || form.rating > 5) {
      setLocalError("Rating must be between 0 and 5.");
      return;
    }
    if (form.weight_kg <= 0) {
      setLocalError("Weight must be greater than 0.");
      return;
    }
    if (form.num_reviews < 0 || form.warranty_months < 0) {
      setLocalError("Review count and warranty cannot be negative.");
      return;
    }

    setLoading(true);
    try {
      const prediction = await api.predictPrice(form);
      setResult(prediction);
    } catch (caught) {
      setError(caught instanceof Error ? caught : new Error(String(caught)));
    } finally {
      setLoading(false);
    }
  }

  return (
    <form className="price-form" onSubmit={handleSubmit} data-testid="price-form" noValidate>
      <label>
        Category
        <select value={form.category} onChange={(event) => update("category", event.target.value)}>
          {CATEGORIES.map((category) => (
            <option key={category} value={category}>
              {category}
            </option>
          ))}
        </select>
      </label>

      <label>
        Brand
        <input
          type="text"
          value={form.brand}
          onChange={(event) => update("brand", event.target.value)}
        />
      </label>

      <label>
        Rating (0–5)
        <input
          type="number"
          step="0.1"
          min="0"
          max="5"
          value={form.rating}
          onChange={(event) => update("rating", Number(event.target.value))}
        />
      </label>

      <label>
        Reviews
        <input
          type="number"
          min="0"
          value={form.num_reviews}
          onChange={(event) => update("num_reviews", Number(event.target.value))}
        />
      </label>

      <label>
        Weight (kg)
        <input
          type="number"
          step="0.1"
          min="0.1"
          value={form.weight_kg}
          onChange={(event) => update("weight_kg", Number(event.target.value))}
        />
      </label>

      <label>
        Warranty (months)
        <input
          type="number"
          min="0"
          value={form.warranty_months}
          onChange={(event) => update("warranty_months", Number(event.target.value))}
        />
      </label>

      {localError && (
        <p role="alert" data-testid="form-validation-error">
          {localError}
        </p>
      )}
      <ErrorBanner error={error} onDismiss={() => setError(null)} />

      <button type="submit" disabled={loading}>
        {loading ? "Estimating…" : "Estimate price"}
      </button>

      {result && (
        <div className="price-result" data-testid="price-result">
          <span className="price-amount">
            {result.currency} {result.predicted_price.toFixed(2)}
          </span>
          <span className="model-version">model: {result.model_version}</span>
        </div>
      )}
    </form>
  );
}
