/** Shared hook for pages that render the analytics summary. */

import { useEffect, useState } from "react";
import { ApiError, api } from "../api/client";
import type { AnalyticsSummary } from "../types";

export interface AnalyticsSummaryState {
  summary: AnalyticsSummary | null;
  error: ApiError | null;
  loading: boolean;
}

/**
 * Load `/api/analytics/summary` once on mount.
 *
 * Cancellation-safe: a stale response can never overwrite state after the
 * component unmounted or `topLimit` changed.
 */
export function useAnalyticsSummary(topLimit: number): AnalyticsSummaryState {
  const [summary, setSummary] = useState<AnalyticsSummary | null>(null);
  const [error, setError] = useState<ApiError | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    api
      .analytics(topLimit)
      .then((data) => {
        if (!cancelled) setSummary(data);
      })
      .catch((caught: unknown) => {
        if (!cancelled && caught instanceof ApiError) setError(caught);
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [topLimit]);

  return { summary, error, loading };
}
