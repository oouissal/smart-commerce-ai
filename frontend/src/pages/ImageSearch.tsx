/** Visual search: upload an image, rank the catalogue by visual similarity. */

import { useState } from "react";
import { ApiError, api } from "../api/client";
import { EngineBadge } from "../components/EngineBadge";
import { ErrorBanner } from "../components/ErrorBanner";
import { ImageUploader } from "../components/ImageUploader";
import { LoadingSpinner } from "../components/LoadingSpinner";
import { ScoredResults } from "../components/ScoredResults";
import type { SearchResponse } from "../types";

export function ImageSearch() {
  const [response, setResponse] = useState<SearchResponse | null>(null);
  const [error, setError] = useState<ApiError | Error | null>(null);
  const [loading, setLoading] = useState(false);

  async function handleFile(file: File) {
    setLoading(true);
    setError(null);
    setResponse(null);
    try {
      setResponse(await api.visualSearch(file, 12));
    } catch (caught) {
      if (caught instanceof Error) setError(caught);
    } finally {
      setLoading(false);
    }
  }

  return (
    <section data-testid="image-search-page">
      <header className="page-header">
        <h1>Visual search</h1>
      </header>

      <p className="hint">Upload a product photo to find visually similar items.</p>
      <ImageUploader onFile={handleFile} disabled={loading} />

      {loading && <LoadingSpinner label="Analysing image…" />}
      <ErrorBanner
        error={error instanceof ApiError || error instanceof Error ? error : null}
        onDismiss={() => setError(null)}
      />

      {response && !loading && (
        <>
          <div className="result-meta">
            <p className="result-count" data-testid="visual-count">
              {response.count} similar product{response.count === 1 ? "" : "s"}
            </p>
            <EngineBadge engine={response.engine} />
          </div>
          <ScoredResults results={response.results} />
        </>
      )}
    </section>
  );
}
