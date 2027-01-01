/** Semantic text search against the real API. */

import { useState } from "react";
import { ApiError, api } from "../api/client";
import { EngineBadge } from "../components/EngineBadge";
import { ErrorBanner } from "../components/ErrorBanner";
import { LoadingSpinner } from "../components/LoadingSpinner";
import { ScoredResults } from "../components/ScoredResults";
import { SearchBar } from "../components/SearchBar";
import type { SearchResponse } from "../types";

export function Search() {
  const [response, setResponse] = useState<SearchResponse | null>(null);
  const [error, setError] = useState<ApiError | null>(null);
  const [loading, setLoading] = useState(false);

  async function handleSearch(query: string) {
    setLoading(true);
    setError(null);
    try {
      setResponse(await api.semanticSearch(query, 12));
    } catch (caught) {
      if (caught instanceof ApiError) setError(caught);
      setResponse(null);
    } finally {
      setLoading(false);
    }
  }

  return (
    <section data-testid="search-page">
      <header className="page-header">
        <h1>Text search</h1>
      </header>

      <SearchBar onSearch={handleSearch} disabled={loading} placeholder="Search the catalogue…" />

      {loading && <LoadingSpinner label="Searching…" />}
      <ErrorBanner error={error} onDismiss={() => setError(null)} />

      {response && !loading && (
        <>
          <div className="result-meta">
            <p className="result-count" data-testid="search-count">
              {response.count} result{response.count === 1 ? "" : "s"} for “{response.query}”
            </p>
            <EngineBadge engine={response.engine} />
          </div>
          <ScoredResults results={response.results} />
        </>
      )}
    </section>
  );
}
