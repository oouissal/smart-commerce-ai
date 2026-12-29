/** Product listing with filters and server-side pagination. */

import { useCallback, useEffect, useState } from "react";
import { ApiError, api } from "../api/client";
import { ErrorBanner } from "../components/ErrorBanner";
import { LoadingSpinner } from "../components/LoadingSpinner";
import { Pagination } from "../components/Pagination";
import { ProductCard } from "../components/ProductCard";
import { SearchBar } from "../components/SearchBar";
import type { ProductPage } from "../types";

const PAGE_SIZE = 12;

export function Products() {
  const [page, setPage] = useState(1);
  const [search, setSearch] = useState("");
  const [category, setCategory] = useState("");
  const [data, setData] = useState<ProductPage | null>(null);
  const [error, setError] = useState<ApiError | null>(null);
  const [loading, setLoading] = useState(true);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const params: Record<string, string | number> = { page, page_size: PAGE_SIZE };
      if (search) params.search = search;
      if (category) params.category = category;
      setData(await api.products(params));
    } catch (caught) {
      if (caught instanceof ApiError) setError(caught);
    } finally {
      setLoading(false);
    }
  }, [page, search, category]);

  useEffect(() => {
    void load();
  }, [load]);

  return (
    <section data-testid="products-page">
      <header className="page-header">
        <h1>Products</h1>
      </header>

      <div className="filters">
        <SearchBar
          onSearch={(query) => {
            setPage(1);
            setSearch(query);
          }}
          placeholder="Filter by name or description…"
        />
        <label className="category-filter">
          Category
          <select
            value={category}
            onChange={(event) => {
              setPage(1);
              setCategory(event.target.value);
            }}
          >
            <option value="">All</option>
            <option value="electronics">electronics</option>
            <option value="fashion">fashion</option>
            <option value="home">home</option>
            <option value="sports">sports</option>
            <option value="beauty">beauty</option>
            <option value="books">books</option>
            <option value="toys">toys</option>
            <option value="grocery">grocery</option>
          </select>
        </label>
      </div>

      {loading && <LoadingSpinner label="Loading products…" />}
      <ErrorBanner error={error} onDismiss={() => setError(null)} />

      {data && !loading && (
        <>
          <p className="result-count" data-testid="result-count">
            {data.total} product{data.total === 1 ? "" : "s"} found
          </p>
          {data.items.length === 0 ? (
            <p className="empty" data-testid="empty-products">
              No products match your filters.
            </p>
          ) : (
            <div className="product-grid">
              {data.items.map((product) => (
                <ProductCard key={product.id} product={product} />
              ))}
            </div>
          )}
          <Pagination page={data.page} pages={data.pages} onChange={setPage} />
        </>
      )}
    </section>
  );
}
