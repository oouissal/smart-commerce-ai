/** Controlled search input with an explicit submit affordance. */

import { useState, type FormEvent } from "react";

interface SearchBarProps {
  onSearch: (query: string) => void;
  disabled?: boolean;
  initial?: string;
  placeholder?: string;
}

export function SearchBar({
  onSearch,
  disabled = false,
  initial = "",
  placeholder = "Search products…",
}: SearchBarProps) {
  const [query, setQuery] = useState(initial);

  function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const trimmed = query.trim();
    if (!trimmed || disabled) return;
    onSearch(trimmed);
  }

  return (
    <form className="search-bar" onSubmit={handleSubmit} role="search">
      <input
        type="search"
        value={query}
        onChange={(event) => setQuery(event.target.value)}
        placeholder={placeholder}
        aria-label="Search query"
        disabled={disabled}
      />
      <button type="submit" disabled={disabled || query.trim().length === 0}>
        Search
      </button>
    </form>
  );
}
