/** Horizontal bar chart of products per category. */

import { formatMoney } from "../lib/format";
import type { CategoryBreakdownRow } from "../types";

interface CategoryBreakdownProps {
  rows: CategoryBreakdownRow[];
}

export function CategoryBreakdown({ rows }: CategoryBreakdownProps) {
  if (rows.length === 0) {
    return <p className="empty">No category data yet.</p>;
  }
  const max = Math.max(...rows.map((row) => row.count), 1);

  return (
    <ul className="category-breakdown" data-testid="category-breakdown">
      {rows.map((row) => (
        <li key={row.category} className="breakdown-row">
          <span className="breakdown-label">{row.category}</span>
          <span className="breakdown-track">
            <span
              className="breakdown-fill"
              style={{ width: `${(row.count / max) * 100}%` }}
              data-testid="breakdown-fill"
            />
          </span>
          <span className="breakdown-count">
            {row.count} · {formatMoney(row.average_price)}
          </span>
        </li>
      ))}
    </ul>
  );
}
