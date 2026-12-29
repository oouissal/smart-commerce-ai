/** Fallback route for unknown URLs. */

import { Link } from "react-router-dom";

export function NotFound() {
  return (
    <section data-testid="not-found">
      <h1>Page not found</h1>
      <p>The page you requested does not exist.</p>
      <Link to="/" className="secondary-link">
        ← Back to dashboard
      </Link>
    </section>
  );
}
