/** Renders a backend error envelope as a dismissible banner. */

import type { ApiError } from "../api/client";

interface ErrorBannerProps {
  error: ApiError | Error | null;
  onDismiss?: () => void;
}

export function ErrorBanner({ error, onDismiss }: ErrorBannerProps) {
  if (!error) return null;
  const code = "code" in error ? (error as ApiError).code : "error";
  const status = "status" in error ? (error as ApiError).status : undefined;

  return (
    <div role="alert" className="error-banner" data-testid="error-banner">
      <div>
        <strong>Something went wrong</strong>
        <span className="error-code" data-testid="error-code">
          {code}
          {status ? ` (${status})` : ""}
        </span>
        <p data-testid="error-message">{error.message}</p>
      </div>
      {onDismiss && (
        <button type="button" className="dismiss" onClick={onDismiss} aria-label="Dismiss error">
          ×
        </button>
      )}
    </div>
  );
}
