/**
 * Badge naming the backend that produced a ranking — the value comes from
 * the required `engine` field of SearchResponse (real backend data, never
 * guessed client-side).
 */

const ENGINE_META: Record<string, { label: string; tone: string; detail: string }> = {
  clip: {
    label: "CLIP ViT-B/32",
    tone: "engine-clip",
    detail: "512-d image embeddings · cosine similarity",
  },
  histogram: {
    label: "Histogram 64-d",
    tone: "engine-histogram",
    detail: "deterministic colour histogram fallback",
  },
  tfidf: {
    label: "TF-IDF",
    tone: "engine-tfidf",
    detail: "lexical term-frequency ranking",
  },
  "sentence-transformers": {
    label: "Sentence-Transformers",
    tone: "engine-semantic",
    detail: "384-d semantic embeddings",
  },
};

const UNKNOWN = { label: "unknown", tone: "engine-unknown", detail: "backend not disclosed" };

interface EngineBadgeProps {
  engine?: string;
}

export function EngineBadge({ engine }: EngineBadgeProps) {
  const meta = (engine && ENGINE_META[engine]) || UNKNOWN;
  return (
    <span
      className={`engine-badge ${meta.tone}`}
      data-testid="engine-badge"
      data-engine={engine ?? "unknown"}
      title={meta.detail}
    >
      <span className="engine-dot" aria-hidden="true" />
      {meta.label}
    </span>
  );
}
