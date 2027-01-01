/**
 * System-architecture panel driven by GET /api/monitoring/summary.
 *
 * The diagram explains how a query actually flows through the deployed
 * system; every chip that names a backend or count is a real value from the
 * `models` dict of the monitoring response (visual_encoder,
 * vector_index_backend, index sizes, price_model availability). Static
 * labels describe structure, never metrics.
 *
 * Rendering failures never surface as the shared ErrorBanner (tests and
 * other pages rely on its uniqueness) — this panel degrades to a muted note.
 */

import { useEffect, useState } from "react";
import { ApiError, api } from "../api/client";
import { Reveal } from "./Reveal";
import type { MonitoringSummary } from "../types";

function backendTone(value: string | undefined): string {
  if (!value) return "";
  if (value === "clip") return "tone-clip";
  if (value === "histogram") return "tone-hist";
  if (value === "faiss") return "tone-clip";
  if (value === "numpy") return "tone-hist";
  return "";
}

interface FlowNodeProps {
  step: string;
  title: string;
  value?: string | undefined;
  tone?: string | undefined;
  hint?: string | undefined;
}

function FlowNode({ step, title, value, tone = "", hint }: FlowNodeProps) {
  return (
    <div className={`arch-node ${tone}`}>
      <span className="arch-step">{step}</span>
      <strong>{title}</strong>
      {value && (
        <span className="arch-value" title={hint}>
          {value}
        </span>
      )}
      {hint && !value && <span className="arch-hint">{hint}</span>}
    </div>
  );
}

function Arrow() {
  return <span className="arch-arrow" aria-hidden="true" />;
}

export function ArchitecturePanel() {
  const [summary, setSummary] = useState<MonitoringSummary | null>(null);
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    let cancelled = false;
    api
      .monitoring()
      .then((data) => {
        if (!cancelled) setSummary(data);
      })
      .catch((caught: unknown) => {
        if (!cancelled && caught instanceof ApiError) setFailed(true);
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const models = summary?.models;

  return (
    <section className="panel arch-panel" data-testid="architecture-panel">
      <header className="panel-header">
        <div>
          <p className="panel-eyebrow">System</p>
          <h2>Retrieval architecture</h2>
        </div>
        {models && (
          <span className="chip" data-testid="arch-live-chip">
            live from /monitoring/summary
          </span>
        )}
      </header>

      <Reveal>
        <div className="arch-flow" data-testid="arch-flow">
          <FlowNode step="01" title="Image" hint="or text query" />
          <Arrow />
          <FlowNode
            step="02"
            title="Encoder"
            value={models?.visual_encoder}
            tone={backendTone(models?.visual_encoder)}
            hint="encoder not disclosed yet"
          />
          <Arrow />
          <FlowNode step="03" title="Embeddings" hint="content-addressed cache" />
          <Arrow />
          <FlowNode
            step="04"
            title="FAISS / NumPy"
            value={models?.vector_index_backend}
            tone={backendTone(models?.vector_index_backend)}
            hint="index backend not disclosed yet"
          />
          <Arrow />
          <FlowNode step="05" title="Retrieval results" hint="cosine similarity ordering" />
        </div>

        <div className="arch-side">
          <div className="arch-card">
            <h3>Embedding cache</h3>
            <p>
              Content-addressed store keyed by SHA-256 of the image bytes — a rebuilt index
              re-encodes only images that actually changed.
            </p>
            <span className="chip">artifacts/image_embeddings</span>
          </div>

          <div className="arch-card">
            <h3>Semantic lane</h3>
            <p>
              Text queries rank the catalogue through the lexical/semantic index rebuilt from
              product descriptions.
            </p>
            <span className="chip" data-testid="arch-semantic-products">
              {models?.semantic_index_products !== undefined
                ? `${models.semantic_index_products} products indexed`
                : "index size unavailable"}
            </span>
          </div>

          <div className="arch-card">
            <h3>Live state</h3>
            <ul className="arch-facts" data-testid="arch-facts">
              <li>
                Visual vectors: <strong>{models?.visual_index_vectors ?? "—"}</strong>
              </li>
              <li>
                Semantic products: <strong>{models?.semantic_index_products ?? "—"}</strong>
              </li>
              <li>
                Price model: <strong>{models?.price_model ?? "—"}</strong>
              </li>
              <li>
                Pipeline runs: <strong>{summary?.pipeline?.total_runs ?? "—"}</strong>
              </li>
            </ul>
          </div>
        </div>

        {failed && !summary && (
          <p className="arch-fallback" data-testid="arch-fallback">
            Live system state unavailable — the backend monitoring endpoint could not be reached.
            The diagram above still reflects the deployed architecture.
          </p>
        )}
      </Reveal>
    </section>
  );
}
