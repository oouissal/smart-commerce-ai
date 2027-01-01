/**
 * Premium benchmark section for the CIFAR-10 visual-search evaluation.
 *
 * Anti-fabrication contract: every number rendered here comes verbatim from
 * GET /api/benchmark/visual-search, which serves the JSON report written by
 * scripts/benchmark_visual_search.py. Nothing is computed, estimated or
 * defaulted — when data is absent the section says so instead.
 *
 * Four states are distinguished: RUNNING (live marker), COMPLETED (report
 * on disk), FAILED (runner marker) and NOT YET AVAILABLE (no report).
 * While a run is in progress the status is re-polled every 10 seconds.
 */

import { useEffect, useRef, useState } from "react";
import { ApiError, api } from "../api/client";
import { Reveal } from "./Reveal";
import type {
  BenchmarkCombo,
  BenchmarkReport,
  BenchmarkRunStatus,
  VisualBenchmarkStatus,
} from "../types";

const POLL_INTERVAL_MS = 10_000;

const STATUS_LABEL: Record<BenchmarkRunStatus, string> = {
  running: "Running",
  completed: "Completed",
  failed: "Failed",
  unavailable: "Not yet available",
};

const CHECKING_LABEL = "Checking";

function fmtMetric(value: number | undefined): string {
  return value === undefined ? "—" : value.toFixed(4);
}

function fmtMs(value: number | undefined): string {
  return value === undefined ? "—" : `${value.toFixed(3)} ms`;
}

function fmtSeconds(value: number | undefined): string {
  return value === undefined ? "—" : `${value.toFixed(2)} s`;
}

function fmtMb(value: number | undefined): string {
  return value === undefined ? "—" : `${value.toFixed(1)} MB`;
}

function fmtDate(iso: string): string {
  const parsed = new Date(iso);
  return Number.isNaN(parsed.getTime()) ? iso : parsed.toLocaleString();
}

function comboTone(name: string): string {
  return name.startsWith("clip") ? "tone-clip" : "tone-hist";
}

/** Bar width for a 0–1 quality metric (presentation only, value unchanged). */
function pct(value: number): string {
  return `${Math.min(100, Math.max(0, value * 100)).toFixed(2)}%`;
}

function QualityBars({ combo, baseline }: { combo: BenchmarkCombo; baseline: number }) {
  const { quality } = combo;
  const rows: Array<{ label: string; value: number | undefined }> = [
    { label: "P@1", value: quality?.p_at_k?.["p@1"] },
    { label: "NDCG@10", value: quality?.ndcg_at_k?.["ndcg@10"] },
    { label: "mAP@10", value: quality?.map },
  ];
  return (
    <div className="quality-bars">
      {rows.map((row) => (
        <div key={row.label} className="quality-row">
          <span className="quality-label">{row.label}</span>
          <span className="quality-track">
            {row.value !== undefined && (
              <span className="quality-fill" style={{ width: pct(row.value) }} />
            )}
          </span>
          <span className="quality-value">{fmtMetric(row.value)}</span>
        </div>
      ))}
      <span className="quality-baseline" title={`Random baseline P@1 = ${baseline}`}>
        random baseline P@1 {baseline.toFixed(3)}
      </span>
    </div>
  );
}

function ComboCard({
  name,
  combo,
  baseline,
}: {
  name: string;
  combo: BenchmarkCombo;
  baseline: number;
}) {
  const quality = combo.quality;
  return (
    <article className={`combo-card ${comboTone(name)}`}>
      <header className="combo-head">
        <h4>{name}</h4>
        <span className="combo-latency" title="Mean search latency over all queries">
          {fmtMs(quality?.mean_latency_ms)} / query
        </span>
      </header>
      <QualityBars combo={combo} baseline={baseline} />
      <dl className="combo-meta">
        <div>
          <dt>Index build</dt>
          <dd>{fmtSeconds(combo.index_build_seconds)}</dd>
        </div>
        <div>
          <dt>Index memory</dt>
          <dd>{fmtMb(combo.structural_index_mb)}</dd>
        </div>
        <div>
          <dt>Queries</dt>
          <dd>{quality?.queries ?? "—"}</dd>
        </div>
      </dl>
    </article>
  );
}

function CompletedReport({
  report,
  reportFile,
}: {
  report: BenchmarkReport;
  reportFile: string | null;
}) {
  const { dataset, combos, encoders, scale_benchmark: scale, environment, memory } = report;
  const comboEntries = Object.entries(combos ?? {});
  const encoderEntries = Object.entries(encoders ?? {});
  const baseline = dataset?.random_baseline_p_at_1 ?? 0;

  return (
    <div className="bench-body" data-testid="benchmark-metrics">
      {/* -- dataset + run facts ------------------------------------------ */}
      <div className="bench-kpis">
        <div className="bench-kpi">
          <span className="bench-kpi-label">Dataset</span>
          <span className="bench-kpi-value">{dataset?.name ?? "—"}</span>
        </div>
        <div className="bench-kpi">
          <span className="bench-kpi-label">Gallery</span>
          <span className="bench-kpi-value">{dataset?.gallery_size ?? "—"}</span>
        </div>
        <div className="bench-kpi">
          <span className="bench-kpi-label">Queries</span>
          <span className="bench-kpi-value">{dataset?.query_size ?? "—"}</span>
        </div>
        <div className="bench-kpi">
          <span className="bench-kpi-label">Classes</span>
          <span className="bench-kpi-value">{dataset?.classes ?? "—"}</span>
        </div>
        <div className="bench-kpi">
          <span className="bench-kpi-label">Duration</span>
          <span className="bench-kpi-value">
            {report.wall_clock_seconds !== undefined
              ? `${(report.wall_clock_seconds / 60).toFixed(1)} min`
              : "—"}
          </span>
        </div>
        <div className="bench-kpi">
          <span className="bench-kpi-label">Peak RSS</span>
          <span className="bench-kpi-value">
            {memory?.final_peak_rss_mb !== undefined
              ? `${memory.final_peak_rss_mb.toFixed(0)} MiB`
              : "—"}
          </span>
        </div>
      </div>

      <p className="bench-protocol" title={dataset?.relevance}>
        Protocol: {dataset?.gallery_source} gallery vs {dataset?.query_source} —{" "}
        {dataset?.relevance}
      </p>

      {/* -- retrieval quality -------------------------------------------- */}
      <h3>Retrieval quality</h3>
      <div className="combo-grid">
        {comboEntries.map(([name, combo]) => (
          <ComboCard key={name} name={name} combo={combo} baseline={baseline} />
        ))}
      </div>

      {/* -- encoder cost --------------------------------------------------- */}
      <h3>Encoding cost</h3>
      <div className="bench-table-wrap">
        <table className="bench-table">
          <thead>
            <tr>
              <th scope="col">Encoder</th>
              <th scope="col">Dim</th>
              <th scope="col">Gallery</th>
              <th scope="col">Gallery / image</th>
              <th scope="col">Queries</th>
              <th scope="col">Query / image</th>
            </tr>
          </thead>
          <tbody>
            {encoderEntries.map(([name, timing]) => (
              <tr key={name}>
                <td>
                  <span className={`combo-tag ${comboTone(name)}`}>{name}</span>
                </td>
                <td>{timing.dim}</td>
                <td>{fmtSeconds(timing.gallery_seconds)}</td>
                <td>{fmtMs(timing.gallery_ms_per_image)}</td>
                <td>{fmtSeconds(timing.query_seconds)}</td>
                <td>{fmtMs(timing.query_ms_per_image)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {/* -- index scale ---------------------------------------------------- */}
      {scale && Object.keys(scale).length > 0 && (
        <>
          <h3>Index scale check — 50k random unit vectors</h3>
          <div className="scale-grid">
            {Object.entries(scale).map(([dimName, entry]) => (
              <div key={dimName} className="scale-card">
                <h4>
                  {dimName} · n={entry.n}
                </h4>
                {Object.entries(entry.backends).map(([backend, stats]) =>
                  "skipped" in stats ? (
                    <p key={backend} className="scale-skipped">
                      {backend}: skipped ({stats.skipped})
                    </p>
                  ) : (
                    <div key={backend} className="scale-row">
                      <span
                        className={`combo-tag ${backend === "faiss" ? "tone-clip" : "tone-hist"}`}
                      >
                        {backend}
                      </span>
                      <span>search {fmtMs(stats.mean_search_ms)}</span>
                      <span>build {fmtSeconds(stats.build_seconds)}</span>
                      <span>{fmtMb(stats.structural_index_mb)}</span>
                    </div>
                  ),
                )}
              </div>
            ))}
          </div>
        </>
      )}

      {/* -- environment ---------------------------------------------------- */}
      <div className="env-chips" aria-label="Execution environment">
        <span className="chip">Python {environment?.python ?? "—"}</span>
        <span className="chip">NumPy {environment?.numpy ?? "—"}</span>
        {environment?.torch && <span className="chip">torch {environment.torch}</span>}
        {environment?.transformers && (
          <span className="chip">transformers {environment.transformers}</span>
        )}
        <span className="chip">FAISS {environment?.faiss_installed ? "installed" : "absent"}</span>
        <span className="chip chip-cpu">
          CPU only · CUDA {environment?.cuda_available ? "yes" : "no"}
        </span>
        <span className="chip">{environment?.cpu_count ?? "—"} threads</span>
      </div>

      <p className="bench-note">
        Source: <code>{reportFile ?? report.report}</code> · generated{" "}
        {report.generated_at ? fmtDate(report.generated_at) : "—"} · measured by
        scripts/benchmark_visual_search.py — values shown verbatim, never estimated.
        {report.clip_skip_reason && ` (CLIP skipped: ${report.clip_skip_reason})`}
      </p>
    </div>
  );
}

export function BenchmarkSection() {
  const [status, setStatus] = useState<VisualBenchmarkStatus | null>(null);
  const timerRef = useRef<number | null>(null);
  // Latest status for the polling interval without re-creating the effect.
  const statusRef = useRef<BenchmarkRunStatus | null>(null);
  statusRef.current = status?.status ?? null;

  useEffect(() => {
    let cancelled = false;

    async function load() {
      try {
        const data = await api.benchmarkStatus();
        if (!cancelled) setStatus(data);
      } catch (caught) {
        if (cancelled) return;
        const message = caught instanceof ApiError ? caught.message : "Unknown error";
        setStatus({
          status: "unavailable",
          report: null,
          detail: `Benchmark status unavailable: ${message}`,
          report_file: null,
          checked_at: "",
        });
      }
    }

    void load();
    timerRef.current = window.setInterval(() => {
      if (statusRef.current === "running") void load();
    }, POLL_INTERVAL_MS);

    return () => {
      cancelled = true;
      if (timerRef.current !== null) window.clearInterval(timerRef.current);
    };
  }, []);

  const runState: BenchmarkRunStatus | "checking" =
    status === null ? "checking" : (status.status ?? "unavailable");

  return (
    <section className="panel benchmark-panel" data-testid="benchmark-section" id="benchmark">
      <header className="panel-header">
        <div>
          <p className="panel-eyebrow">Evaluation</p>
          <h2>Visual search benchmark</h2>
        </div>
        <span
          className={`status-pill status-${runState}`}
          data-testid="benchmark-status"
          data-state={runState}
        >
          {runState === "checking" ? CHECKING_LABEL : STATUS_LABEL[runState]}
        </span>
      </header>

      {runState === "checking" && (
        <div className="bench-skeleton" aria-hidden="true">
          <span className="skeleton skeleton-lg" />
          <span className="skeleton" />
          <span className="skeleton skeleton-sm" />
        </div>
      )}

      {runState === "running" && (
        <div className="bench-message bench-running" data-testid="benchmark-running">
          <span className="running-pulse" aria-hidden="true" />
          <div>
            <strong>Benchmark execution in progress</strong>
            <p>{status?.detail ?? "A run has started; results appear when it completes."}</p>
            <p className="bench-hint">This section refreshes automatically while running.</p>
          </div>
        </div>
      )}

      {runState === "failed" && (
        <div className="bench-message bench-failed" data-testid="benchmark-failed">
          <div>
            <strong>Benchmark run failed</strong>
            <p>{status?.detail ?? "The runner exited with an error."}</p>
            <p className="bench-hint">Re-run scripts/run_visual_benchmark.ps1 to try again.</p>
          </div>
        </div>
      )}

      {runState === "unavailable" && (
        <div className="bench-message bench-unavailable" data-testid="benchmark-unavailable">
          <div>
            <strong>No benchmark report yet</strong>
            <p>{status?.detail ?? "No report file has been generated."}</p>
            <p className="bench-hint">
              Run scripts/run_visual_benchmark.ps1 (or scripts/benchmark_visual_search.py) to
              produce the first report.
            </p>
          </div>
        </div>
      )}

      {runState === "completed" && status?.report && (
        <Reveal>
          <CompletedReport report={status.report} reportFile={status.report_file} />
        </Reveal>
      )}
    </section>
  );
}
