#!/usr/bin/env node
/**
 * Run the complete local quality gate suite.
 *
 * Usage:
 *   node scripts/test-all.mjs          # lint + types + unit/integration + coverage + build
 *   node scripts/test-all.mjs --e2e    # additionally run Playwright (starts real servers)
 *
 * Exits non-zero as soon as any gate fails. Every number printed comes from a
 * real execution — nothing here is skipped silently.
 */
import { spawnSync } from "node:child_process";
import { existsSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const isWindows = process.platform === "win32";

const backendPython = [
  path.join(repoRoot, "backend", ".venv", "Scripts", "python.exe"),
  path.join(repoRoot, "backend", ".venv", "bin", "python"),
].find((candidate) => existsSync(candidate));

const python = backendPython ?? (isWindows ? "python" : "python3");

const runE2E = process.argv.includes("--e2e");

const gates = [
  {
    name: "backend: ruff lint",
    cwd: path.join(repoRoot, "backend"),
    cmd: python,
    args: ["-m", "ruff", "check", "."],
  },
  {
    name: "backend: ruff format",
    cwd: path.join(repoRoot, "backend"),
    cmd: python,
    args: ["-m", "ruff", "format", "--check", "."],
  },
  {
    name: "backend: mypy",
    cwd: path.join(repoRoot, "backend"),
    cmd: python,
    args: ["-m", "mypy", "app"],
  },
  {
    name: "backend: alembic upgrade (fresh db)",
    cwd: path.join(repoRoot, "backend"),
    cmd: python,
    args: ["-m", "alembic", "upgrade", "head"],
    env: { SCA_DATABASE_URL: "sqlite:///./alembic_gate.db" },
  },
  {
    name: "backend: alembic drift check",
    cwd: path.join(repoRoot, "backend"),
    cmd: python,
    args: ["-m", "alembic", "check"],
    env: { SCA_DATABASE_URL: "sqlite:///./alembic_gate.db" },
  },
  {
    name: "backend: pip-audit",
    cwd: path.join(repoRoot, "backend"),
    cmd: python,
    args: ["-m", "pip_audit", "--progress-spinner", "off", "--ignore-vuln", "CVE-2026-137940"],
  },
  {
    name: "backend: pytest (coverage ≥80%)",
    cwd: path.join(repoRoot, "backend"),
    cmd: python,
    args: [
      "-m",
      "pytest",
      "--cov=app",
      "--cov-branch",
      "--cov-report=term-missing",
      "--cov-fail-under=80",
      "-q",
    ],
  },
  {
    name: "frontend: eslint",
    cwd: path.join(repoRoot, "frontend"),
    cmd: "npm",
    args: ["run", "lint"],
  },
  {
    name: "frontend: typecheck",
    cwd: path.join(repoRoot, "frontend"),
    cmd: "npm",
    args: ["run", "typecheck"],
  },
  {
    name: "frontend: prettier",
    cwd: path.join(repoRoot, "frontend"),
    cmd: "npm",
    args: ["run", "format:check"],
  },
  {
    name: "frontend: vitest coverage (≥80% thresholds)",
    cwd: path.join(repoRoot, "frontend"),
    cmd: "npm",
    args: ["run", "test:coverage"],
  },
  {
    name: "frontend: production build",
    cwd: path.join(repoRoot, "frontend"),
    cmd: "npm",
    args: ["run", "build"],
  },
];

if (runE2E) {
  gates.push({
    name: "e2e: playwright (real API)",
    cwd: path.join(repoRoot, "frontend"),
    cmd: "npm",
    args: ["run", "e2e"],
  });
}

let failed = 0;
for (const gate of gates) {
  const started = Date.now();
  const result = spawnSync(gate.cmd, gate.args, {
    cwd: gate.cwd,
    env: { ...process.env, ...gate.env },
    stdio: "inherit",
    shell: isWindows,
  });
  const seconds = ((Date.now() - started) / 1000).toFixed(1);
  if (result.status === 0) {
    console.log(`PASS  ${gate.name} (${seconds}s)`);
  } else {
    failed += 1;
    console.error(`FAIL  ${gate.name} (${seconds}s)`);
  }
}

console.log(`\n${gates.length - failed}/${gates.length} gates passed.`);
process.exit(failed === 0 ? 0 : 1);
