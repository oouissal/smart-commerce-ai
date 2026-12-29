#!/usr/bin/env node
/**
 * Cross-platform backend launcher for Playwright's webServer.
 *
 * Picks the backend virtualenv's Python (Scripts/python.exe on Windows,
 * bin/python elsewhere) and starts uvicorn on 127.0.0.1:8000 with the
 * development database.
 */
import { spawn } from "node:child_process";
import { existsSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const scriptsDir = path.dirname(fileURLToPath(import.meta.url));
// scriptsDir = <repo>/frontend/scripts → repo root is two levels up.
const backendDir = path.join(scriptsDir, "..", "..", "backend");

const venvCandidates = [
  path.join(backendDir, ".venv", "Scripts", "python.exe"),
  path.join(backendDir, ".venv", "bin", "python"),
];

// CI installs dependencies into the system interpreter (no .venv), so fall
// back to whatever `python` resolves to on PATH.
const python = venvCandidates.find((candidate) => existsSync(candidate)) ?? null;
const interpreter = python ?? (process.platform === "win32" ? "python" : "python3");

const child = spawn(
  interpreter,
  [
    "-m",
    "uvicorn",
    "app.main:app",
    "--host",
    "127.0.0.1",
    "--port",
    "8000",
    "--log-level",
    "warning",
  ],
  { cwd: backendDir, stdio: "inherit" },
);

const stop = () => {
  child.kill();
  process.exit(0);
};
process.on("SIGINT", stop);
process.on("SIGTERM", stop);
child.on("exit", (code) => process.exit(code ?? 0));
