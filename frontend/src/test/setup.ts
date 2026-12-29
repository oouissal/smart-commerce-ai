import "@testing-library/jest-dom/vitest";
import { vi } from "vitest";

// jsdom does not implement object URLs, and Vitest's built-in compat shim
// cannot read jsdom 31 Blob bytes ("Vitest cannot read the bytes of a jsdom
// Blob"). Override unconditionally so the image preview always receives a
// stable fake URL regardless of which global won the race.
Object.defineProperty(URL, "createObjectURL", {
  configurable: true,
  writable: true,
  value: vi.fn(() => "blob:mock-preview"),
});
Object.defineProperty(URL, "revokeObjectURL", {
  configurable: true,
  writable: true,
  value: vi.fn(),
});
