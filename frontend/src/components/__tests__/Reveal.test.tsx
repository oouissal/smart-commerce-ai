/**
 * Reveal branch coverage: reduced motion, a missing IntersectionObserver
 * (the jsdom default), the live observer path, unmount cleanup and the
 * delay / className props.
 *
 * jsdom ships neither matchMedia evaluation nor IntersectionObserver, so both
 * are stubbed explicitly — the assertions never depend on the environment's
 * defaults.
 */

import { act, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { Reveal } from "../Reveal";

/** Controllable IntersectionObserver stand-in — jsdom ships none. */
class ControlledObserver {
  static latest: ControlledObserver | null = null;

  private readonly callback: IntersectionObserverCallback;
  readonly observed: Element[] = [];
  disconnected = false;

  constructor(callback: IntersectionObserverCallback) {
    this.callback = callback;
    ControlledObserver.latest = this;
  }

  observe(element: Element): void {
    this.observed.push(element);
  }

  unobserve(): void {
    /* Reveal never calls this; present for interface completeness. */
  }

  disconnect(): void {
    this.disconnected = true;
  }

  fire(isIntersecting: boolean): void {
    this.callback(
      [{ isIntersecting } as unknown as IntersectionObserverEntry],
      this as unknown as IntersectionObserver,
    );
  }
}

/** The single `.reveal` wrapper currently in the document. */
function wrapper(): HTMLElement {
  const el = document.querySelector(".reveal");
  if (!el) throw new Error("reveal wrapper missing from the document");
  return el as HTMLElement;
}

beforeEach(() => {
  ControlledObserver.latest = null;
  vi.stubGlobal("matchMedia", vi.fn().mockReturnValue({ matches: false }));
});

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("Reveal", () => {
  it("reveals immediately when reduced motion is preferred", () => {
    vi.stubGlobal("matchMedia", vi.fn().mockReturnValue({ matches: true }));
    vi.stubGlobal("IntersectionObserver", ControlledObserver);

    render(
      <Reveal>
        <p>reduced</p>
      </Reveal>,
    );

    expect(wrapper()).toHaveClass("revealed");
    // The observer is never constructed, so nothing can animate.
    expect(ControlledObserver.latest).toBeNull();
  });

  it("reveals immediately when IntersectionObserver is unavailable", () => {
    vi.stubGlobal("IntersectionObserver", undefined);

    render(
      <Reveal>
        <p>no observer</p>
      </Reveal>,
    );

    expect(wrapper()).toHaveClass("revealed");
  });

  it("stays hidden until the element enters the viewport", () => {
    vi.stubGlobal("IntersectionObserver", ControlledObserver);

    render(
      <Reveal>
        <p>awaiting entry</p>
      </Reveal>,
    );

    expect(wrapper()).not.toHaveClass("revealed");
    expect(ControlledObserver.latest?.observed).toHaveLength(1);
  });

  it("ignores entries that are still out of view", () => {
    vi.stubGlobal("IntersectionObserver", ControlledObserver);

    render(
      <Reveal>
        <p>out of view</p>
      </Reveal>,
    );

    act(() => {
      ControlledObserver.latest?.fire(false);
    });

    expect(wrapper()).not.toHaveClass("revealed");
  });

  it("reveals once on intersection and disconnects the observer", () => {
    vi.stubGlobal("IntersectionObserver", ControlledObserver);

    render(
      <Reveal>
        <p>intersecting</p>
      </Reveal>,
    );

    const observer = ControlledObserver.latest;
    expect(observer).not.toBeNull();

    act(() => {
      observer?.fire(true);
    });

    expect(wrapper()).toHaveClass("revealed");
    expect(observer?.disconnected).toBe(true);

    // A late entry must not undo or repeat the reveal.
    act(() => {
      observer?.fire(false);
    });
    expect(wrapper()).toHaveClass("revealed");
  });

  it("disconnects the observer when unmounted", () => {
    vi.stubGlobal("IntersectionObserver", ControlledObserver);

    const { unmount } = render(
      <Reveal>
        <p>unmount me</p>
      </Reveal>,
    );

    const observer = ControlledObserver.latest;
    unmount();

    expect(observer?.disconnected).toBe(true);
  });

  it("applies a stagger delay only when one is given", () => {
    vi.stubGlobal("IntersectionObserver", ControlledObserver);

    const { unmount } = render(
      <Reveal delay={240}>
        <p>delayed</p>
      </Reveal>,
    );
    expect(wrapper().style.transitionDelay).toBe("240ms");
    unmount();

    render(
      <Reveal>
        <p>immediate</p>
      </Reveal>,
    );
    expect(wrapper().style.transitionDelay).toBe("");
  });

  it("appends an extra class only when one is passed", () => {
    vi.stubGlobal("IntersectionObserver", undefined);

    const { unmount } = render(
      <Reveal className="panel">
        <p>classed</p>
      </Reveal>,
    );
    expect(wrapper().className).toBe("reveal revealed panel");
    unmount();

    render(
      <Reveal>
        <p>plain</p>
      </Reveal>,
    );
    expect(wrapper().className).toBe("reveal revealed");
  });

  it("renders its children inside the wrapper", () => {
    vi.stubGlobal("IntersectionObserver", undefined);

    render(
      <Reveal>
        <p>child content</p>
      </Reveal>,
    );

    expect(screen.getByText("child content").parentElement).toBe(wrapper());
  });
});
