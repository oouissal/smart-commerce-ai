/**
 * Landing hero: animated gradient headline, staggered text reveal, floating
 * capability chips and a glowing accent line. Entrance animations are pure
 * CSS (mount-time keyframes) — no JS per frame.
 */

import { Link } from "react-router-dom";
import { GradientText } from "./GradientText";

export function Hero() {
  return (
    <header className="hero" data-testid="hero">
      <div className="hero-copy">
        <p className="hero-eyebrow">
          <span className="hero-eyebrow-dot" aria-hidden="true" />
          Image retrieval · research platform
        </p>
        <h1 className="hero-title">
          <GradientText>Visual intelligence</GradientText>
          <br />
          for commerce
        </h1>
        <p className="hero-sub">
          Pluggable CLIP and histogram encoders over FAISS and NumPy indexes, a content-addressed
          embedding cache, and an honest CIFAR-10 evaluation — measured end-to-end on CPU.
        </p>
        <div className="hero-actions">
          <Link to="/search/image" className="btn-primary">
            Try visual search
          </Link>
          <a href="#benchmark" className="btn-ghost">
            View benchmark
          </a>
        </div>
        <span className="hero-accent" aria-hidden="true" />
      </div>

      <div className="hero-visual" aria-hidden="true">
        <span className="hero-ring hero-ring-1" />
        <span className="hero-ring hero-ring-2" />
        <span className="float-chip chip-a">CLIP · 512-d</span>
        <span className="float-chip chip-b">FAISS IndexFlatIP</span>
        <span className="float-chip chip-c">NumPy exact</span>
        <span className="float-chip chip-d">cache · sha256</span>
        <span className="hero-glow" />
      </div>
    </header>
  );
}
