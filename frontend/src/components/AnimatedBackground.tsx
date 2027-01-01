/**
 * Ambient background layer: slow gradient wash + three floating light orbs.
 *
 * Pure CSS animation (transform only, no blur filters, no JS): the orbs are
 * fixed-position radial gradients moved by compositor-friendly keyframes.
 * Rendered once at the app root so React never re-renders it.
 */

export function AnimatedBackground() {
  return (
    <div className="ambient" aria-hidden="true">
      <span className="orb orb-pink" />
      <span className="orb orb-purple" />
      <span className="orb orb-blue" />
      <span className="ambient-grid" />
    </div>
  );
}
