/** Price estimation page wrapping the PriceForm component. */

import { PriceForm } from "../components/PriceForm";

export function Price() {
  return (
    <section data-testid="price-page">
      <header className="page-header">
        <h1>Price estimate</h1>
      </header>
      <p className="hint">Get a predicted market price from the trained gradient-boosting model.</p>
      <PriceForm />
    </section>
  );
}
