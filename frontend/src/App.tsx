/** Application shell: ambient background, glass header, route table. */

import { NavLink, Route, Routes } from "react-router-dom";
import { AnimatedBackground } from "./components/AnimatedBackground";
import { Analytics } from "./pages/Analytics";
import { Dashboard } from "./pages/Dashboard";
import { ImageSearch } from "./pages/ImageSearch";
import { NotFound } from "./pages/NotFound";
import { Price } from "./pages/Price";
import { ProductDetail } from "./pages/ProductDetail";
import { Products } from "./pages/Products";
import { Search } from "./pages/Search";

const NAV_ITEMS = [
  { to: "/", label: "Dashboard", end: true },
  { to: "/products", label: "Products", end: false },
  // end: true keeps "Text search" from also highlighting on /search/image
  { to: "/search", label: "Text search", end: true },
  { to: "/search/image", label: "Visual search", end: false },
  { to: "/price", label: "Price estimate", end: false },
  { to: "/analytics", label: "Analytics", end: false },
];

export default function App() {
  return (
    <div className="app">
      <AnimatedBackground />
      <header className="app-header">
        <span className="brand">
          <span className="brand-mark" aria-hidden="true" />
          Smart Commerce AI
        </span>
        <nav aria-label="Main navigation">
          {NAV_ITEMS.map((item) => (
            <NavLink
              key={item.to}
              to={item.to}
              end={item.end}
              className={({ isActive }) => (isActive ? "active" : undefined)}
            >
              {item.label}
            </NavLink>
          ))}
        </nav>
      </header>

      <main className="app-main">
        <Routes>
          <Route path="/" element={<Dashboard />} />
          <Route path="/products" element={<Products />} />
          <Route path="/products/:productId" element={<ProductDetail />} />
          <Route path="/search" element={<Search />} />
          <Route path="/search/image" element={<ImageSearch />} />
          <Route path="/price" element={<Price />} />
          <Route path="/analytics" element={<Analytics />} />
          <Route path="*" element={<NotFound />} />
        </Routes>
      </main>

      <footer className="app-footer">
        <span>Smart Commerce AI — demo storefront backed by FastAPI + deterministic ML.</span>
        <span className="footer-accent" aria-hidden="true" />
      </footer>
    </div>
  );
}
