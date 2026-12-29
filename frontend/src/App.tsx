/** Application shell: navigation bar + route table. */

import { NavLink, Route, Routes } from "react-router-dom";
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
  { to: "/search", label: "Text search", end: false },
  { to: "/search/image", label: "Visual search", end: false },
  { to: "/price", label: "Price estimate", end: false },
  { to: "/analytics", label: "Analytics", end: false },
];

export default function App() {
  return (
    <div className="app">
      <header className="app-header">
        <span className="brand">Smart Commerce AI</span>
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
        Smart Commerce AI — demo storefront backed by FastAPI + deterministic ML.
      </footer>
    </div>
  );
}
