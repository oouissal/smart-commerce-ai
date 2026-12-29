/** Shared formatting helpers (single source of truth for display money). */

/**
 * Format a USD amount.
 *
 * @param value - amount to format
 * @param fractionDigits - decimals to show (2 → `$129.50`, 0 → `$451`)
 */
export function formatMoney(value: number, fractionDigits = 2): string {
  return new Intl.NumberFormat("en-US", {
    style: "currency",
    currency: "USD",
    minimumFractionDigits: fractionDigits,
    maximumFractionDigits: fractionDigits,
  }).format(value);
}
