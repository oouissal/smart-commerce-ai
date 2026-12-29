"""Transparent, rule-based dynamic pricing simulator.

The platform has no demand, conversion or transaction data, so this module
never claims revenue optimisation. It applies explicit business rules in a
fixed, documented order and reports every constraint that altered the
proposal, so the API response is fully auditable:

1. ``target``      — scenario multiplier applied to the current price;
2. ``guardrail``   — maximum price change per simulation (volatility cap);
3. ``margin``      — floor derived from cost + required margin (only when a
                     cost price is supplied; never inferred);
4. ``bounds``      — hard minimum/maximum price (always win);
5. ``normalize``   — money is rounded to 2 decimals, then re-clamped so the
                     bounds stay authoritative even for sub-cent inputs.

Rule 3 can override rule 2 (a floor protects the margin), and rule 4 can
override rule 3 (a hard business bound wins). Contradictory inputs — e.g. a
margin floor above the maximum price — are rejected as a validation error
instead of being silently reconciled.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from app.errors import ValidationError

#: Named scenarios and their default target change (percent of current price).
SCENARIOS: dict[str, float | None] = {
    "hold": 0.0,
    "discount": -10.0,
    "markup": 10.0,
    "custom": None,  # requires an explicit target_change_pct
}


@dataclass(frozen=True)
class PricingConstraints:
    """Configurable pricing constraints (from settings or request overrides)."""

    min_price: float
    max_price: float
    max_change_pct: float
    min_margin_pct: float

    def __post_init__(self) -> None:
        if self.min_price <= 0:
            raise ValidationError("min_price must be > 0")
        if self.max_price <= self.min_price:
            raise ValidationError("max_price must be greater than min_price")
        if not 0 < self.max_change_pct <= 100:
            raise ValidationError("max_change_pct must be in (0, 100]")
        if self.min_margin_pct < 0:
            raise ValidationError("min_margin_pct must be >= 0")


@dataclass
class SimulationResult:
    """Outcome of one simulation, including the full audit trail."""

    current_price: float
    proposed_price: float
    scenario: str
    target_change_pct: float
    applied_rules: list[dict[str, Any]] = field(default_factory=list)
    margin_pct: float | None = None

    @property
    def change_abs(self) -> float:
        return self.proposed_price - self.current_price

    @property
    def change_pct(self) -> float:
        if self.current_price == 0:
            return 0.0
        return (self.change_abs / self.current_price) * 100.0


def simulate_price(
    current_price: float,
    scenario: str,
    *,
    target_change_pct: float | None = None,
    cost_price: float | None = None,
    constraints: PricingConstraints,
) -> SimulationResult:
    """Apply the rule chain to ``current_price`` and return the proposal.

    Raises :class:`ValidationError` for unknown scenarios, missing custom
    targets, negative costs or unsatisfiable constraints.
    """
    if current_price <= 0:
        raise ValidationError("current_price must be > 0")
    if scenario not in SCENARIOS:
        raise ValidationError(
            f"Unknown scenario '{scenario}'",
            details={"allowed": sorted(SCENARIOS)},
        )
    if cost_price is not None and cost_price <= 0:
        raise ValidationError("cost_price must be > 0 when provided")

    preset = SCENARIOS[scenario]
    if preset is None:  # custom scenario
        if target_change_pct is None:
            raise ValidationError("target_change_pct is required for the 'custom' scenario")
        pct = float(target_change_pct)
        if not -100 < pct <= 100:
            raise ValidationError("target_change_pct must be in (-100, 100]")
    else:
        if target_change_pct is not None:
            raise ValidationError(
                f"target_change_pct must not be set for the '{scenario}' scenario"
            )
        pct = preset

    applied: list[dict[str, Any]] = []

    def _clamp(rule: str, value: float, low: float, high: float, **extra: Any) -> float:
        clamped = min(max(value, low), high)
        if clamped != value:
            applied.append(
                {"rule": rule, "before": round(value, 4), "after": round(clamped, 4), **extra}
            )
        return clamped

    # 1. scenario target ---------------------------------------------------
    proposed = current_price * (1.0 + pct / 100.0)

    # 2. volatility guardrail ----------------------------------------------
    delta = constraints.max_change_pct / 100.0
    proposed = _clamp(
        "max_change_guardrail",
        proposed,
        current_price * (1.0 - delta),
        current_price * (1.0 + delta),
        limit_pct=constraints.max_change_pct,
    )

    # 3. margin floor (only with real cost data) ---------------------------
    if cost_price is not None:
        margin_floor = cost_price * (1.0 + constraints.min_margin_pct / 100.0)
        if margin_floor > constraints.max_price:
            raise ValidationError(
                "Unsatisfiable constraints: margin floor exceeds max_price",
                details={
                    "margin_floor": round(margin_floor, 2),
                    "max_price": constraints.max_price,
                },
            )
        proposed = _clamp(
            "margin_floor",
            proposed,
            margin_floor,
            constraints.max_price,
            floor=round(margin_floor, 2),
            min_margin_pct=constraints.min_margin_pct,
        )

    # 4. hard bounds (always win) ------------------------------------------
    proposed = _clamp(
        "price_bounds",
        proposed,
        constraints.min_price,
        constraints.max_price,
        min_price=constraints.min_price,
        max_price=constraints.max_price,
    )

    # 5. money normalisation, bounds stay authoritative ----------------------
    proposed = round(proposed, 2)
    proposed = min(max(proposed, constraints.min_price), constraints.max_price)

    margin_pct = round(((proposed - cost_price) / cost_price) * 100.0, 2) if cost_price else None
    return SimulationResult(
        current_price=current_price,
        proposed_price=proposed,
        scenario=scenario,
        target_change_pct=pct,
        applied_rules=applied,
        margin_pct=margin_pct,
    )
