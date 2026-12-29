"""Unit tests for the rule-based pricing simulator (app/pricing_simulator.py)."""

from __future__ import annotations

import pytest

from app.errors import ValidationError
from app.pricing_simulator import SCENARIOS, PricingConstraints, simulate_price

BASE = PricingConstraints(
    min_price=1.0,
    max_price=1_000.0,
    max_change_pct=50.0,
    min_margin_pct=10.0,
)


# -- scenarios -------------------------------------------------------------
def test_hold_scenario_keeps_price() -> None:
    result = simulate_price(100.0, "hold", constraints=BASE)
    assert result.proposed_price == 100.0
    assert result.change_pct == 0.0
    assert result.applied_rules == []


def test_discount_scenario_applies_ten_percent() -> None:
    result = simulate_price(200.0, "discount", constraints=BASE)
    assert result.proposed_price == 180.0
    assert result.target_change_pct == -10.0
    assert result.change_abs == pytest.approx(-20.0)


def test_markup_scenario_applies_ten_percent() -> None:
    result = simulate_price(200.0, "markup", constraints=BASE)
    assert result.proposed_price == 220.0
    assert result.target_change_pct == 10.0


def test_custom_scenario_uses_explicit_target() -> None:
    result = simulate_price(100.0, "custom", target_change_pct=-25.0, constraints=BASE)
    assert result.proposed_price == 75.0
    assert result.target_change_pct == -25.0


def test_custom_scenario_requires_target() -> None:
    with pytest.raises(ValidationError, match="target_change_pct is required"):
        simulate_price(100.0, "custom", constraints=BASE)


def test_preset_scenario_rejects_explicit_target() -> None:
    with pytest.raises(ValidationError, match="must not be set"):
        simulate_price(100.0, "discount", target_change_pct=-5.0, constraints=BASE)


def test_unknown_scenario_lists_allowed_values() -> None:
    with pytest.raises(ValidationError) as excinfo:
        simulate_price(100.0, "flash-sale", constraints=BASE)
    assert excinfo.value.details["allowed"] == sorted(SCENARIOS)


@pytest.mark.parametrize("pct", [-100.0, 150.0])
def test_custom_target_out_of_range(pct: float) -> None:
    with pytest.raises(ValidationError, match="target_change_pct"):
        simulate_price(100.0, "custom", target_change_pct=pct, constraints=BASE)


# -- guardrail -------------------------------------------------------------
def test_guardrail_clamps_excessive_custom_change() -> None:
    result = simulate_price(100.0, "custom", target_change_pct=90.0, constraints=BASE)
    assert result.proposed_price == 150.0  # capped at +50%
    rules = [entry["rule"] for entry in result.applied_rules]
    assert "max_change_guardrail" in rules


def test_guardrail_clamps_excessive_cut() -> None:
    result = simulate_price(100.0, "custom", target_change_pct=-90.0, constraints=BASE)
    assert result.proposed_price == 50.0  # floored at -50%


# -- margin rule -----------------------------------------------------------
def test_margin_floor_overrides_guardrail() -> None:
    """A margin floor is a safety net: it may exceed the volatility cap."""
    constraints = PricingConstraints(
        min_price=1.0, max_price=1_000.0, max_change_pct=50.0, min_margin_pct=10.0
    )
    # cost 200 with 10% margin -> floor 220, well above current 100 +50% cap.
    result = simulate_price(
        100.0, "custom", target_change_pct=40.0, cost_price=200.0, constraints=constraints
    )
    assert result.proposed_price == 220.0
    rules = [entry["rule"] for entry in result.applied_rules]
    assert "margin_floor" in rules
    assert result.margin_pct == pytest.approx(10.0)


def test_margin_pct_reported_without_rules_when_above_floor() -> None:
    result = simulate_price(100.0, "hold", cost_price=50.0, constraints=BASE)
    assert result.margin_pct == pytest.approx(100.0)
    assert result.applied_rules == []


def test_negative_cost_rejected() -> None:
    with pytest.raises(ValidationError, match="cost_price"):
        simulate_price(100.0, "hold", cost_price=-5.0, constraints=BASE)


def test_unsatisfiable_margin_vs_max_price_rejected() -> None:
    constraints = PricingConstraints(
        min_price=1.0, max_price=100.0, max_change_pct=50.0, min_margin_pct=10.0
    )
    with pytest.raises(ValidationError, match="Unsatisfiable"):
        simulate_price(90.0, "hold", cost_price=200.0, constraints=constraints)


# -- hard bounds -----------------------------------------------------------
def test_max_price_bound_wins_over_scenario() -> None:
    constraints = PricingConstraints(
        min_price=1.0, max_price=80.0, max_change_pct=50.0, min_margin_pct=0.0
    )
    result = simulate_price(100.0, "discount", constraints=constraints)
    assert result.proposed_price == 80.0
    rules = [entry["rule"] for entry in result.applied_rules]
    assert "price_bounds" in rules


def test_min_price_bound_wins_over_scenario() -> None:
    constraints = PricingConstraints(
        min_price=95.0, max_price=500.0, max_change_pct=50.0, min_margin_pct=0.0
    )
    result = simulate_price(100.0, "custom", target_change_pct=-30.0, constraints=constraints)
    assert result.proposed_price == 95.0


def test_price_stays_within_bounds_for_every_scenario() -> None:
    for scenario in SCENARIOS:
        kwargs = {"target_change_pct": -40.0} if scenario == "custom" else {}
        result = simulate_price(100.0, scenario, constraints=BASE, **kwargs)  # type: ignore[arg-type]
        assert BASE.min_price <= result.proposed_price <= BASE.max_price


# -- money normalisation ---------------------------------------------------
def test_result_is_money_normalized_to_cents() -> None:
    result = simulate_price(33.333, "custom", target_change_pct=7.77, constraints=BASE)
    assert result.proposed_price == round(result.proposed_price, 2)


def test_normalisation_never_escapes_the_bounds() -> None:
    constraints = PricingConstraints(
        min_price=10.005, max_price=500.0, max_change_pct=50.0, min_margin_pct=0.0
    )
    result = simulate_price(10.005, "hold", constraints=constraints)
    # Cent rounding could push the value below a sub-cent bound; the bound
    # must stay authoritative.
    assert result.proposed_price >= constraints.min_price


# -- input validation ------------------------------------------------------
def test_non_positive_current_price_rejected() -> None:
    with pytest.raises(ValidationError, match="current_price"):
        simulate_price(0.0, "hold", constraints=BASE)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"min_price": 0.0},
        {"min_price": 100.0, "max_price": 100.0},
        {"max_change_pct": 0.0},
        {"max_change_pct": 150.0},
        {"min_margin_pct": -1.0},
    ],
)
def test_invalid_constraints_rejected(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValidationError):
        PricingConstraints(
            min_price=kwargs.get("min_price", 1.0),
            max_price=kwargs.get("max_price", 1_000.0),
            max_change_pct=kwargs.get("max_change_pct", 50.0),
            min_margin_pct=kwargs.get("min_margin_pct", 10.0),
        )


def test_audit_trail_records_each_applied_rule() -> None:
    constraints = PricingConstraints(
        min_price=60.0, max_price=120.0, max_change_pct=30.0, min_margin_pct=10.0
    )
    result = simulate_price(
        100.0, "custom", target_change_pct=-80.0, cost_price=90.0, constraints=constraints
    )
    # -80% target -> capped to -30% (70.0) -> lifted to the 90*1.10 margin
    # floor (99.0) -> already inside the [60, 120] bounds.
    assert result.proposed_price == 99.0
    rules = [entry["rule"] for entry in result.applied_rules]
    assert rules == ["max_change_guardrail", "margin_floor"]
    # every entry documents before/after so the API response is auditable
    for entry in result.applied_rules:
        assert "before" in entry and "after" in entry
