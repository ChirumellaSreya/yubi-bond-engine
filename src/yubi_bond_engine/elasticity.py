"""Price elasticity of demand & primary issuance clearing optimization engine."""

from __future__ import annotations

from datetime import date
from enum import Enum
from typing import Optional

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator
from scipy.optimize import brentq, minimize_scalar

from yubi_bond_engine.pricing import (
    extract_future_cashflows,
    price_and_derivatives_from_yield,
    solve_ytm,
)
from yubi_bond_engine.schedule import generate_schedule
from yubi_bond_engine.types import BondTermSheet


class ElasticityModelType(str, Enum):
    ISOELASTIC = "ISOELASTIC"
    LOGISTIC = "LOGISTIC"
    ORDER_BOOK = "ORDER_BOOK"


class OrderBookLevel(BaseModel):
    model_config = ConfigDict(frozen=True)

    clean_price: float = Field(..., gt=0.0)
    incremental_quantity: float = Field(..., gt=0.0)


class DemandCurveSpec(BaseModel):
    model_config = ConfigDict(frozen=True)

    bond_id: str
    model_type: ElasticityModelType
    target_issue_size: float = Field(..., gt=0.0)
    min_price: float = Field(default=60.0, gt=0.0)
    max_price: float = Field(default=130.0, gt=0.0)

    # Isoelastic parameters: Q(P) = base_quantity * (P / reference_price)^elasticity
    base_quantity: Optional[float] = Field(default=None, gt=0.0)
    reference_price: Optional[float] = Field(default=None, gt=0.0)
    elasticity: Optional[float] = Field(default=None, lt=0.0)

    # Logistic parameters: Q(P) = max_quantity / (1 + exp(steepness * (P - midpoint_price)))
    max_quantity: Optional[float] = Field(default=None, gt=0.0)
    midpoint_price: Optional[float] = Field(default=None, gt=0.0)
    steepness: Optional[float] = Field(default=None, gt=0.0)

    # Order-book ladder
    order_book: list[OrderBookLevel] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_spec(self) -> "DemandCurveSpec":
        if self.max_price <= self.min_price:
            raise ValueError("max_price must be strictly greater than min_price")
        if self.model_type == ElasticityModelType.ISOELASTIC:
            if None in (self.base_quantity, self.reference_price, self.elasticity):
                raise ValueError(
                    "ISOELASTIC requires base_quantity, reference_price, and elasticity"
                )
        elif self.model_type == ElasticityModelType.LOGISTIC:
            if None in (self.max_quantity, self.midpoint_price, self.steepness):
                raise ValueError(
                    "LOGISTIC requires max_quantity, midpoint_price, and steepness"
                )
        elif self.model_type == ElasticityModelType.ORDER_BOOK:
            if len(self.order_book) < 2:
                raise ValueError("ORDER_BOOK requires at least 2 price levels")
        return self


class ElasticityEvaluation(BaseModel):
    model_config = ConfigDict(frozen=True)

    bond_id: str
    clean_price: float
    ytm: float
    quantity_demanded: float
    price_elasticity: float
    yield_elasticity: float
    marginal_revenue: float
    bid_to_cover: float
    clearing_price: float
    clearing_ytm: float
    revenue_maximizing_price: float
    revenue_maximizing_ytm: float
    max_issuer_proceeds: float
    elasticity_at_optimal_price: float


class DemandCurve:
    """
    Continuous, monotonically non-increasing institutional bond demand curve Q(P).
    """

    def __init__(self, spec: DemandCurveSpec) -> None:
        self.spec = spec
        if spec.model_type == ElasticityModelType.ORDER_BOOK:
            # Sort descending by price so cumulative demand increases as price drops
            levels = sorted(spec.order_book, key=lambda lv: lv.clean_price, reverse=True)
            prices_desc = np.array([lv.clean_price for lv in levels], dtype=np.float64)
            cum_qty = np.cumsum([lv.incremental_quantity for lv in levels], dtype=np.float64)
            # Store ascending prices for np.interp
            self._ob_prices = prices_desc[::-1]
            self._ob_qtys = cum_qty[::-1]
        else:
            self._ob_prices = np.empty(0, dtype=np.float64)
            self._ob_qtys = np.empty(0, dtype=np.float64)

    def quantity(self, clean_price: float) -> float:
        p = max(float(clean_price), 1e-6)
        m = self.spec.model_type
        if m == ElasticityModelType.ISOELASTIC:
            assert self.spec.base_quantity is not None
            assert self.spec.reference_price is not None
            assert self.spec.elasticity is not None
            return float(
                self.spec.base_quantity * (p / self.spec.reference_price) ** self.spec.elasticity
            )

        if m == ElasticityModelType.LOGISTIC:
            assert self.spec.max_quantity is not None
            assert self.spec.midpoint_price is not None
            assert self.spec.steepness is not None
            z = np.clip(self.spec.steepness * (p - self.spec.midpoint_price), -60.0, 60.0)
            return float(self.spec.max_quantity / (1.0 + np.exp(z)))

        # ORDER_BOOK piecewise-linear cumulative demand
        return float(
            np.interp(
                p,
                self._ob_prices,
                self._ob_qtys,
                left=self._ob_qtys[0],
                right=0.0,
            )
        )

    def dq_dp(self, clean_price: float) -> float:
        p = max(float(clean_price), 1e-6)
        m = self.spec.model_type
        if m == ElasticityModelType.ISOELASTIC:
            assert self.spec.elasticity is not None
            return self.spec.elasticity * self.quantity(p) / p

        if m == ElasticityModelType.LOGISTIC:
            assert self.spec.max_quantity is not None
            assert self.spec.steepness is not None
            q = self.quantity(p)
            return -self.spec.steepness * q * (1.0 - q / self.spec.max_quantity)

        # Piecewise-linear derivative with central-difference smoothing at knots
        eps = 1e-4
        return (self.quantity(p + eps) - self.quantity(p - eps)) / (2.0 * eps)

    def price_elasticity(self, clean_price: float) -> float:
        """Exact point price elasticity of demand: (dQ/dP) * (P/Q)."""
        q = self.quantity(clean_price)
        if q <= 1e-12:
            return 0.0
        if self.spec.model_type == ElasticityModelType.ISOELASTIC:
            assert self.spec.elasticity is not None
            return float(self.spec.elasticity)
        return float(self.dq_dp(clean_price) * clean_price / q)

    def arc_elasticity(self, p1: float, p2: float) -> float:
        """Midpoint (arc) price elasticity between `p1` and `p2`."""
        q1 = self.quantity(p1)
        q2 = self.quantity(p2)
        if abs(p2 - p1) < 1e-12 or (q1 + q2) <= 1e-12:
            return 0.0
        return float(((q2 - q1) / (q1 + q2)) / ((p2 - p1) / (p1 + p2)))

    def marginal_revenue(self, clean_price: float) -> float:
        """
        Marginal revenue wrt quantity (or price-scaled):
        d(P*Q)/dP = Q + P * dQ/dP = Q * (1 + elasticity).
        """
        q = self.quantity(clean_price)
        return float(q + clean_price * self.dq_dp(clean_price))

    def solve_clearing_price(self, target_size: Optional[float] = None) -> float:
        """
        Find highest clean price P* where Q(P*) >= target_size.
        """
        target = target_size if target_size is not None else self.spec.target_issue_size
        lo = self.spec.min_price
        hi = self.spec.max_price

        q_lo = self.quantity(lo)
        q_hi = self.quantity(hi)
        if q_lo < target:
            return lo
        if q_hi >= target:
            return hi

        return float(brentq(lambda p: self.quantity(p) - target, lo, hi, xtol=1e-10))

    def optimize_issuer_proceeds(
        self, max_allotment: Optional[float] = None
    ) -> tuple[float, float]:
        """
        Maximize issuer proceeds (P / 100) * min(Q(P), max_allotment) over [min_price, max_price].
        Returns `(optimal_clean_price, max_proceeds)`.
        """
        cap = max_allotment if max_allotment is not None else float("inf")

        def _neg_rev(p: float) -> float:
            q_eff = min(self.quantity(p), cap)
            return -(p / 100.0) * q_eff

        res = minimize_scalar(
            _neg_rev,
            bounds=(self.spec.min_price, self.spec.max_price),
            method="bounded",
            options={"xatol": 1e-9},
        )
        opt_p = float(res.x)
        # Also check exact boundary/order-book knot points for non-smooth order books
        if self.spec.model_type == ElasticityModelType.ORDER_BOOK:
            candidates = list(self._ob_prices) + [self.spec.min_price, self.spec.max_price, opt_p]
            candidates = [
                c for c in candidates if self.spec.min_price <= c <= self.spec.max_price
            ]
            best_p = max(candidates, key=lambda c: (c / 100.0) * min(self.quantity(c), cap))
            return float(best_p), float((best_p / 100.0) * min(self.quantity(best_p), cap))

        return opt_p, float(-res.fun)


def analyze_bond_demand(
    term: BondTermSheet,
    demand_spec: DemandCurveSpec,
    settlement_date: date,
    current_clean_price: float,
    current_ytm: float,
    modified_duration: float,
) -> ElasticityEvaluation:
    """Couple bond pricing sensitivities with institutional demand elasticity."""
    curve = DemandCurve(demand_spec)
    schedule = generate_schedule(term)
    cfs, times, accrued = extract_future_cashflows(term, schedule, settlement_date)

    qty = curve.quantity(current_clean_price)
    p_elast = curve.price_elasticity(current_clean_price)
    # Yield elasticity: (dQ/dy)*(y/Q) = (dQ/dP)*(dP/dy)*(y/Q) = p_elast * (-mod_dur * dirty) * (y / clean)
    dirty_p = current_clean_price + accrued
    if current_clean_price > 0.0:
        y_elast = p_elast * (-modified_duration * dirty_p / current_clean_price) * current_ytm
    else:
        y_elast = 0.0

    mr = curve.marginal_revenue(current_clean_price)
    btc = qty / demand_spec.target_issue_size

    clear_p = curve.solve_clearing_price()
    clear_ytm = solve_ytm(
        cfs, times, clear_p + accrued, compounding=term.compounding, initial_guess=current_ytm
    )

    opt_p, max_rev = curve.optimize_issuer_proceeds()
    opt_ytm = solve_ytm(
        cfs, times, opt_p + accrued, compounding=term.compounding, initial_guess=current_ytm
    )
    opt_elast = curve.price_elasticity(opt_p)

    return ElasticityEvaluation(
        bond_id=term.bond_id,
        clean_price=current_clean_price,
        ytm=current_ytm,
        quantity_demanded=qty,
        price_elasticity=p_elast,
        yield_elasticity=y_elast,
        marginal_revenue=mr,
        bid_to_cover=btc,
        clearing_price=clear_p,
        clearing_ytm=clear_ytm,
        revenue_maximizing_price=opt_p,
        revenue_maximizing_ytm=opt_ytm,
        max_issuer_proceeds=max_rev,
        elasticity_at_optimal_price=opt_elast,
    )
