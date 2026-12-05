"""Deterministic high-precision bond pricing, yield solver, OAS lattice, and risk engine."""

from __future__ import annotations

import math
from datetime import date
from typing import Optional

import numpy as np
from scipy.optimize import brentq

from yubi_bond_engine.calendar import FinancialCalendar
from yubi_bond_engine.curves import ZeroCurve
from yubi_bond_engine.daycount import year_fraction
from yubi_bond_engine.schedule import generate_schedule
from yubi_bond_engine.types import (
    BondTermSheet,
    CashFlowSchedule,
    CompoundingConvention,
    CouponType,
    OptionType,
    PricingResult,
)

STANDARD_KEY_RATE_TENORS: tuple[float, ...] = (1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 20.0, 30.0)


def compute_accrued_interest(
    term: BondTermSheet,
    schedule: CashFlowSchedule,
    settlement_date: date,
) -> float:
    """Compute exact accrued interest at `settlement_date`."""
    if term.coupon_type == CouponType.ZERO_COUPON:
        return 0.0
    for p in schedule.periods:
        if p.accrual_start <= settlement_date < p.accrual_end:
            accrued_dcf = year_fraction(
                p.accrual_start,
                settlement_date,
                convention=term.day_count,
                ref_start=p.ref_start,
                ref_end=p.ref_end,
                frequency=term.frequency,
                is_termination=(p.period_index == len(schedule.periods)),
            )
            return p.notional_before * p.coupon_rate * accrued_dcf
    return 0.0


def extract_future_cashflows(
    term: BondTermSheet,
    schedule: CashFlowSchedule,
    settlement_date: date,
) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Return `(cashflows, times_in_years, accrued_interest)` for all cash flows
    strictly after `settlement_date`.

    Times are accumulated from period year fractions to preserve exact
    day-count partition of unity and par-bond invariants.
    """
    accrued = compute_accrued_interest(term, schedule, settlement_date)
    cfs: list[float] = []
    times: list[float] = []
    cum_t = 0.0

    for idx, p in enumerate(schedule.periods):
        if p.payment_date <= settlement_date:
            continue
        if p.accrual_start <= settlement_date < p.accrual_end:
            accrued_dcf = year_fraction(
                p.accrual_start,
                settlement_date,
                convention=term.day_count,
                ref_start=p.ref_start,
                ref_end=p.ref_end,
                frequency=term.frequency if term.frequency > 0 else 1,
                is_termination=(idx == len(schedule.periods) - 1),
            )
            rem_dcf = max(0.0, p.year_fraction - accrued_dcf)
            cum_t += rem_dcf
        elif settlement_date < p.accrual_start and len(cfs) == 0:
            # Forward-settling bond before dated date
            pre_dcf = year_fraction(
                settlement_date,
                p.accrual_start,
                convention=term.day_count,
                ref_start=p.ref_start,
                ref_end=p.ref_end,
                frequency=term.frequency if term.frequency > 0 else 1,
            )
            cum_t += pre_dcf + p.year_fraction
        else:
            cum_t += p.year_fraction

        cfs.append(p.total_cashflow)
        times.append(cum_t)

    return (
        np.asarray(cfs, dtype=np.float64),
        np.asarray(times, dtype=np.float64),
        accrued,
    )


def price_and_derivatives_from_yield(
    cfs: np.ndarray,
    times: np.ndarray,
    ytm: float,
    compounding: CompoundingConvention,
) -> tuple[float, float, float, float]:
    """
    Return `(dirty_price, dP/dy, d2P/dy2, macaulay_duration_numerator)`.
    """
    if len(cfs) == 0:
        return 0.0, 0.0, 0.0, 0.0

    if compounding == CompoundingConvention.CONTINUOUS:
        dfs = np.exp(-ytm * times)
        pv_cf = cfs * dfs
        price = float(np.sum(pv_cf))
        dp_dy = float(-np.sum(times * pv_cf))
        d2p_dy2 = float(np.sum((times ** 2) * pv_cf))
        mac_num = -dp_dy
        return price, dp_dy, d2p_dy2, mac_num

    if compounding == CompoundingConvention.SIMPLE:
        denom = 1.0 + ytm * times
        if np.any(denom <= 1e-12):
            raise ValueError("Invalid simple yield causing non-positive discount factor")
        inv = 1.0 / denom
        pv_cf = cfs * inv
        price = float(np.sum(pv_cf))
        dp_dy = float(-np.sum(pv_cf * times * inv))
        d2p_dy2 = float(2.0 * np.sum(pv_cf * (times * inv) ** 2))
        mac_num = float(np.sum(times * pv_cf))
        return price, dp_dy, d2p_dy2, mac_num

    freq = float(compounding.periods_per_year)
    base = 1.0 + ytm / freq
    if base <= 1e-12:
        raise ValueError("Yield below compounding lower bound")
    exponents = freq * times
    dfs = np.power(base, -exponents)
    pv_cf = cfs * dfs
    price = float(np.sum(pv_cf))
    mac_num = float(np.sum(times * pv_cf))
    dp_dy = -mac_num / base
    d2p_dy2 = float(np.sum(pv_cf * times * (times + 1.0 / freq))) / (base * base)
    return price, dp_dy, d2p_dy2, mac_num


def solve_ytm(
    cfs: np.ndarray,
    times: np.ndarray,
    target_dirty_price: float,
    compounding: CompoundingConvention,
    initial_guess: float = 0.07,
    tol: float = 1e-13,
) -> float:
    """
    Solve Yield-To-Maturity via cubic Halley's method with Brent bracketed fallback.
    """
    if len(cfs) == 0 or target_dirty_price <= 0.0:
        return 0.0

    y = max(-0.5, min(2.0, initial_guess))
    lower_bound = -0.95
    if compounding != CompoundingConvention.CONTINUOUS:
        if compounding == CompoundingConvention.SIMPLE:
            lower_bound = -0.95 / max(float(np.max(times)), 1.0)
        else:
            lower_bound = -float(compounding.periods_per_year) + 1e-4

    for _ in range(25):
        if y <= lower_bound:
            break
        try:
            p, dp, d2p, _ = price_and_derivatives_from_yield(
                cfs, times, y, compounding
            )
        except ValueError:
            break
        diff = p - target_dirty_price
        if abs(diff) <= tol * max(1.0, target_dirty_price):
            return float(y)
        if abs(dp) < 1e-18:
            break
        # Halley step
        denom = 2.0 * dp * dp - diff * d2p
        if abs(denom) < 1e-24:
            step = diff / dp
        else:
            step = (2.0 * diff * dp) / denom
        y_next = y - step
        if not np.isfinite(y_next) or y_next <= lower_bound or y_next > 10.0:
            break
        if abs(y_next - y) < 1e-14:
            return float(y_next)
        y = y_next

    # Guaranteed Brent fallback
    def _obj(cand_y: float) -> float:
        val, _, _, _ = price_and_derivatives_from_yield(
            cfs, times, cand_y, compounding
        )
        return val - target_dirty_price

    lo = max(lower_bound + 1e-4, -0.90)
    hi = 5.0
    while _obj(lo) < 0.0 and lo > lower_bound + 1e-6:
        lo = 0.5 * (lo + lower_bound)
    while _obj(hi) > 0.0 and hi < 100.0:
        hi *= 2.0
    return float(brentq(_obj, lo, hi, xtol=tol, rtol=tol, maxiter=100))


def solve_z_spread(
    cfs: np.ndarray,
    times: np.ndarray,
    base_dfs: np.ndarray,
    target_dirty_price: float,
    tol: float = 1e-13,
) -> float:
    """Solve continuous zero-volatility spread (in decimal) over `base_dfs`."""
    if len(cfs) == 0 or target_dirty_price <= 0.0:
        return 0.0

    z = 0.0
    for _ in range(25):
        exp_z = np.exp(-z * times)
        pv_cf = cfs * base_dfs * exp_z
        pv = float(np.sum(pv_cf))
        diff = pv - target_dirty_price
        if abs(diff) <= tol * max(1.0, target_dirty_price):
            return float(z)
        dp = float(-np.sum(times * pv_cf))
        if abs(dp) < 1e-18:
            break
        z_next = z - diff / dp
        if not np.isfinite(z_next) or abs(z_next) > 5.0:
            break
        z = z_next

    def _obj(cand_z: float) -> float:
        return float(np.sum(cfs * base_dfs * np.exp(-cand_z * times))) - target_dirty_price

    return float(brentq(_obj, -0.5, 5.0, xtol=tol, rtol=tol, maxiter=100))


def _calibrate_bdt_lattice(
    curve: ZeroCurve,
    t_offset: float,
    horizon: float,
    steps: int,
    sigma: float,
) -> tuple[np.ndarray, float]:
    """
    Calibrate a Black-Derman-Toy short-rate binomial tree matching the
    zero curve from `t_offset` to `t_offset + horizon`.

    Returns `(short_rate_tree[steps, steps], dt)`.
    """
    dt = horizon / steps
    rates = np.zeros((steps, steps), dtype=np.float64)
    # Arrow-Debreu state prices Q[j] at current step
    q_state = np.array([1.0], dtype=np.float64)
    df_start = curve.discount_factor_t(t_offset)
    vol_term = sigma * math.sqrt(dt)

    for k in range(steps):
        t_next = t_offset + (k + 1) * dt
        target_df = curve.discount_factor_t(t_next) / max(df_start, 1e-15)
        j_idx = np.arange(k + 1, dtype=np.float64)
        mult = np.exp((2.0 * j_idx - k) * vol_term)

        # Solve median rate r_0 such that sum_j Q[j] * exp(-r_0 * mult[j] * dt) == target_df
        def _df_err(log_r0: float) -> float:
            r0 = math.exp(log_r0)
            r_k = np.minimum(r0 * mult, 2.0)
            return float(np.sum(q_state * np.exp(-r_k * dt))) - target_df

        fwd_guess = max(1e-4, -math.log(max(target_df / max(float(np.sum(q_state)), 1e-12), 1e-12)) / dt)
        # Ensure bracket covers target
        lo, hi = math.log(1e-6), math.log(1.5)
        if _df_err(lo) < 0.0 or _df_err(hi) > 0.0:
            r0_sol = fwd_guess
        else:
            r0_sol = math.exp(brentq(_df_err, lo, hi, xtol=1e-11, maxiter=60))

        r_k = r0_sol * mult
        rates[k, : k + 1] = r_k

        # Propagate Arrow-Debreu prices to step k+1
        if k + 1 < steps:
            step_dfs = np.exp(-r_k * dt)
            q_next = np.zeros(k + 2, dtype=np.float64)
            contrib = 0.5 * q_state * step_dfs
            q_next[:-1] += contrib
            q_next[1:] += contrib
            q_state = q_next

    return rates, dt


def _price_option_lattice(
    term: BondTermSheet,
    schedule: CashFlowSchedule,
    curve: ZeroCurve,
    settlement_date: date,
    oas_decimal: float,
    sigma: float,
    apply_options: bool = True,
) -> float:
    """
    Backward-induction lattice pricing for callable/puttable bonds.
    """
    cfs, times, accrued = extract_future_cashflows(term, schedule, settlement_date)
    if len(cfs) == 0:
        return 0.0

    horizon = float(times[-1])
    if horizon <= 1e-6:
        return float(np.sum(cfs))

    steps = max(16, min(144, int(round(horizon * 12))))
    dt = horizon / steps
    t_offset = curve.time_from_reference(settlement_date)
    rates, _ = _calibrate_bdt_lattice(curve, t_offset, horizon, steps, sigma)

    # Map cash flows to discrete lattice steps
    cf_grid = np.zeros(steps + 1, dtype=np.float64)
    for cf_val, cf_t in zip(cfs, times):
        step_idx = min(steps, max(1, int(round(cf_t / dt))))
        cf_grid[step_idx] += cf_val

    # Map embedded options (step_idx -> list of (OptionType, dirty_strike))
    call_strikes: dict[int, float] = {}
    put_strikes: dict[int, float] = {}
    if apply_options and term.embedded_options:
        for opt in term.embedded_options:
            if opt.exercise_date <= settlement_date:
                continue
            opt_t = year_fraction(settlement_date, opt.exercise_date, term.day_count)
            if opt_t > horizon + 1e-6:
                continue
            step_idx = min(steps - 1, max(1, int(round(opt_t / dt))))
            ex_date = opt.exercise_date
            ai_at_opt = compute_accrued_interest(term, schedule, ex_date)
            dirty_strike = opt.strike_price * (term.face_value / 100.0) + ai_at_opt
            if opt.option_type == OptionType.CALL:
                if step_idx not in call_strikes or dirty_strike < call_strikes[step_idx]:
                    call_strikes[step_idx] = dirty_strike
            else:
                if step_idx not in put_strikes or dirty_strike > put_strikes[step_idx]:
                    put_strikes[step_idx] = dirty_strike

    # Terminal payoff
    values = np.full(steps + 1, cf_grid[steps], dtype=np.float64)
    for k in range(steps - 1, -1, -1):
        r_k = rates[k, : k + 1] + oas_decimal
        disc = np.exp(-r_k * dt)
        cont = 0.5 * (values[:-1] + values[1:]) * disc
        if k > 0:
            if k in call_strikes:
                cont = np.minimum(cont, call_strikes[k])
            if k in put_strikes:
                cont = np.maximum(cont, put_strikes[k])
            cont = cont + cf_grid[k]
        values = cont

    return float(values[0])


def price_bond(
    term: BondTermSheet,
    curve: ZeroCurve,
    settlement_date: Optional[date] = None,
    settlement_days: int = 1,
    short_rate_vol: float = 0.012,
    compute_key_rates: bool = True,
) -> PricingResult:
    """
    Compute full deterministic price, yield, spreads, duration/convexity,
    key-rate DV01s, and optionality adjustments for a single bond.
    """
    val_date = curve.reference_date
    if settlement_date is None:
        cal = FinancialCalendar(term.calendar)
        settlement_date = cal.advance_business_days(val_date, settlement_days)

    schedule = generate_schedule(term, forward_curve=curve)
    cfs, times, accrued = extract_future_cashflows(term, schedule, settlement_date)

    if len(cfs) == 0:
        return PricingResult(
            bond_id=term.bond_id,
            valuation_date=val_date,
            settlement_date=settlement_date,
            dirty_price=0.0,
            clean_price=0.0,
            accrued_interest=0.0,
            ytm=0.0,
            z_spread_bps=0.0,
            g_spread_bps=0.0,
            macaulay_duration=0.0,
            modified_duration=0.0,
            effective_duration=0.0,
            convexity=0.0,
            dv01=0.0,
        )

    t_offset = curve.time_from_reference(settlement_date)
    curve_times = t_offset + times
    df_settle = curve.discount_factor_t(t_offset)
    base_dfs = curve.discount_factors_t(curve_times) / max(df_settle, 1e-15)

    credit_spread = term.credit_spread_bps * 1e-4
    risky_dfs = base_dfs * np.exp(-credit_spread * times)

    dirty_price = float(np.sum(cfs * risky_dfs))
    clean_price = dirty_price - accrued

    ytm = solve_ytm(
        cfs,
        times,
        dirty_price,
        compounding=term.compounding,
        initial_guess=max(0.01, term.coupon_rate + credit_spread),
    )

    _, dp_dy, d2p_dy2, mac_num = price_and_derivatives_from_yield(
        cfs, times, ytm, term.compounding
    )
    mac_dur = mac_num / dirty_price if dirty_price > 0.0 else 0.0
    mod_dur = -dp_dy / dirty_price if dirty_price > 0.0 else 0.0
    convexity = d2p_dy2 / dirty_price if dirty_price > 0.0 else 0.0
    dv01 = mod_dur * dirty_price * 1e-4

    z_spread_dec = solve_z_spread(cfs, times, base_dfs, dirty_price)
    z_spread_bps = z_spread_dec * 1e4

    bench_par = curve.par_yield_at(
        float(times[-1]), frequency=term.frequency if term.frequency > 0 else 2
    )
    g_spread_bps = (ytm - bench_par) * 1e4

    # Effective duration via +/- 10 bps parallel shock
    bump_bps = 10.0
    curve_up = curve.parallel_shift(bump_bps)
    curve_dn = curve.parallel_shift(-bump_bps)

    def _curve_dirty(c: ZeroCurve) -> float:
        df_s = c.discount_factor_t(t_offset)
        dfs_b = c.discount_factors_t(curve_times) / max(df_s, 1e-15)
        return float(np.sum(cfs * dfs_b * np.exp(-credit_spread * times)))

    if term.embedded_options:
        straight_tree = _price_option_lattice(
            term, schedule, curve, settlement_date, credit_spread, short_rate_vol, apply_options=False
        )
        opt_tree = _price_option_lattice(
            term, schedule, curve, settlement_date, credit_spread, short_rate_vol, apply_options=True
        )
        option_value = straight_tree - opt_tree  # positive for callable, negative for puttable
        oa_dirty = dirty_price - option_value
        p_up = _price_option_lattice(
            term, schedule, curve_up, settlement_date, credit_spread, short_rate_vol, apply_options=True
        )
        p_dn = _price_option_lattice(
            term, schedule, curve_dn, settlement_date, credit_spread, short_rate_vol, apply_options=True
        )
        eff_dur = (p_dn - p_up) / (2.0 * max(opt_tree, 1e-8) * (bump_bps * 1e-4))
        oas_bps = term.credit_spread_bps
    else:
        oa_dirty = None
        option_value = 0.0
        oas_bps = None
        p_up = _curve_dirty(curve_up)
        p_dn = _curve_dirty(curve_dn)
        eff_dur = (p_dn - p_up) / (2.0 * max(dirty_price, 1e-8) * (bump_bps * 1e-4))

    kr_dv01: dict[str, float] = {}
    if compute_key_rates:
        active_tenors = [k for k in STANDARD_KEY_RATE_TENORS if k <= float(times[-1]) + 5.0]
        if not active_tenors:
            active_tenors = [STANDARD_KEY_RATE_TENORS[0]]
        for idx, k_tenor in enumerate(active_tenors):
            left_t = active_tenors[idx - 1] if idx > 0 else None
            right_t = active_tenors[idx + 1] if idx + 1 < len(active_tenors) else None
            c_up = curve.key_rate_shift(k_tenor, 1.0, left_tenor=left_t, right_tenor=right_t)
            c_dn = curve.key_rate_shift(k_tenor, -1.0, left_tenor=left_t, right_tenor=right_t)
            kr_val = (_curve_dirty(c_dn) - _curve_dirty(c_up)) / 2.0
            if abs(kr_val) > 1e-10:
                kr_dv01[f"{int(k_tenor)}Y"] = kr_val

    return PricingResult(
        bond_id=term.bond_id,
        valuation_date=val_date,
        settlement_date=settlement_date,
        dirty_price=dirty_price,
        clean_price=clean_price,
        accrued_interest=accrued,
        ytm=ytm,
        z_spread_bps=z_spread_bps,
        g_spread_bps=g_spread_bps,
        macaulay_duration=mac_dur,
        modified_duration=mod_dur,
        effective_duration=eff_dur,
        convexity=convexity,
        dv01=dv01,
        option_adjusted_price=(oa_dirty - accrued) if oa_dirty is not None else None,
        option_value=option_value,
        oas_bps=oas_bps,
        key_rate_dv01=kr_dv01,
    )


def price_bond_from_yield(
    term: BondTermSheet,
    ytm: float,
    settlement_date: date,
) -> tuple[float, float, float, float, float, float]:
    """
    Direct yield-based pricing helper returning
    `(dirty_price, clean_price, accrued, mac_duration, mod_duration, convexity)`.
    """
    schedule = generate_schedule(term)
    cfs, times, accrued = extract_future_cashflows(term, schedule, settlement_date)
    dirty, dp_dy, d2p_dy2, mac_num = price_and_derivatives_from_yield(
        cfs, times, ytm, term.compounding
    )
    clean = dirty - accrued
    mac_dur = mac_num / dirty if dirty > 0.0 else 0.0
    mod_dur = -dp_dy / dirty if dirty > 0.0 else 0.0
    conv = d2p_dy2 / dirty if dirty > 0.0 else 0.0
    return dirty, clean, accrued, mac_dur, mod_dur, conv
