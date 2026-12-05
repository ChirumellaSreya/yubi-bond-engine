"""High-throughput vectorized NumPy batch bond pricing kernel."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Optional, Sequence

import numpy as np

from yubi_bond_engine.calendar import FinancialCalendar
from yubi_bond_engine.curves import ZeroCurve
from yubi_bond_engine.pricing import extract_future_cashflows
from yubi_bond_engine.schedule import generate_schedule
from yubi_bond_engine.types import BondTermSheet, CompoundingConvention


@dataclass(frozen=True)
class BatchPricingOutput:
    bond_ids: tuple[str, ...]
    dirty_prices: np.ndarray
    clean_prices: np.ndarray
    accrued_interests: np.ndarray
    ytms: np.ndarray
    macaulay_durations: np.ndarray
    modified_durations: np.ndarray
    convexities: np.ndarray
    dv01s: np.ndarray


@dataclass(frozen=True)
class PreparedBatchPortfolio:
    """
    Pre-compiled contiguous cash-flow tensors for ultra-fast repeated curve
    re-valuations (e.g., VaR, stress scenarios, Monte Carlo shocks).
    """

    bond_ids: tuple[str, ...]
    cf_matrix: np.ndarray
    time_matrix: np.ndarray
    mask_matrix: np.ndarray
    accrued: np.ndarray
    credit_spreads: np.ndarray
    comp_freqs: np.ndarray
    is_continuous: np.ndarray
    is_simple: np.ndarray
    init_yield_guess: np.ndarray
    t_offset: float


def prepare_batch_portfolio(
    bonds: Sequence[BondTermSheet],
    curve: ZeroCurve,
    settlement_date: Optional[date] = None,
    settlement_days: int = 1,
) -> PreparedBatchPortfolio:
    """Compile heterogeneous term sheets into contiguous 2D float64 tensors."""
    n_bonds = len(bonds)
    if n_bonds == 0:
        empty = np.zeros((0, 0), dtype=np.float64)
        empty_1d = np.zeros(0, dtype=np.float64)
        return PreparedBatchPortfolio(
            bond_ids=(),
            cf_matrix=empty,
            time_matrix=empty,
            mask_matrix=empty,
            accrued=empty_1d,
            credit_spreads=empty_1d,
            comp_freqs=empty_1d,
            is_continuous=np.zeros(0, dtype=bool),
            is_simple=np.zeros(0, dtype=bool),
            init_yield_guess=empty_1d,
            t_offset=0.0,
        )

    val_date = curve.reference_date
    default_cal = FinancialCalendar(bonds[0].calendar)
    default_settle = settlement_date or default_cal.advance_business_days(
        val_date, settlement_days
    )
    t_offset = curve.time_from_reference(default_settle)

    extracted_cfs: list[np.ndarray] = []
    extracted_ts: list[np.ndarray] = []
    accrued = np.zeros(n_bonds, dtype=np.float64)
    credit_spreads = np.zeros(n_bonds, dtype=np.float64)
    comp_freqs = np.ones(n_bonds, dtype=np.float64)
    is_cont = np.zeros(n_bonds, dtype=bool)
    is_simp = np.zeros(n_bonds, dtype=bool)
    guesses = np.zeros(n_bonds, dtype=np.float64)
    max_len = 1

    for idx, term in enumerate(bonds):
        sched = generate_schedule(term, forward_curve=curve)
        cfs, ts, ai = extract_future_cashflows(term, sched, default_settle)
        extracted_cfs.append(cfs)
        extracted_ts.append(ts)
        max_len = max(max_len, len(cfs))
        accrued[idx] = ai
        credit_spreads[idx] = term.credit_spread_bps * 1e-4
        guesses[idx] = max(0.01, term.coupon_rate + credit_spreads[idx])

        if term.compounding == CompoundingConvention.CONTINUOUS:
            is_cont[idx] = True
            comp_freqs[idx] = 1.0
        elif term.compounding == CompoundingConvention.SIMPLE:
            is_simp[idx] = True
            comp_freqs[idx] = 1.0
        else:
            comp_freqs[idx] = float(term.compounding.periods_per_year)

    cf_mat = np.zeros((n_bonds, max_len), dtype=np.float64)
    t_mat = np.zeros((n_bonds, max_len), dtype=np.float64)
    mask_mat = np.zeros((n_bonds, max_len), dtype=np.float64)

    for idx, (cfs, ts) in enumerate(zip(extracted_cfs, extracted_ts)):
        m = len(cfs)
        if m > 0:
            cf_mat[idx, :m] = cfs
            t_mat[idx, :m] = ts
            mask_mat[idx, :m] = 1.0

    return PreparedBatchPortfolio(
        bond_ids=tuple(b.bond_id for b in bonds),
        cf_matrix=cf_mat,
        time_matrix=t_mat,
        mask_matrix=mask_mat,
        accrued=accrued,
        credit_spreads=credit_spreads,
        comp_freqs=comp_freqs,
        is_continuous=is_cont,
        is_simple=is_simp,
        init_yield_guess=guesses,
        t_offset=t_offset,
    )


def price_prepared_batch(
    portfolio: PreparedBatchPortfolio,
    curve: ZeroCurve,
    ytm_tol: float = 1e-12,
    max_ytm_iters: int = 20,
) -> BatchPricingOutput:
    """
    Evaluate dirty/clean prices, YTM (vectorized Halley), durations,
    convexity, and DV01 across all bonds simultaneously.
    """
    n_bonds = len(portfolio.bond_ids)
    if n_bonds == 0:
        empty = np.zeros(0, dtype=np.float64)
        return BatchPricingOutput((), empty, empty, empty, empty, empty, empty, empty, empty)

    cf = portfolio.cf_matrix
    t = portfolio.time_matrix
    mask = portfolio.mask_matrix

    df_settle = curve.discount_factor_t(portfolio.t_offset)
    curve_dfs = curve.discount_factors_t(portfolio.t_offset + t) / max(df_settle, 1e-15)
    risky_dfs = curve_dfs * np.exp(-portfolio.credit_spreads[:, None] * t) * mask
    dirty_prices = np.sum(cf * risky_dfs, axis=1)
    clean_prices = dirty_prices - portfolio.accrued

    # Vectorized Halley solver for YTM
    y = portfolio.init_yield_guess.copy()
    f = portfolio.comp_freqs[:, None]
    cont = portfolio.is_continuous[:, None]
    simp = portfolio.is_simple[:, None]
    periodic = ~(cont | simp)

    active = dirty_prices > 0.0
    for _ in range(max_ytm_iters):
        if not np.any(active):
            break
        y_col = y[:, None]
        # Compute discount factors & derivatives uniformly across compounding types
        base = np.where(periodic, np.maximum(1.0 + y_col / f, 1e-8), 1.0)
        denom_simp = np.where(simp, np.maximum(1.0 + y_col * t, 1e-8), 1.0)

        df_per = np.power(base, -f * t)
        df_cont = np.exp(-y_col * t)
        df_simp = 1.0 / denom_simp

        dfs = np.where(cont, df_cont, np.where(simp, df_simp, df_per)) * mask
        pv_cf = cf * dfs
        p = np.sum(pv_cf, axis=1)
        diff = p - dirty_prices

        converged = np.abs(diff) <= ytm_tol * np.maximum(1.0, dirty_prices)
        active = active & (~converged)
        if not np.any(active):
            break

        dp_per = -np.sum(t * pv_cf, axis=1) / base[:, 0]
        dp_cont = -np.sum(t * pv_cf, axis=1)
        dp_simp = -np.sum(pv_cf * t * df_simp, axis=1)
        dp = np.where(
            portfolio.is_continuous,
            dp_cont,
            np.where(portfolio.is_simple, dp_simp, dp_per),
        )

        d2p_per = np.sum(pv_cf * t * (t + 1.0 / f), axis=1) / (base[:, 0] ** 2)
        d2p_cont = np.sum((t ** 2) * pv_cf, axis=1)
        d2p_simp = 2.0 * np.sum(pv_cf * (t * df_simp) ** 2, axis=1)
        d2p = np.where(
            portfolio.is_continuous,
            d2p_cont,
            np.where(portfolio.is_simple, d2p_simp, d2p_per),
        )

        denom = 2.0 * dp * dp - diff * d2p
        step = np.where(
            np.abs(denom) > 1e-24,
            (2.0 * diff * dp) / np.where(np.abs(denom) > 1e-24, denom, 1.0),
            diff / np.where(np.abs(dp) > 1e-18, dp, 1.0),
        )
        # Clamp individual Newton/Halley step for global stability
        step = np.clip(step, -0.25, 0.25)
        y = np.where(active, y - step, y)
        y = np.maximum(y, np.where(portfolio.is_continuous | portfolio.is_simple, -0.85, -portfolio.comp_freqs + 1e-3))

    # Final exact risk metrics at converged YTM
    y_col = y[:, None]
    base = np.where(periodic, np.maximum(1.0 + y_col / f, 1e-8), 1.0)
    denom_simp = np.where(simp, np.maximum(1.0 + y_col * t, 1e-8), 1.0)
    dfs = np.where(
        cont,
        np.exp(-y_col * t),
        np.where(simp, 1.0 / denom_simp, np.power(base, -f * t)),
    ) * mask
    pv_cf = cf * dfs
    mac_num = np.sum(t * pv_cf, axis=1)
    safe_dirty = np.where(dirty_prices > 0.0, dirty_prices, 1.0)

    mac_dur = np.where(dirty_prices > 0.0, mac_num / safe_dirty, 0.0)
    dp_final = np.where(
        portfolio.is_continuous,
        -mac_num,
        np.where(
            portfolio.is_simple,
            -np.sum(pv_cf * t / denom_simp, axis=1),
            -mac_num / base[:, 0],
        ),
    )
    mod_dur = np.where(dirty_prices > 0.0, -dp_final / safe_dirty, 0.0)

    d2p_final = np.where(
        portfolio.is_continuous,
        np.sum((t ** 2) * pv_cf, axis=1),
        np.where(
            portfolio.is_simple,
            2.0 * np.sum(pv_cf * (t / denom_simp) ** 2, axis=1),
            np.sum(pv_cf * t * (t + 1.0 / f), axis=1) / (base[:, 0] ** 2),
        ),
    )
    convexities = np.where(dirty_prices > 0.0, d2p_final / safe_dirty, 0.0)
    dv01s = mod_dur * dirty_prices * 1e-4

    return BatchPricingOutput(
        bond_ids=portfolio.bond_ids,
        dirty_prices=dirty_prices,
        clean_prices=clean_prices,
        accrued_interests=portfolio.accrued,
        ytms=y,
        macaulay_durations=mac_dur,
        modified_durations=mod_dur,
        convexities=convexities,
        dv01s=dv01s,
    )


def price_batch(
    bonds: Sequence[BondTermSheet],
    curve: ZeroCurve,
    settlement_date: Optional[date] = None,
    settlement_days: int = 1,
) -> BatchPricingOutput:
    """One-shot vectorized batch pricing for heterogeneous bond portfolios."""
    prepared = prepare_batch_portfolio(
        bonds, curve, settlement_date=settlement_date, settlement_days=settlement_days
    )
    return price_prepared_batch(prepared, curve)
