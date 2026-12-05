"""Deterministic cash-flow schedule generator supporting stubs, step-ups, floaters, and amortization."""

from __future__ import annotations

from datetime import date
from typing import TYPE_CHECKING, Optional

from yubi_bond_engine.calendar import FinancialCalendar, add_months, is_end_of_month
from yubi_bond_engine.daycount import year_fraction
from yubi_bond_engine.types import (
    AmortizationType,
    BondTermSheet,
    CashFlowPeriod,
    CashFlowSchedule,
    CouponType,
    StubType,
)

if TYPE_CHECKING:
    from yubi_bond_engine.curves import ZeroCurve


def _generate_unadjusted_dates(term: BondTermSheet) -> list[tuple[date, date, date, date, bool]]:
    """
    Generate list of (unadj_start, unadj_end, ref_start, ref_end, is_stub) tuples.
    """
    start = term.effective_dated_date
    end = term.maturity_date

    if term.coupon_type == CouponType.ZERO_COUPON:
        return [(start, end, start, end, False)]

    step_months = 12 // term.frequency
    eom = term.end_of_month and is_end_of_month(
        term.last_coupon_date or term.first_coupon_date or end
    )

    stub = term.stub_type
    # Explicit first/last coupon overrides
    if term.first_coupon_date is not None and term.last_coupon_date is not None:
        # Build regular grid between first_coupon_date and last_coupon_date
        dates = [term.first_coupon_date]
        cur = term.first_coupon_date
        while True:
            nxt = add_months(cur, step_months, preserve_eom=eom)
            if nxt >= term.last_coupon_date:
                break
            dates.append(nxt)
            cur = nxt
        dates.append(term.last_coupon_date)
        periods: list[tuple[date, date, date, date, bool]] = []
        # Front stub
        first_ref_start = add_months(term.first_coupon_date, -step_months, preserve_eom=eom)
        periods.append(
            (
                start,
                term.first_coupon_date,
                min(first_ref_start, start),
                term.first_coupon_date,
                start != first_ref_start,
            )
        )
        for i in range(len(dates) - 1):
            periods.append((dates[i], dates[i + 1], dates[i], dates[i + 1], False))
        # Back stub
        last_ref_end = add_months(term.last_coupon_date, step_months, preserve_eom=eom)
        periods.append(
            (
                term.last_coupon_date,
                end,
                term.last_coupon_date,
                max(last_ref_end, end),
                end != last_ref_end,
            )
        )
        return periods

    # Forward generation for BACK stubs
    if stub in (StubType.SHORT_BACK, StubType.LONG_BACK):
        anchor = term.first_coupon_date or start
        grid = [start]
        if term.first_coupon_date is not None:
            grid.append(term.first_coupon_date)
        cur = anchor
        while True:
            nxt = add_months(cur, step_months, preserve_eom=eom)
            if nxt >= end:
                break
            grid.append(nxt)
            cur = nxt
        grid.append(end)

        if stub == StubType.LONG_BACK and len(grid) >= 3:
            # Merge last two periods into a long back stub
            merged_end = grid.pop()
            grid[-1] = merged_end

        periods = []
        for i in range(len(grid) - 1):
            p_start, p_end = grid[i], grid[i + 1]
            expected_end = add_months(p_start, step_months, preserve_eom=eom)
            is_stub = p_end != expected_end
            if is_stub and i == len(grid) - 2:
                r_start = p_start
                r_end = max(expected_end, p_end)
            else:
                r_start, r_end = p_start, p_end
            periods.append((p_start, p_end, r_start, r_end, is_stub))
        return periods

    # Default: backward generation from maturity (handles regular, SHORT_FRONT, LONG_FRONT)
    back_anchor = term.last_coupon_date or end
    rev_grid = [end]
    if term.last_coupon_date is not None:
        rev_grid.append(term.last_coupon_date)
    cur = back_anchor
    while True:
        prev = add_months(cur, -step_months, preserve_eom=eom)
        if term.first_coupon_date is not None:
            if prev <= term.first_coupon_date:
                if rev_grid[-1] != term.first_coupon_date:
                    rev_grid.append(term.first_coupon_date)
                break
        elif prev <= start:
            break
        rev_grid.append(prev)
        cur = prev
    if rev_grid[-1] != start:
        rev_grid.append(start)

    grid = list(reversed(rev_grid))
    if stub == StubType.LONG_FRONT and len(grid) >= 3:
        expected_first_end = add_months(grid[0], step_months, preserve_eom=eom)
        if grid[1] < expected_first_end:
            # Merge period 0 and period 1 into long front stub
            grid.pop(1)

    periods = []
    for i in range(len(grid) - 1):
        p_start, p_end = grid[i], grid[i + 1]
        expected_start = add_months(p_end, -step_months, preserve_eom=eom)
        is_stub = p_start != expected_start
        if is_stub and i == 0:
            r_start = min(expected_start, p_start)
            r_end = p_end
        elif is_stub and i == len(grid) - 2:
            expected_end = add_months(p_start, step_months, preserve_eom=eom)
            r_start = p_start
            r_end = max(expected_end, p_end)
        else:
            r_start, r_end = p_start, p_end
        periods.append((p_start, p_end, r_start, r_end, is_stub))
    return periods


def _resolve_coupon_rate(
    term: BondTermSheet,
    period_start: date,
    period_end: date,
    forward_curve: Optional["ZeroCurve"] = None,
) -> float:
    if term.coupon_type == CouponType.ZERO_COUPON:
        return 0.0
    if term.coupon_type == CouponType.FIXED:
        return term.coupon_rate
    if term.coupon_type == CouponType.STEP_UP:
        rate = term.coupon_rate
        for rule in sorted(term.step_schedule, key=lambda r: r.effective_date):
            if period_start >= rule.effective_date:
                rate = rule.rate
        return rate
    if term.coupon_type == CouponType.FLOATING:
        if forward_curve is None:
            raw = term.coupon_rate + term.floating_spread
        else:
            fwd = forward_curve.forward_rate(period_start, period_end)
            raw = fwd + term.floating_spread
        if term.floating_floor is not None:
            raw = max(raw, term.floating_floor)
        if term.floating_cap is not None:
            raw = min(raw, term.floating_cap)
        return max(0.0, raw)
    raise ValueError(f"Unsupported CouponType: {term.coupon_type}")


def _compute_principal_schedule(
    term: BondTermSheet,
    num_periods: int,
    rates: list[float],
    dcfs: list[float],
) -> list[float]:
    face = term.face_value
    if term.amortization_type == AmortizationType.BULLET:
        principals = [0.0] * (num_periods - 1) + [face]
        return principals

    if term.amortization_type == AmortizationType.LINEAR:
        per_period = face / num_periods
        principals = [per_period] * (num_periods - 1)
        principals.append(face - sum(principals))
        return principals

    if term.amortization_type == AmortizationType.CUSTOM:
        if (
            term.custom_principal_pcts is None
            or len(term.custom_principal_pcts) != num_periods
        ):
            raise ValueError(
                f"custom_principal_pcts length must equal num_periods ({num_periods})"
            )
        principals = [face * pct for pct in term.custom_principal_pcts[:-1]]
        principals.append(face - sum(principals))
        return principals

    if term.amortization_type == AmortizationType.ANNUITY:
        # Solve level payment C such that ending balance == 0
        # Balance evolves: B_{k+1} = B_k * (1 + r_k * dcf_k) - C
        factors = [1.0 + rates[i] * dcfs[i] for i in range(num_periods)]
        # B_n = face * prod(factors) - C * sum_{j=0}^{n-1} prod_{k=j+1}^{n-1} factors[k]
        prod_all = 1.0
        for f in factors:
            prod_all *= f
        denom = 0.0
        suffix = 1.0
        for j in range(num_periods - 1, -1, -1):
            denom += suffix
            suffix *= factors[j]
        level_pmt = (face * prod_all) / denom
        principals: list[float] = []
        bal = face
        for i in range(num_periods - 1):
            interest = bal * rates[i] * dcfs[i]
            prin = level_pmt - interest
            principals.append(prin)
            bal -= prin
        principals.append(bal)
        return principals

    raise ValueError(f"Unsupported AmortizationType: {term.amortization_type}")


def generate_schedule(
    term: BondTermSheet,
    forward_curve: Optional["ZeroCurve"] = None,
) -> CashFlowSchedule:
    """Build deterministic cash-flow schedule with exact principal conservation."""
    cal = FinancialCalendar(term.calendar)
    raw_periods = _generate_unadjusted_dates(term)
    n = len(raw_periods)

    accrual_starts: list[date] = []
    accrual_ends: list[date] = []
    payment_dates: list[date] = []
    dcfs: list[float] = []
    rates: list[float] = []

    for idx, (u_start, u_end, r_start, r_end, _is_stub) in enumerate(raw_periods):
        pay_date = cal.adjust(u_end, term.business_day_convention)
        # Keep accrual boundaries unadjusted or adjusted? Standard bond market practice:
        # ICMA/Eurobond fixed bonds accrue on unadjusted dates while cash settles on adjusted payment dates;
        # Floating/money-market notes adjust accrual dates.
        if term.coupon_type == CouponType.FLOATING:
            a_start = cal.adjust(u_start, term.business_day_convention)
            a_end = pay_date
        else:
            a_start = u_start
            a_end = u_end

        is_term = idx == n - 1
        dcf = year_fraction(
            a_start,
            a_end,
            convention=term.day_count,
            ref_start=r_start,
            ref_end=r_end,
            frequency=term.frequency if term.frequency > 0 else 1,
            is_termination=is_term,
        )
        rate = _resolve_coupon_rate(term, a_start, a_end, forward_curve=forward_curve)
        accrual_starts.append(a_start)
        accrual_ends.append(a_end)
        payment_dates.append(pay_date)
        dcfs.append(dcf)
        rates.append(rate)

    principals = _compute_principal_schedule(term, n, rates, dcfs)

    periods: list[CashFlowPeriod] = []
    notional = term.face_value
    for idx, (u_start, u_end, r_start, r_end, is_stub) in enumerate(raw_periods):
        prin = principals[idx]
        cpn = notional * rates[idx] * dcfs[idx]
        notional_after = max(0.0, notional - prin)
        if idx == n - 1:
            notional_after = 0.0
        periods.append(
            CashFlowPeriod(
                period_index=idx + 1,
                unadjusted_start=u_start,
                unadjusted_end=u_end,
                accrual_start=accrual_starts[idx],
                accrual_end=accrual_ends[idx],
                payment_date=payment_dates[idx],
                ref_start=r_start,
                ref_end=r_end,
                year_fraction=dcfs[idx],
                coupon_rate=rates[idx],
                notional_before=notional,
                coupon_amount=cpn,
                principal_amount=prin,
                total_cashflow=cpn + prin,
                notional_after=notional_after,
                is_stub=is_stub,
            )
        )
        notional = notional_after

    return CashFlowSchedule(
        bond_id=term.bond_id,
        face_value=term.face_value,
        periods=tuple(periods),
    )
