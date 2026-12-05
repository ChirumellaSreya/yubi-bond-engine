"""ISDA & ICMA compliant day-count fraction calculations."""

from __future__ import annotations

from datetime import date
from typing import Optional

from yubi_bond_engine.calendar import add_months, is_last_day_of_feb, is_leap_year
from yubi_bond_engine.types import DayCountConvention


def _thirty_360_us(d1: date, d2: date) -> float:
    d1_day = d1.day
    d2_day = d2.day

    if is_last_day_of_feb(d1) and is_last_day_of_feb(d2):
        d2_day = 30
    if is_last_day_of_feb(d1):
        d1_day = 30
    if d2_day == 31 and d1_day >= 30:
        d2_day = 30
    if d1_day == 31:
        d1_day = 30

    return (
        360 * (d2.year - d1.year)
        + 30 * (d2.month - d1.month)
        + (d2_day - d1_day)
    ) / 360.0


def _thirty_e_360(d1: date, d2: date) -> float:
    d1_day = 30 if d1.day == 31 else d1.day
    d2_day = 30 if d2.day == 31 else d2.day
    return (
        360 * (d2.year - d1.year)
        + 30 * (d2.month - d1.month)
        + (d2_day - d1_day)
    ) / 360.0


def _thirty_e_360_isda(
    d1: date, d2: date, is_termination: bool = False
) -> float:
    d1_day = 30 if (d1.day == 31 or is_last_day_of_feb(d1)) else d1.day
    d2_day = (
        30
        if (d2.day == 31 or (not is_termination and is_last_day_of_feb(d2)))
        else d2.day
    )
    return (
        360 * (d2.year - d1.year)
        + 30 * (d2.month - d1.month)
        + (d2_day - d1_day)
    ) / 360.0


def _act_act_isda(d1: date, d2: date) -> float:
    if d1.year == d2.year:
        denom = 366.0 if is_leap_year(d1.year) else 365.0
        return (d2 - d1).days / denom

    total = 0.0
    first_year_end = date(d1.year + 1, 1, 1)
    total += (first_year_end - d1).days / (366.0 if is_leap_year(d1.year) else 365.0)

    # Full intermediate years contribute 1.0 exactly
    total += max(0, d2.year - d1.year - 1)

    last_year_start = date(d2.year, 1, 1)
    total += (d2 - last_year_start).days / (366.0 if is_leap_year(d2.year) else 365.0)
    return total


def _contains_feb29(d1: date, d2: date) -> bool:
    """Return True if Feb 29 falls in (d1, d2]."""
    for yr in range(d1.year, d2.year + 1):
        if is_leap_year(yr):
            feb29 = date(yr, 2, 29)
            if d1 < feb29 <= d2:
                return True
    return False


def _act_365l(d1: date, d2: date, frequency: int, ref_end: Optional[date]) -> float:
    if frequency == 1:
        denom = 366.0 if _contains_feb29(d1, d2) else 365.0
    else:
        anchor = ref_end or d2
        denom = 366.0 if is_leap_year(anchor.year) else 365.0
    return (d2 - d1).days / denom


def _act_act_icma(
    d1: date,
    d2: date,
    ref_start: date,
    ref_end: date,
    frequency: int,
) -> float:
    """
    ICMA Rule 251 day-count fraction.

    Handles regular periods, short stubs, and long stubs by partitioning
    irregular reference intervals into notional regular sub-periods.
    """
    if frequency <= 0:
        return _act_act_isda(d1, d2)

    months_step = 12 // frequency
    notional_next = add_months(ref_start, months_step, preserve_eom=True)

    # Regular or short stub: fits within one notional period
    if ref_end <= notional_next:
        ref_days = (ref_end - ref_start).days
        if ref_days <= 0:
            raise ValueError("ref_end must be strictly after ref_start")
        return (d2 - d1).days / (frequency * ref_days)

    # Long stub (> 1 notional period): step backwards from ref_end
    total = 0.0
    cur_end = ref_end
    while cur_end > ref_start:
        cur_start = add_months(cur_end, -months_step, preserve_eom=True)
        overlap_start = max(d1, cur_start)
        overlap_end = min(d2, cur_end)
        if overlap_end > overlap_start:
            period_days = (cur_end - cur_start).days
            total += (overlap_end - overlap_start).days / (frequency * period_days)
        cur_end = cur_start
    return total


def year_fraction(
    d1: date,
    d2: date,
    convention: DayCountConvention,
    ref_start: Optional[date] = None,
    ref_end: Optional[date] = None,
    frequency: int = 2,
    is_termination: bool = False,
) -> float:
    """Compute exact year fraction between d1 and d2 under `convention`."""
    if d2 < d1:
        raise ValueError(f"d2 ({d2}) must not precede d1 ({d1})")
    if d2 == d1:
        return 0.0

    if convention == DayCountConvention.ACT_360:
        return (d2 - d1).days / 360.0
    if convention == DayCountConvention.ACT_365F:
        return (d2 - d1).days / 365.0
    if convention == DayCountConvention.ACT_365L:
        return _act_365l(d1, d2, frequency=frequency, ref_end=ref_end)
    if convention == DayCountConvention.THIRTY_360_US:
        return _thirty_360_us(d1, d2)
    if convention == DayCountConvention.THIRTY_E_360:
        return _thirty_e_360(d1, d2)
    if convention == DayCountConvention.THIRTY_E_360_ISDA:
        return _thirty_e_360_isda(d1, d2, is_termination=is_termination)
    if convention == DayCountConvention.ACT_ACT_ISDA:
        return _act_act_isda(d1, d2)
    if convention == DayCountConvention.ACT_ACT_ICMA:
        r_start = ref_start or d1
        r_end = ref_end or d2
        return _act_act_icma(
            d1, d2, ref_start=r_start, ref_end=r_end, frequency=frequency
        )

    raise ValueError(f"Unsupported DayCountConvention: {convention}")
