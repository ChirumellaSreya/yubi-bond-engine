"""Holiday calendars, business-day adjustments, and date-stepping arithmetic."""

from __future__ import annotations

import calendar as pycal
from datetime import date, timedelta
from functools import lru_cache

from yubi_bond_engine.types import BusinessDayConvention


def is_leap_year(year: int) -> bool:
    return pycal.isleap(year)


def days_in_month(year: int, month: int) -> int:
    return pycal.monthrange(year, month)[1]


def is_end_of_month(d: date) -> bool:
    return d.day == days_in_month(d.year, d.month)


def is_last_day_of_feb(d: date) -> bool:
    return d.month == 2 and d.day == days_in_month(d.year, 2)


def add_months(d: date, months: int, preserve_eom: bool = False) -> date:
    """Shift a date by `months` calendar months, optionally snapping to EOM."""
    total_months = (d.year * 12 + (d.month - 1)) + months
    target_year, zero_month = divmod(total_months, 12)
    target_month = zero_month + 1
    max_day = days_in_month(target_year, target_month)
    if preserve_eom and is_end_of_month(d):
        target_day = max_day
    else:
        target_day = min(d.day, max_day)
    return date(target_year, target_month, target_day)


def _easter_sunday(year: int) -> date:
    """Anonymous Gregorian Easter algorithm."""
    a = year % 19
    b = year // 100
    c = year % 100
    d = b // 4
    e = b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i = c // 4
    k = c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31
    day = ((h + l - 7 * m + 114) % 31) + 1
    return date(year, month, day)


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    first = date(year, month, 1)
    offset = (weekday - first.weekday()) % 7
    return first + timedelta(days=offset + 7 * (n - 1))


def _last_weekday(year: int, month: int, weekday: int) -> date:
    last = date(year, month, days_in_month(year, month))
    offset = (last.weekday() - weekday) % 7
    return last - timedelta(days=offset)


def _us_observed(d: date) -> date:
    if d.weekday() == 5:  # Saturday -> Friday
        return d - timedelta(days=1)
    if d.weekday() == 6:  # Sunday -> Monday
        return d + timedelta(days=1)
    return d


@lru_cache(maxsize=64)
def _year_holidays(calendar_name: str, year: int) -> frozenset[date]:
    name = calendar_name.upper()
    if name == "WEEKEND_ONLY":
        return frozenset()

    if name == "INDIA_FIMMDA":
        # Core fixed national/FIMMDA holidays + Good Friday + Christmas
        easter = _easter_sunday(year)
        holidays = {
            date(year, 1, 26),  # Republic Day
            date(year, 5, 1),   # Maharashtra Day
            date(year, 8, 15),  # Independence Day
            date(year, 10, 2),  # Gandhi Jayanti
            date(year, 12, 25), # Christmas
            easter - timedelta(days=2),  # Good Friday
        }
        return frozenset(holidays)

    if name == "US_SIFMA":
        easter = _easter_sunday(year)
        holidays = {
            _us_observed(date(year, 1, 1)),         # New Year's Day
            _nth_weekday(year, 1, 0, 3),            # MLK Day
            _nth_weekday(year, 2, 0, 3),            # Presidents' Day
            easter - timedelta(days=2),             # Good Friday
            _last_weekday(year, 5, 0),              # Memorial Day
            _us_observed(date(year, 6, 19)),        # Juneteenth
            _us_observed(date(year, 7, 4)),         # Independence Day
            _nth_weekday(year, 9, 0, 1),            # Labor Day
            _nth_weekday(year, 10, 0, 2),           # Columbus Day
            _us_observed(date(year, 11, 11)),       # Veterans Day
            _nth_weekday(year, 11, 3, 4),           # Thanksgiving
            _us_observed(date(year, 12, 25)),       # Christmas
        }
        return frozenset(holidays)

    if name == "TARGET2":
        easter = _easter_sunday(year)
        holidays = {
            date(year, 1, 1),
            easter - timedelta(days=2),  # Good Friday
            easter + timedelta(days=1),  # Easter Monday
            date(year, 5, 1),
            date(year, 12, 25),
            date(year, 12, 26),
        }
        return frozenset(holidays)

    raise ValueError(f"Unsupported holiday calendar: {calendar_name}")


class FinancialCalendar:
    """Stateless, cached business-day and settlement calendar."""

    def __init__(self, name: str = "INDIA_FIMMDA") -> None:
        self.name = name.upper()
        # Validate calendar name eagerly
        _year_holidays(self.name, 2026)

    def is_business_day(self, d: date) -> bool:
        if d.weekday() >= 5:  # Saturday or Sunday
            return False
        return d not in _year_holidays(self.name, d.year)

    def adjust(
        self, d: date, convention: BusinessDayConvention
    ) -> date:
        if convention == BusinessDayConvention.UNADJUSTED:
            return d

        if convention == BusinessDayConvention.FOLLOWING:
            cur = d
            while not self.is_business_day(cur):
                cur += timedelta(days=1)
            return cur

        if convention == BusinessDayConvention.MODIFIED_FOLLOWING:
            cur = d
            while not self.is_business_day(cur):
                cur += timedelta(days=1)
            if cur.month != d.month:
                cur = d
                while not self.is_business_day(cur):
                    cur -= timedelta(days=1)
            return cur

        if convention == BusinessDayConvention.PRECEDING:
            cur = d
            while not self.is_business_day(cur):
                cur -= timedelta(days=1)
            return cur

        if convention == BusinessDayConvention.MODIFIED_PRECEDING:
            cur = d
            while not self.is_business_day(cur):
                cur -= timedelta(days=1)
            if cur.month != d.month:
                cur = d
                while not self.is_business_day(cur):
                    cur += timedelta(days=1)
            return cur

        raise ValueError(f"Unsupported BusinessDayConvention: {convention}")

    def advance_business_days(self, d: date, offset: int) -> date:
        cur = d
        step = 1 if offset >= 0 else -1
        remaining = abs(offset)
        while remaining > 0:
            cur += timedelta(days=step)
            if self.is_business_day(cur):
                remaining -= 1
        return cur
