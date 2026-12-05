"""Adversarial stress tests, extreme market regimes, and invalid input boundary checks."""

from datetime import date
import unittest

from pydantic import ValidationError

from yubi_bond_engine.curves import ZeroCurve
from yubi_bond_engine.pricing import price_bond, price_bond_from_yield, solve_ytm
from yubi_bond_engine.schedule import generate_schedule
from yubi_bond_engine.types import (
    BondTermSheet,
    CompoundingConvention,
    CouponType,
    DayCountConvention,
)


class TestAdversarialAndEdgeCases(unittest.TestCase):
    def test_negative_yield_environment(self) -> None:
        val_date = date(2026, 6, 15)
        neg_curve = ZeroCurve(
            reference_date=val_date,
            tenors_years=[0.5, 2.0, 5.0, 10.0],
            zero_rates=[-0.008, -0.006, -0.003, 0.001],
        )
        term = BondTermSheet(
            bond_id="NEG-YIELD-BOND",
            issue_date=date(2025, 6, 15),
            maturity_date=date(2031, 6, 15),
            coupon_rate=0.015,
            frequency=1,
            compounding=CompoundingConvention.ANNUAL,
        )
        res = price_bond(term, neg_curve, compute_key_rates=False)
        self.assertGreater(res.clean_price, 100.0)
        self.assertLess(res.ytm, 0.0)
        dirty_rt, *_ = price_bond_from_yield(term, res.ytm, res.settlement_date)
        self.assertAlmostEqual(dirty_rt, res.dirty_price, places=10)

    def test_ultra_long_50y_zero_and_distressed_yield(self) -> None:
        term = BondTermSheet(
            bond_id="ZERO-50Y",
            issue_date=date(2026, 6, 15),
            maturity_date=date(2076, 6, 15),
            coupon_type=CouponType.ZERO_COUPON,
            coupon_rate=0.0,
            frequency=0,
            day_count=DayCountConvention.ACT_365F,
            compounding=CompoundingConvention.ANNUAL,
        )
        dirty, clean, accrued, mac, mod, conv = price_bond_from_yield(
            term, ytm=0.42, settlement_date=date(2026, 6, 15)
        )
        self.assertGreater(dirty, 0.0)
        self.assertAlmostEqual(accrued, 0.0, places=12)
        self.assertAlmostEqual(dirty, clean, places=12)
        sched = generate_schedule(term)
        from yubi_bond_engine.pricing import extract_future_cashflows

        cfs, times, _ = extract_future_cashflows(term, sched, date(2026, 6, 15))
        y_rt = solve_ytm(cfs, times, dirty, CompoundingConvention.ANNUAL, initial_guess=0.05)
        self.assertAlmostEqual(y_rt, 0.42, places=10)

    def test_one_day_to_maturity_bond(self) -> None:
        val_date = date(2026, 6, 15)
        curve = ZeroCurve(
            reference_date=val_date,
            tenors_years=[0.1, 1.0],
            zero_rates=[0.065, 0.068],
        )
        term = BondTermSheet(
            bond_id="ONE-DAY-MAT",
            issue_date=date(2025, 6, 17),
            maturity_date=date(2026, 6, 17),
            coupon_rate=0.07,
            frequency=2,
            day_count=DayCountConvention.ACT_365F,
        )
        res = price_bond(term, curve, settlement_date=date(2026, 6, 16), compute_key_rates=False)
        self.assertGreater(res.dirty_price, 100.0)
        self.assertGreater(res.ytm, 0.0)

    def test_post_maturity_settlement_returns_zero_gracefully(self) -> None:
        val_date = date(2026, 6, 15)
        curve = ZeroCurve(
            reference_date=val_date,
            tenors_years=[0.5, 5.0],
            zero_rates=[0.065, 0.070],
        )
        term = BondTermSheet(
            bond_id="MATURED",
            issue_date=date(2020, 6, 15),
            maturity_date=date(2026, 6, 15),
            coupon_rate=0.08,
            frequency=2,
        )
        res = price_bond(term, curve, settlement_date=date(2026, 6, 16), compute_key_rates=False)
        self.assertEqual(res.dirty_price, 0.0)
        self.assertEqual(res.clean_price, 0.0)

    def test_invalid_term_sheet_rejected(self) -> None:
        with self.assertRaises(ValidationError):
            BondTermSheet(
                bond_id="BAD-DATES",
                issue_date=date(2026, 6, 15),
                maturity_date=date(2026, 6, 15),
                coupon_rate=0.07,
            )
        with self.assertRaises(ValidationError):
            BondTermSheet(
                bond_id="BAD-ZERO",
                issue_date=date(2026, 6, 15),
                maturity_date=date(2030, 6, 15),
                coupon_type=CouponType.ZERO_COUPON,
                coupon_rate=0.05,
                frequency=0,
            )
        with self.assertRaises(ValidationError):
            BondTermSheet(
                bond_id="BAD-CAP-FLOOR",
                issue_date=date(2026, 6, 15),
                maturity_date=date(2030, 6, 15),
                coupon_type=CouponType.FLOATING,
                floating_floor=0.09,
                floating_cap=0.05,
            )


if __name__ == "__main__":
    unittest.main()
