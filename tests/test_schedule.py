"""Unit and invariant tests for cash-flow schedule generation."""

from datetime import date
import unittest

from yubi_bond_engine.curves import ZeroCurve
from yubi_bond_engine.schedule import generate_schedule
from yubi_bond_engine.types import (
    AmortizationType,
    BondTermSheet,
    CouponType,
    DayCountConvention,
    StepCouponRule,
    StubType,
)


class TestCashFlowSchedule(unittest.TestCase):
    def test_principal_conservation_invariant_all_amortization_types(self) -> None:
        base_kwargs = dict(
            issue_date=date(2025, 1, 15),
            maturity_date=date(2030, 1, 15),
            face_value=1000.0,
            coupon_type=CouponType.FIXED,
            coupon_rate=0.085,
            frequency=2,
            day_count=DayCountConvention.ACT_365F,
        )
        for amort in (
            AmortizationType.BULLET,
            AmortizationType.LINEAR,
            AmortizationType.ANNUITY,
        ):
            term = BondTermSheet(bond_id=f"AMORT-{amort.value}", amortization_type=amort, **base_kwargs)
            sched = generate_schedule(term)
            total_prin = sum(p.principal_amount for p in sched.periods)
            self.assertAlmostEqual(total_prin, 1000.0, places=10)
            self.assertEqual(sched.periods[-1].notional_after, 0.0)
            for i in range(len(sched.periods) - 1):
                self.assertAlmostEqual(
                    sched.periods[i].notional_after,
                    sched.periods[i + 1].notional_before,
                    places=10,
                )

    def test_annuity_level_total_payment_invariant(self) -> None:
        term = BondTermSheet(
            bond_id="ANNUITY-LEVEL",
            issue_date=date(2025, 6, 15),
            maturity_date=date(2029, 6, 15),
            face_value=100.0,
            coupon_rate=0.08,
            frequency=2,
            day_count=DayCountConvention.THIRTY_360_US,
            amortization_type=AmortizationType.ANNUITY,
        )
        sched = generate_schedule(term)
        totals = [p.total_cashflow for p in sched.periods]
        for t in totals:
            self.assertAlmostEqual(t, totals[0], places=9)

    def test_short_and_long_front_stubs(self) -> None:
        short_term = BondTermSheet(
            bond_id="SHORT-FRONT",
            issue_date=date(2026, 4, 1),
            maturity_date=date(2029, 8, 15),
            coupon_rate=0.08,
            frequency=2,
            stub_type=StubType.SHORT_FRONT,
        )
        sched_short = generate_schedule(short_term)
        self.assertTrue(sched_short.periods[0].is_stub)
        self.assertEqual(sched_short.periods[0].unadjusted_end, date(2026, 8, 15))

        long_term = BondTermSheet(
            bond_id="LONG-FRONT",
            issue_date=date(2026, 4, 1),
            maturity_date=date(2029, 8, 15),
            coupon_rate=0.08,
            frequency=2,
            stub_type=StubType.LONG_FRONT,
        )
        sched_long = generate_schedule(long_term)
        self.assertTrue(sched_long.periods[0].is_stub)
        self.assertEqual(sched_long.periods[0].unadjusted_end, date(2027, 2, 15))

    def test_step_up_and_floating_caps_floors(self) -> None:
        step_bond = BondTermSheet(
            bond_id="STEP-1",
            issue_date=date(2025, 1, 15),
            maturity_date=date(2028, 1, 15),
            coupon_type=CouponType.STEP_UP,
            coupon_rate=0.07,
            frequency=1,
            step_schedule=[
                StepCouponRule(effective_date=date(2026, 1, 15), rate=0.08),
                StepCouponRule(effective_date=date(2027, 1, 15), rate=0.095),
            ],
        )
        sched_s = generate_schedule(step_bond)
        self.assertEqual([p.coupon_rate for p in sched_s.periods], [0.07, 0.08, 0.095])

        curve = ZeroCurve(
            reference_date=date(2026, 1, 15),
            tenors_years=[0.5, 1.0, 3.0, 5.0],
            zero_rates=[0.06, 0.065, 0.075, 0.08],
        )
        frn = BondTermSheet(
            bond_id="FRN-CLAMP",
            issue_date=date(2026, 1, 15),
            maturity_date=date(2029, 1, 15),
            coupon_type=CouponType.FLOATING,
            coupon_rate=0.06,
            frequency=4,
            day_count=DayCountConvention.ACT_360,
            floating_spread=0.03,
            floating_floor=0.075,
            floating_cap=0.095,
        )
        sched_f = generate_schedule(frn, forward_curve=curve)
        for p in sched_f.periods:
            self.assertGreaterEqual(p.coupon_rate, 0.075)
            self.assertLessEqual(p.coupon_rate, 0.095)


if __name__ == "__main__":
    unittest.main()
