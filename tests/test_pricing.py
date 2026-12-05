"""Exact mathematical invariant and 50-digit mpmath oracle parity tests for bond pricing."""

from datetime import date
import unittest

import mpmath as mp

from yubi_bond_engine.curves import MarketDataInput, CurvePoint, ZeroCurve
from yubi_bond_engine.pricing import (
    extract_future_cashflows,
    price_bond,
    price_bond_from_yield,
)
from yubi_bond_engine.schedule import generate_schedule
from yubi_bond_engine.types import (
    BondTermSheet,
    CompoundingConvention,
    DayCountConvention,
    EmbeddedOption,
    OptionType,
)


class TestPricingInvariants(unittest.TestCase):
    def setUp(self) -> None:
        self.val_date = date(2026, 6, 15)
        self.curve = ZeroCurve(
            reference_date=self.val_date,
            tenors_years=[0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0],
            zero_rates=[0.062, 0.064, 0.066, 0.068, 0.071, 0.074, 0.076],
        )

    def test_par_bond_invariant(self) -> None:
        """On a coupon date, y == coupon_rate implies clean_price == 100.0 exactly."""
        term = BondTermSheet(
            bond_id="PAR-BOND",
            issue_date=date(2026, 6, 15),
            maturity_date=date(2036, 6, 15),
            coupon_rate=0.075,
            frequency=2,
            day_count=DayCountConvention.ACT_ACT_ICMA,
            compounding=CompoundingConvention.SEMI_ANNUAL,
        )
        dirty, clean, accrued, *_ = price_bond_from_yield(
            term, ytm=0.075, settlement_date=date(2026, 6, 15)
        )
        self.assertAlmostEqual(accrued, 0.0, places=12)
        self.assertAlmostEqual(clean, 100.0, places=11)
        self.assertAlmostEqual(dirty, 100.0, places=11)

    def test_clean_plus_accrued_equals_dirty_and_ytm_roundtrip(self) -> None:
        term = BondTermSheet(
            bond_id="ROUNDTRIP-1",
            issue_date=date(2024, 3, 15),
            maturity_date=date(2034, 3, 15),
            coupon_rate=0.0815,
            frequency=2,
            day_count=DayCountConvention.ACT_ACT_ICMA,
            credit_spread_bps=95.0,
        )
        res = price_bond(term, self.curve)
        self.assertAlmostEqual(res.clean_price + res.accrued_interest, res.dirty_price, places=12)

        # Round-trip YTM -> Dirty Price
        dirty_rt, clean_rt, _, mac_rt, mod_rt, conv_rt = price_bond_from_yield(
            term, res.ytm, res.settlement_date
        )
        self.assertAlmostEqual(dirty_rt, res.dirty_price, places=10)
        self.assertAlmostEqual(clean_rt, res.clean_price, places=10)
        self.assertAlmostEqual(mac_rt, res.macaulay_duration, places=10)
        self.assertAlmostEqual(mod_rt, res.modified_duration, places=10)
        self.assertAlmostEqual(conv_rt, res.convexity, places=10)

    def test_50_digit_mpmath_oracle_parity(self) -> None:
        """Compare engine outputs against 50-digit arbitrary-precision mpmath oracle."""
        mp.mp.dps = 50
        term = BondTermSheet(
            bond_id="ORACLE-50D",
            issue_date=date(2023, 1, 10),
            maturity_date=date(2033, 1, 10),
            coupon_rate=0.084,
            frequency=2,
            day_count=DayCountConvention.ACT_ACT_ICMA,
            compounding=CompoundingConvention.SEMI_ANNUAL,
        )
        settle = date(2026, 6, 16)
        ytm_val = 0.07925
        dirty, clean, accrued, mac_dur, mod_dur, conv = price_bond_from_yield(
            term, ytm=ytm_val, settlement_date=settle
        )
        sched = generate_schedule(term)
        cfs, times, _ = extract_future_cashflows(term, sched, settle)

        # High-precision mpmath computation
        y_mp = mp.mpf(str(ytm_val))
        f_mp = mp.mpf(2)
        base_mp = 1 + y_mp / f_mp
        pv_mp = mp.mpf(0)
        mac_num_mp = mp.mpf(0)
        conv_num_mp = mp.mpf(0)
        for cf, t in zip(cfs, times):
            cf_mp = mp.mpf(repr(float(cf)))
            t_mp = mp.mpf(repr(float(t)))
            df_mp = base_mp ** (-f_mp * t_mp)
            pv_i = cf_mp * df_mp
            pv_mp += pv_i
            mac_num_mp += t_mp * pv_i
            conv_num_mp += pv_i * t_mp * (t_mp + 1 / f_mp)

        mac_mp = mac_num_mp / pv_mp
        mod_mp = mac_mp / base_mp
        conv_mp = (conv_num_mp / (base_mp ** 2)) / pv_mp

        self.assertLess(abs(dirty - float(pv_mp)), 1e-11)
        self.assertLess(abs(mac_dur - float(mac_mp)), 1e-11)
        self.assertLess(abs(mod_dur - float(mod_mp)), 1e-11)
        self.assertLess(abs(conv - float(conv_mp)), 1e-10)

    def test_price_yield_monotonicity_and_taylor_dv01_parity(self) -> None:
        term = BondTermSheet(
            bond_id="CONVEXITY-TEST",
            issue_date=date(2025, 6, 15),
            maturity_date=date(2035, 6, 15),
            coupon_rate=0.078,
            frequency=2,
            day_count=DayCountConvention.THIRTY_360_US,
        )
        settle = date(2026, 6, 16)
        y0 = 0.080
        dy = 0.0025  # +25 bps
        p0, _, _, _, mod_dur, conv = price_bond_from_yield(term, y0, settle)
        p_up, *_ = price_bond_from_yield(term, y0 + dy, settle)
        p_dn, *_ = price_bond_from_yield(term, y0 - dy, settle)

        # Strict monotonicity & positive convexity (Jensen's inequality)
        self.assertGreater(p_dn, p0)
        self.assertGreater(p0, p_up)
        self.assertLess(p0, 0.5 * (p_dn + p_up))

        # Second-order Taylor approximation parity at 10 bps and cubic error scaling
        dy_small = 0.0010  # 10 bps
        p_up_small, *_ = price_bond_from_yield(term, y0 + dy_small, settle)
        actual_dp_small = p_up_small - p0
        taylor_dp_small = p0 * (-mod_dur * dy_small + 0.5 * conv * (dy_small ** 2))
        self.assertLess(abs(actual_dp_small - taylor_dp_small), 1e-5)

        actual_dp = p_up - p0
        taylor_dp = p0 * (-mod_dur * dy + 0.5 * conv * (dy ** 2))
        self.assertLess(abs(actual_dp - taylor_dp), 2e-4)
        self.assertLess(abs(actual_dp_small - taylor_dp_small), abs(actual_dp - taylor_dp) / 8.0)

    def test_embedded_option_dominance_bounds(self) -> None:
        """Callable price <= Straight price <= Puttable price."""
        straight = BondTermSheet(
            bond_id="STRAIGHT",
            issue_date=date(2026, 6, 15),
            maturity_date=date(2034, 6, 15),
            coupon_rate=0.092,
            frequency=2,
            credit_spread_bps=120.0,
        )
        callable_bond = BondTermSheet(
            bond_id="CALLABLE",
            issue_date=date(2026, 6, 15),
            maturity_date=date(2034, 6, 15),
            coupon_rate=0.092,
            frequency=2,
            credit_spread_bps=120.0,
            embedded_options=[
                EmbeddedOption(
                    option_type=OptionType.CALL,
                    exercise_date=date(2029, 6, 15),
                    strike_price=100.0,
                )
            ],
        )
        puttable_bond = BondTermSheet(
            bond_id="PUTTABLE",
            issue_date=date(2026, 6, 15),
            maturity_date=date(2034, 6, 15),
            coupon_rate=0.092,
            frequency=2,
            credit_spread_bps=120.0,
            embedded_options=[
                EmbeddedOption(
                    option_type=OptionType.PUT,
                    exercise_date=date(2029, 6, 15),
                    strike_price=100.0,
                )
            ],
        )
        r_s = price_bond(straight, self.curve, compute_key_rates=False)
        r_c = price_bond(callable_bond, self.curve, compute_key_rates=False)
        r_p = price_bond(puttable_bond, self.curve, compute_key_rates=False)

        assert r_c.option_adjusted_price is not None
        assert r_p.option_adjusted_price is not None
        self.assertGreater(r_c.option_value, 0.0)
        self.assertLess(r_p.option_value, 0.0)
        self.assertLess(r_c.option_adjusted_price, r_s.clean_price)
        self.assertGreater(r_p.option_adjusted_price, r_s.clean_price)

    def test_par_curve_bootstrapping_roundtrip(self) -> None:
        mkt = MarketDataInput(
            valuation_date=self.val_date,
            curve_type="PAR",
            par_frequency=2,
            points=[
                CurvePoint(tenor_years=0.5, rate=0.065),
                CurvePoint(tenor_years=1.0, rate=0.067),
                CurvePoint(tenor_years=2.0, rate=0.069),
                CurvePoint(tenor_years=5.0, rate=0.072),
                CurvePoint(tenor_years=10.0, rate=0.074),
            ],
        )
        bootstrapped = ZeroCurve.from_market_data(mkt)
        for pt in mkt.points:
            implied_par = bootstrapped.par_yield_at(pt.tenor_years, frequency=2)
            self.assertAlmostEqual(implied_par, pt.rate, places=10)


if __name__ == "__main__":
    unittest.main()
