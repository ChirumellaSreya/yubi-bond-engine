"""Parity and determinism tests for the vectorized batch pricing kernel."""

from datetime import date, timedelta
import unittest

import numpy as np

from yubi_bond_engine.batch import price_batch
from yubi_bond_engine.curves import ZeroCurve
from yubi_bond_engine.pricing import price_bond
from yubi_bond_engine.types import (
    AmortizationType,
    BondTermSheet,
    CompoundingConvention,
    CouponType,
    DayCountConvention,
)


class TestBatchParityAndDeterminism(unittest.TestCase):
    def test_scalar_vs_batch_parity_200_heterogeneous_bonds(self) -> None:
        val_date = date(2026, 6, 15)
        curve = ZeroCurve(
            reference_date=val_date,
            tenors_years=[0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0],
            zero_rates=[0.064, 0.065, 0.067, 0.069, 0.0715, 0.0738, 0.075],
        )

        rng = np.random.default_rng(12345)
        dcs = list(DayCountConvention)
        comps = [
            CompoundingConvention.ANNUAL,
            CompoundingConvention.SEMI_ANNUAL,
            CompoundingConvention.QUARTERLY,
            CompoundingConvention.CONTINUOUS,
        ]
        freqs = [1, 2, 4]
        bonds: list[BondTermSheet] = []
        for i in range(200):
            issue_d = val_date - timedelta(days=int(rng.integers(30, 600)))
            mat_d = date(issue_d.year + int(rng.integers(2, 15)), issue_d.month, min(issue_d.day, 28))
            is_zero = i % 15 == 0
            bonds.append(
                BondTermSheet(
                    bond_id=f"BATCH-{i:03d}",
                    issue_date=issue_d,
                    maturity_date=mat_d,
                    coupon_type=CouponType.ZERO_COUPON if is_zero else CouponType.FIXED,
                    coupon_rate=0.0 if is_zero else float(round(rng.uniform(0.05, 0.12), 4)),
                    frequency=0 if is_zero else freqs[i % len(freqs)],
                    day_count=dcs[i % len(dcs)],
                    compounding=comps[i % len(comps)],
                    amortization_type=(
                        AmortizationType.LINEAR if (i % 7 == 0 and not is_zero) else AmortizationType.BULLET
                    ),
                    credit_spread_bps=float(round(rng.uniform(0.0, 300.0), 1)),
                )
            )

        batch_out = price_batch(bonds, curve, settlement_days=1)
        for idx, b in enumerate(bonds):
            scalar_out = price_bond(b, curve, settlement_days=1, compute_key_rates=False)
            self.assertAlmostEqual(
                float(batch_out.dirty_prices[idx]), scalar_out.dirty_price, places=9
            )
            self.assertAlmostEqual(
                float(batch_out.clean_prices[idx]), scalar_out.clean_price, places=9
            )
            self.assertAlmostEqual(
                float(batch_out.ytms[idx]), scalar_out.ytm, places=10
            )
            self.assertAlmostEqual(
                float(batch_out.modified_durations[idx]), scalar_out.modified_duration, places=8
            )
            self.assertAlmostEqual(
                float(batch_out.convexities[idx]), scalar_out.convexity, places=7
            )
            self.assertAlmostEqual(
                float(batch_out.dv01s[idx]), scalar_out.dv01, places=9
            )

        # Bitwise deterministic repeatability
        batch_out_2 = price_batch(bonds, curve, settlement_days=1)
        self.assertTrue(np.array_equal(batch_out.dirty_prices, batch_out_2.dirty_prices))
        self.assertTrue(np.array_equal(batch_out.ytms, batch_out_2.ytms))


if __name__ == "__main__":
    unittest.main()
