"""Unit and invariant tests for day-count conventions."""

from datetime import date
import unittest

from yubi_bond_engine.daycount import year_fraction
from yubi_bond_engine.types import DayCountConvention


class TestDayCountConventions(unittest.TestCase):
    def test_known_reference_fractions(self) -> None:
        d1 = date(2024, 1, 15)
        d2 = date(2024, 7, 15)
        # 2024 is leap year: Jan(16) + Feb(29) + Mar(31) + Apr(30) + May(31) + Jun(30) + Jul(15) = 182 days
        self.assertAlmostEqual(
            year_fraction(d1, d2, DayCountConvention.ACT_360), 182.0 / 360.0, places=12
        )
        self.assertAlmostEqual(
            year_fraction(d1, d2, DayCountConvention.ACT_365F), 182.0 / 365.0, places=12
        )
        self.assertAlmostEqual(
            year_fraction(d1, d2, DayCountConvention.THIRTY_360_US), 0.5, places=12
        )
        self.assertAlmostEqual(
            year_fraction(d1, d2, DayCountConvention.THIRTY_E_360), 0.5, places=12
        )
        self.assertAlmostEqual(
            year_fraction(
                d1,
                d2,
                DayCountConvention.ACT_ACT_ICMA,
                ref_start=d1,
                ref_end=d2,
                frequency=2,
            ),
            0.5,
            places=12,
        )

    def test_partition_of_unity_invariant(self) -> None:
        """dcf(a, b) + dcf(b, c) == dcf(a, c) across leap-year boundary."""
        a = date(2023, 11, 10)
        b = date(2024, 2, 29)
        c = date(2025, 3, 15)
        for conv in (
            DayCountConvention.ACT_360,
            DayCountConvention.ACT_365F,
            DayCountConvention.ACT_ACT_ISDA,
            DayCountConvention.THIRTY_E_360,
        ):
            ab = year_fraction(a, b, conv)
            bc = year_fraction(b, c, conv)
            ac = year_fraction(a, c, conv)
            self.assertAlmostEqual(ab + bc, ac, places=12, msg=f"Failed for {conv}")

    def test_icma_long_stub_decomposition(self) -> None:
        """Long front stub (> 6M semi-annual) splits cleanly into notional periods."""
        ref_start = date(2025, 1, 15)
        ref_end = date(2025, 10, 15)  # 9 months = 1 full 6M + 3M sub-period
        dcf = year_fraction(
            ref_start,
            ref_end,
            DayCountConvention.ACT_ACT_ICMA,
            ref_start=ref_start,
            ref_end=ref_end,
            frequency=2,
        )
        # Should be strictly between 0.5 and 1.0 (~0.75)
        self.assertGreater(dcf, 0.70)
        self.assertLess(dcf, 0.80)

    def test_act_365l_leap_feb29(self) -> None:
        d1 = date(2024, 2, 1)
        d2 = date(2024, 3, 1)
        self.assertAlmostEqual(
            year_fraction(d1, d2, DayCountConvention.ACT_365L, frequency=1),
            29.0 / 366.0,
            places=12,
        )
        d3 = date(2025, 2, 1)
        d4 = date(2025, 3, 1)
        self.assertAlmostEqual(
            year_fraction(d3, d4, DayCountConvention.ACT_365L, frequency=1),
            28.0 / 365.0,
            places=12,
        )


if __name__ == "__main__":
    unittest.main()
