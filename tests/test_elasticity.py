"""Invariant and optimality tests for price elasticity of demand."""

from datetime import date
import unittest

import numpy as np

from yubi_bond_engine.elasticity import (
    DemandCurve,
    DemandCurveSpec,
    ElasticityModelType,
    OrderBookLevel,
    analyze_bond_demand,
)
from yubi_bond_engine.types import BondTermSheet


class TestPriceElasticityOfDemand(unittest.TestCase):
    def test_law_of_demand_monotonicity_all_models(self) -> None:
        specs = [
            DemandCurveSpec(
                bond_id="ISO",
                model_type=ElasticityModelType.ISOELASTIC,
                target_issue_size=1000.0,
                base_quantity=1200.0,
                reference_price=100.0,
                elasticity=-2.5,
            ),
            DemandCurveSpec(
                bond_id="LOG",
                model_type=ElasticityModelType.LOGISTIC,
                target_issue_size=1000.0,
                max_quantity=2500.0,
                midpoint_price=100.0,
                steepness=0.4,
            ),
            DemandCurveSpec(
                bond_id="OB",
                model_type=ElasticityModelType.ORDER_BOOK,
                target_issue_size=800.0,
                order_book=[
                    OrderBookLevel(clean_price=103.0, incremental_quantity=300.0),
                    OrderBookLevel(clean_price=101.0, incremental_quantity=400.0),
                    OrderBookLevel(clean_price=99.0, incremental_quantity=500.0),
                    OrderBookLevel(clean_price=96.0, incremental_quantity=700.0),
                ],
            ),
        ]
        prices = np.linspace(85.0, 115.0, 31)
        for spec in specs:
            dc = DemandCurve(spec)
            qs = [dc.quantity(float(p)) for p in prices]
            for i in range(len(qs) - 1):
                self.assertGreaterEqual(qs[i], qs[i + 1])

    def test_isoelastic_constant_point_and_arc_elasticity(self) -> None:
        dc = DemandCurve(
            DemandCurveSpec(
                bond_id="ISO-EXACT",
                model_type=ElasticityModelType.ISOELASTIC,
                target_issue_size=500.0,
                base_quantity=1000.0,
                reference_price=100.0,
                elasticity=-2.75,
            )
        )
        for p in (82.0, 95.5, 100.0, 108.0):
            self.assertAlmostEqual(dc.price_elasticity(p), -2.75, places=12)
        arc = dc.arc_elasticity(99.9, 100.1)
        self.assertAlmostEqual(arc, -2.75, places=4)

    def test_logistic_revenue_maximization_unit_elasticity_kkt(self) -> None:
        """At an interior proceeds maximum, price elasticity == -1.0 and MR == 0."""
        spec = DemandCurveSpec(
            bond_id="LOG-KKT",
            model_type=ElasticityModelType.LOGISTIC,
            target_issue_size=1000.0,
            min_price=60.0,
            max_price=140.0,
            max_quantity=4000.0,
            midpoint_price=102.0,
            steepness=0.25,
        )
        dc = DemandCurve(spec)
        opt_p, max_rev = dc.optimize_issuer_proceeds()
        self.assertGreater(opt_p, 60.0)
        self.assertLess(opt_p, 140.0)
        self.assertAlmostEqual(dc.price_elasticity(opt_p), -1.0, places=5)
        self.assertAlmostEqual(dc.marginal_revenue(opt_p), 0.0, places=3)
        # Verify neighbor proceeds are strictly <= max_rev
        for delta in (-1.0, -0.1, 0.1, 1.0):
            p_n = opt_p + delta
            rev_n = (p_n / 100.0) * dc.quantity(p_n)
            self.assertLessEqual(rev_n, max_rev + 1e-9)

    def test_clearing_price_and_integrated_bond_elasticity(self) -> None:
        term = BondTermSheet(
            bond_id="CLEAR-BOND",
            issue_date=date(2026, 6, 15),
            maturity_date=date(2031, 6, 15),
            coupon_rate=0.08,
            frequency=2,
        )
        spec = DemandCurveSpec(
            bond_id="CLEAR-BOND",
            model_type=ElasticityModelType.LOGISTIC,
            target_issue_size=1200.0,
            max_quantity=3000.0,
            midpoint_price=100.5,
            steepness=0.5,
        )
        ev = analyze_bond_demand(
            term=term,
            demand_spec=spec,
            settlement_date=date(2026, 6, 15),
            current_clean_price=100.0,
            current_ytm=0.08,
            modified_duration=4.05,
        )
        dc = DemandCurve(spec)
        self.assertGreaterEqual(dc.quantity(ev.clearing_price), spec.target_issue_size - 1e-7)
        # Higher yield attracts more demand -> positive yield elasticity
        self.assertGreater(ev.yield_elasticity, 0.0)
        self.assertLess(ev.price_elasticity, 0.0)


if __name__ == "__main__":
    unittest.main()
