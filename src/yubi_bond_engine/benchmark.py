"""Deterministic latency percentile and throughput benchmark harness."""

from __future__ import annotations

import platform
import time
from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np

from yubi_bond_engine.batch import prepare_batch_portfolio, price_prepared_batch
from yubi_bond_engine.curves import ZeroCurve
from yubi_bond_engine.pricing import price_bond
from yubi_bond_engine.types import (
    AmortizationType,
    BondTermSheet,
    CouponType,
    DayCountConvention,
)


@dataclass(frozen=True)
class BenchmarkReport:
    environment: str
    scalar_count: int
    scalar_p50_us: float
    scalar_p95_us: float
    scalar_p99_us: float
    scalar_throughput_per_sec: float
    batch_count: int
    batch_prepare_ms: float
    batch_solve_ms: float
    batch_total_ms: float
    batch_solve_throughput_per_sec: float
    batch_end_to_end_throughput_per_sec: float
    speedup_vs_scalar: float


def _build_synthetic_curve(val_date: date) -> ZeroCurve:
    return ZeroCurve(
        reference_date=val_date,
        tenors_years=[0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 30.0],
        zero_rates=[0.064, 0.065, 0.0665, 0.068, 0.0695, 0.071, 0.0722, 0.0735, 0.0748, 0.0755],
    )


def _generate_synthetic_bonds(count: int, val_date: date, seed: int = 42) -> list[BondTermSheet]:
    rng = np.random.default_rng(seed)
    day_counts = [
        DayCountConvention.ACT_ACT_ICMA,
        DayCountConvention.THIRTY_360_US,
        DayCountConvention.ACT_365F,
        DayCountConvention.ACT_360,
    ]
    freqs = [1, 2, 4]
    amorts = [AmortizationType.BULLET, AmortizationType.LINEAR]

    bonds: list[BondTermSheet] = []
    for i in range(count):
        tenor_years = int(rng.integers(2, 16))
        issue_offset = int(rng.integers(30, 730))
        issue_d = val_date - timedelta(days=issue_offset)
        mat_d = date(issue_d.year + tenor_years, issue_d.month, min(issue_d.day, 28))
        if mat_d <= val_date + timedelta(days=30):
            mat_d = val_date + timedelta(days=365 * 3)
        dc = day_counts[i % len(day_counts)]
        freq = freqs[i % len(freqs)]
        amort = amorts[0] if i % 4 != 0 else amorts[1]
        cpn = float(round(rng.uniform(0.055, 0.115), 4))
        spread = float(round(rng.uniform(25.0, 320.0), 1))
        bonds.append(
            BondTermSheet(
                bond_id=f"SYNTH-{i:05d}",
                issue_date=issue_d,
                maturity_date=mat_d,
                coupon_type=CouponType.FIXED,
                coupon_rate=cpn,
                frequency=freq,
                day_count=dc,
                amortization_type=amort,
                credit_spread_bps=spread,
            )
        )
    return bonds


def run_benchmark(batch_count: int = 10000, scalar_count: int = 200) -> BenchmarkReport:
    val_date = date(2026, 6, 15)
    curve = _build_synthetic_curve(val_date)
    bonds = _generate_synthetic_bonds(max(batch_count, scalar_count), val_date)

    # Warm-up
    _ = price_bond(bonds[0], curve, compute_key_rates=False)

    # Scalar benchmark (no key-rate finite-diff overhead so comparison with batch is apples-to-apples)
    scalar_latencies_us: list[float] = []
    t_scalar_start = time.perf_counter()
    for b in bonds[:scalar_count]:
        t0 = time.perf_counter()
        _ = price_bond(b, curve, compute_key_rates=False)
        scalar_latencies_us.append((time.perf_counter() - t0) * 1e6)
    scalar_total_s = time.perf_counter() - t_scalar_start

    arr_us = np.asarray(scalar_latencies_us, dtype=np.float64)
    p50 = float(np.percentile(arr_us, 50))
    p95 = float(np.percentile(arr_us, 95))
    p99 = float(np.percentile(arr_us, 99))
    scalar_tps = scalar_count / max(scalar_total_s, 1e-9)

    # Vectorized batch benchmark
    batch_bonds = bonds[:batch_count]
    t0 = time.perf_counter()
    prepared = prepare_batch_portfolio(batch_bonds, curve)
    t1 = time.perf_counter()
    _ = price_prepared_batch(prepared, curve)
    t2 = time.perf_counter()

    prep_ms = (t1 - t0) * 1e3
    solve_ms = (t2 - t1) * 1e3
    total_ms = (t2 - t0) * 1e3
    solve_tps = batch_count / max((t2 - t1), 1e-9)
    e2e_tps = batch_count / max((t2 - t0), 1e-9)

    return BenchmarkReport(
        environment=f"Python {platform.python_version()} | NumPy {np.__version__} | {platform.system()}",
        scalar_count=scalar_count,
        scalar_p50_us=p50,
        scalar_p95_us=p95,
        scalar_p99_us=p99,
        scalar_throughput_per_sec=scalar_tps,
        batch_count=batch_count,
        batch_prepare_ms=prep_ms,
        batch_solve_ms=solve_ms,
        batch_total_ms=total_ms,
        batch_solve_throughput_per_sec=solve_tps,
        batch_end_to_end_throughput_per_sec=e2e_tps,
        speedup_vs_scalar=e2e_tps / max(scalar_tps, 1e-9),
    )
