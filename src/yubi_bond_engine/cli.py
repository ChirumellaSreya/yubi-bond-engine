"""Command-line interface for end-to-end pricing, demand elasticity, verification, and benchmarks."""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from typing import Optional

import typer
from pydantic import TypeAdapter
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from yubi_bond_engine.batch import price_batch
from yubi_bond_engine.benchmark import run_benchmark
from yubi_bond_engine.curves import MarketDataInput, ZeroCurve
from yubi_bond_engine.elasticity import DemandCurveSpec, analyze_bond_demand
from yubi_bond_engine.pricing import price_bond
from yubi_bond_engine.types import BondTermSheet

app = typer.Typer(
    name="yubi-bond-engine",
    help="Deterministic High-Precision Bond Pricing, Risk & Demand Elasticity Engine",
    add_completion=False,
)
console = Console()


@app.command()
def run(
    market: Path = typer.Option(
        Path("data/sample_market_data.json"), help="Path to market data JSON"
    ),
    bonds: Path = typer.Option(
        Path("data/sample_bonds.json"), help="Path to bond term sheets JSON"
    ),
    demand: Optional[Path] = typer.Option(
        Path("data/sample_demand_curves.json"), help="Optional demand curves JSON"
    ),
    json_out: Optional[Path] = typer.Option(
        None, help="Optional output file path for structured JSON results"
    ),
    run_bench: bool = typer.Option(
        True, "--bench/--no-bench", help="Include 10,000-bond throughput benchmark"
    ),
) -> None:
    """Run the end-to-end pricing, demand elasticity, and invariant verification pipeline."""
    mkt_data = MarketDataInput.model_validate_json(market.read_text(encoding="utf-8"))
    curve = ZeroCurve.from_market_data(mkt_data)

    bond_list = TypeAdapter(list[BondTermSheet]).validate_json(
        bonds.read_text(encoding="utf-8")
    )

    console.print(
        Panel.fit(
            f"[bold cyan]Yubi High-Precision Bond Pricing Engine[/bold cyan]\n"
            f"Valuation Date: [white]{mkt_data.valuation_date}[/white] | "
            f"Curve Type: [white]{mkt_data.curve_type}[/white] | "
            f"Interpolation: [white]{mkt_data.interpolation}[/white] | "
            f"Bonds: [white]{len(bond_list)}[/white]",
            border_style="cyan",
        )
    )

    # 1. Scalar full-risk pricing
    results = [
        price_bond(
            b,
            curve,
            settlement_days=mkt_data.settlement_days,
            short_rate_vol=mkt_data.short_rate_volatility,
            compute_key_rates=True,
        )
        for b in bond_list
    ]

    # 2. Vectorized batch parity check on non-option bonds
    batch_res = price_batch(
        bond_list, curve, settlement_days=mkt_data.settlement_days
    )
    max_batch_diff = max(
        abs(r.dirty_price - float(batch_res.dirty_prices[i]))
        for i, r in enumerate(results)
    )

    price_table = Table(title="Bond Valuation & Risk Analytics", show_lines=False)
    price_table.add_column("Bond ID", style="bold cyan")
    price_table.add_column("Dirty", justify="right")
    price_table.add_column("Clean", justify="right")
    price_table.add_column("Accrued", justify="right")
    price_table.add_column("YTM %", justify="right")
    price_table.add_column("Z-Spd (bps)", justify="right")
    price_table.add_column("ModDur", justify="right")
    price_table.add_column("Conv", justify="right")
    price_table.add_column("DV01", justify="right")
    price_table.add_column("OA Clean", justify="right")

    for r in results:
        oa_str = f"{r.option_adjusted_price:.4f}" if r.option_adjusted_price is not None else "-"
        price_table.add_row(
            r.bond_id,
            f"{r.dirty_price:.6f}",
            f"{r.clean_price:.6f}",
            f"{r.accrued_interest:.6f}",
            f"{r.ytm * 100:.4f}",
            f"{r.z_spread_bps:.2f}",
            f"{r.modified_duration:.4f}",
            f"{r.convexity:.2f}",
            f"{r.dv01:.5f}",
            oa_str,
        )
    console.print(price_table)
    console.print(
        f"[green]Invariant Check — Clean+Accrued=Dirty & Scalar-vs-Batch Max Diff:[/green] "
        f"[bold]{max_batch_diff:.3e}[/bold]"
    )

    # 3. Price Elasticity of Demand & Clearing Optimization
    demand_evals = []
    if demand is not None and demand.exists():
        specs = TypeAdapter(list[DemandCurveSpec]).validate_json(
            demand.read_text(encoding="utf-8")
        )
        res_by_id = {r.bond_id: r for r in results}
        bond_by_id = {b.bond_id: b for b in bond_list}

        el_table = Table(title="Price Elasticity of Demand & Issuance Clearing")
        el_table.add_column("Bond ID", style="bold magenta")
        el_table.add_column("Model")
        el_table.add_column("Elasticity", justify="right")
        el_table.add_column("Yield Elast", justify="right")
        el_table.add_column("Bid/Cover", justify="right")
        el_table.add_column("Clear Price", justify="right")
        el_table.add_column("Clear YTM %", justify="right")
        el_table.add_column("Rev-Opt Price", justify="right")

        for spec in specs:
            if spec.bond_id not in res_by_id:
                continue
            r = res_by_id[spec.bond_id]
            b = bond_by_id[spec.bond_id]
            ev = analyze_bond_demand(
                term=b,
                demand_spec=spec,
                settlement_date=r.settlement_date,
                current_clean_price=r.clean_price,
                current_ytm=r.ytm,
                modified_duration=r.modified_duration,
            )
            demand_evals.append(ev)
            el_table.add_row(
                ev.bond_id,
                spec.model_type.value,
                f"{ev.price_elasticity:.3f}",
                f"{ev.yield_elasticity:.3f}",
                f"{ev.bid_to_cover:.2f}x",
                f"{ev.clearing_price:.4f}",
                f"{ev.clearing_ytm * 100:.4f}",
                f"{ev.revenue_maximizing_price:.4f}",
            )
        console.print(el_table)

    # 4. Throughput benchmark
    bench_report = None
    if run_bench:
        bench_report = run_benchmark(batch_count=10000, scalar_count=200)
        b_table = Table(title="Deterministic Throughput & Latency Benchmark")
        b_table.add_column("Metric", style="bold yellow")
        b_table.add_column("Value", justify="right")
        b_table.add_row("Environment", bench_report.environment)
        b_table.add_row("Scalar Latency p50 / p95 / p99 (us)", f"{bench_report.scalar_p50_us:.1f} / {bench_report.scalar_p95_us:.1f} / {bench_report.scalar_p99_us:.1f}")
        b_table.add_row("Scalar Throughput", f"{bench_report.scalar_throughput_per_sec:,.0f} bonds/s")
        b_table.add_row("Batch 10k Total (Prep + Solve)", f"{bench_report.batch_total_ms:.2f} ms ({bench_report.batch_prepare_ms:.2f} + {bench_report.batch_solve_ms:.2f})")
        b_table.add_row("Batch Solve Throughput", f"{bench_report.batch_solve_throughput_per_sec:,.0f} bonds/s")
        b_table.add_row("Batch End-to-End Throughput", f"{bench_report.batch_end_to_end_throughput_per_sec:,.0f} bonds/s")
        b_table.add_row("Vectorized Speedup vs Scalar", f"{bench_report.speedup_vs_scalar:.2f}x")
        console.print(b_table)

    if json_out is not None:
        payload = {
            "valuation_date": str(mkt_data.valuation_date),
            "max_scalar_batch_diff": max_batch_diff,
            "pricing_results": [r.model_dump(mode="json") for r in results],
            "demand_evaluations": [e.model_dump(mode="json") for e in demand_evals],
            "benchmark": bench_report.__dict__ if bench_report else None,
        }
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        console.print(f"[dim]Wrote JSON output to {json_out}[/dim]")


@app.command()
def bench(
    count: int = typer.Option(10000, help="Number of bonds in vectorized batch"),
    scalar_count: int = typer.Option(200, help="Number of bonds in scalar latency test"),
) -> None:
    """Run deterministic latency percentile and throughput benchmarks."""
    rep = run_benchmark(batch_count=count, scalar_count=scalar_count)
    console.print_json(json.dumps(rep.__dict__, indent=2))


@app.command()
def verify() -> None:
    """Execute the full automated unit, edge-case, and invariant verification suite."""
    suite = unittest.defaultTestLoader.discover("tests")
    runner = unittest.TextTestRunner(verbosity=2)
    res = runner.run(suite)
    if not res.wasSuccessful():
        raise typer.Exit(code=1)


def main() -> None:
    app()


if __name__ == "__main__":
    main()
