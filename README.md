# Yubi High-Precision Bond Pricing Engine

Deterministic, high-throughput fixed-income pricing, risk analytics, and primary issuance price-elasticity engine engineered for **Problem Statement 1: High-Precision Bond Pricing Engine**.

## Quick Start — One-Command Execution

Run end-to-end valuation, demand elasticity clearing optimization, invariant verification, and the 10,000-bond throughput benchmark in under 10 seconds:

### Docker (Fully Reproducible Pinned Environment)
```bash
docker build -t yubi-bond-engine:latest . && docker run --rm yubi-bond-engine:latest
```

### Make (Linux / macOS)
```bash
make run
```

### Direct Python (Windows PowerShell / Cross-Platform)
```powershell
$env:PYTHONPATH="src"; python -m yubi_bond_engine run --market data/sample_market_data.json --bonds data/sample_bonds.json --demand data/sample_demand_curves.json
```

### Automated Verification & Invariant Suite
```bash
make test
# or: PYTHONPATH=src python -m unittest discover -s tests -v
```

### Throughput Benchmark Only
```bash
make bench
```

---

## Architectural Execution Flow

```text
[Market Data JSON] ──▶ ZeroCurve (Par Bootstrapping + Joint PCHIP Refinement)
                              │
[Bond Term Sheets] ──▶ FinancialCalendar + DayCount + CashFlowSchedule
                              │
              ┌───────────────┴───────────────┐
              ▼                               ▼
   Scalar Pricing Kernel           Vectorized Batch Kernel
   (Halley + Brent YTM,            (Contiguous 2D float64 Tensors,
    Z/G-Spread, Key-Rate DV01,      Vectorized Halley YTM & Risk)
    BDT Short-Rate Lattice OAS)
              │                               │
              └───────────────┬───────────────┘
                              ▼
             Price Elasticity of Demand Engine
             (Isoelastic, Logistic, Order-Book Clearing & Proceeds Opt.)
                              │
                              ▼
             Invariant Assertions + Rich/JSON Output
```

## Repository Layout

```text
.
├── README.md                  # Execution flow, architecture, and run commands
├── SUBMISSION.md              # Technical report (<= 800 words)
├── Dockerfile                 # Pinned Python 3.13.5 container definition
├── Makefile                   # One-command run, test, bench, and docker targets
├── pyproject.toml             # Pinned package metadata & dependencies
├── requirements.lock          # Exact locked dependency versions
├── data/                      # Sample market curve, 7 bond term sheets, demand curves
├── src/yubi_bond_engine/
│   ├── types.py               # Validated domain types & compact slotted cash-flow records
│   ├── calendar.py            # INDIA_FIMMDA, US_SIFMA, TARGET2, WEEKEND_ONLY + BDC/EOM
│   ├── daycount.py            # ACT/360, ACT/365F/L, 30/360_US, 30E/360(_ISDA), ACT/ACT_ISDA/ICMA
│   ├── schedule.py            # Stubs, step-up, capped/floored floaters, linear/annuity amortization
│   ├── curves.py              # ZeroCurve, par bootstrapping, key-rate tent shocks
│   ├── pricing.py             # Deterministic PV, Halley+Brent YTM, Z-spread, BDT OAS lattice
│   ├── batch.py               # Vectorized NumPy tensor pricing kernel
│   ├── elasticity.py          # Isoelastic, logistic & order-book clearing + proceeds optimization
│   ├── benchmark.py           # Latency percentiles (p50/p95/p99) & throughput harness
│   └── cli.py                 # Typer + Rich CLI entrypoint
└── tests/
    ├── test_daycount.py       # Day-count reference values & partition-of-unity invariants
    ├── test_schedule.py       # Stubs, EOM rolling, principal conservation invariants
    ├── test_pricing.py        # 50-digit mpmath oracle parity, par-bond, Taylor DV01, OAS bounds
    ├── test_batch.py          # Scalar-vs-batch parity across 200 heterogeneous bonds
    ├── test_elasticity.py     # Law of demand, KKT unit-elasticity optimality, clearing bounds
    └── test_adversarial.py    # Negative yields, 50Y zero, 1-day maturity, malformed inputs
```
