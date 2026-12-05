**Submission Header:** Problem 1 – High-Precision Bond Pricing Engine  
**Candidate Name:** Chirumella Sreya  
**Institution & Roll Identifier:** [College Name | Roll Number]  
**GitHub Repository Link:** https://github.com/ChirumellaSreya/yubi-bond-engine  
**Target Commit Hash:** [Run `git rev-parse HEAD` after final commit]

## 1. Problem Definition
Institutional debt platforms require a deterministic, audit-grade fixed-income pricing engine capable of handling heterogeneous term-sheet conventions, exact day-count fractions, irregular cash-flow schedules, embedded optionality, high-throughput portfolio re-valuation, and primary-issuance price elasticity of demand without numerical drift or non-reproducible state.

## 2. Solution Approach with Usecase
From an issuer or institutional desk perspective, the workflow executes in four deterministic stages:
1. **Market Data Ingestion:** Bootstraps par sovereign curves into continuously compounded zero curves with monotone PCHIP or log-linear discount-factor interpolation.
2. **Term-Sheet & Schedule Expansion:** Expands fixed, zero-coupon, step-up, capped/floored floating, and amortizing bonds across `INDIA_FIMMDA`, `US_SIFMA`, and `TARGET2` calendars with front/back short/long stubs.
3. **Valuation & Risk Analytics:** Computes Dirty/Clean/Accrued prices, YTM, Z/G-spreads, Macaulay/Modified/Effective Duration, Convexity, DV01, Key-Rate DV01s, and BDT lattice option-adjusted values.
4. **Issuance Clearing Optimization:** Evaluates institutional demand curves (`ISOELASTIC`, `LOGISTIC`, `ORDER_BOOK`) to compute price/yield elasticities, bid-to-cover ratios, target clearing prices, and proceeds-maximizing price points.

**Key Decision Trade-Off:** Combining a rich scalar path (for full key-rate ladders and BDT trees) with a pre-compiled 2D float64 tensor batch kernel (`batch.py`) preserves exact convention fidelity while eliminating Python loop overhead during portfolio risk runs.

## 3. User Interface Design
The engine exposes a zero-configuration Typer + Rich CLI (`python -m yubi_bond_engine run`) rendering structured valuation tables, demand clearing metrics, invariant checks, and benchmark telemetry, alongside `--json-out` for downstream automation.

## 4. System Architecture & Technical Approach
- **Calendars & Day-Counts (`calendar.py`, `daycount.py`):** Stateless cached holiday lookups, EOM-preserving month stepping, and eight conventions (`ACT/360`, `ACT/365F`, `ACT/365L`, `30/360_US`, `30E/360`, `30E/360_ISDA`, `ACT/ACT_ISDA`, and ICMA Rule 251 `ACT/ACT_ICMA` with notional sub-period splitting for long stubs).
- **Pricing Kernel (`pricing.py`):** YTM solved via cubic-convergent Halley's method with exact analytical $P, P', P''$ derivatives and guaranteed Brent (`brentq`) fallback to `1e-13` tolerance. Callable/puttable bonds use a calibrated Black-Derman-Toy short-rate binomial lattice.
- **Vectorized Batch Kernel (`batch.py`):** Compiles schedules into contiguous `(B, M_max)` float64 arrays (`cf_matrix`, `time_matrix`, `mask_matrix`) and executes vectorized Halley iterations across all bonds simultaneously.
- **Demand Elasticity (`elasticity.py`):** Computes point/arc price elasticity $\varepsilon_d = \frac{dQ}{dP}\frac{P}{Q}$, yield elasticity $\varepsilon_y = -\varepsilon_d D_{\text{mod}} y \frac{P_{\text{dirty}}}{P_{\text{clean}}}$, clearing price via Brent root-finding, and proceeds maxima via bounded optimization.

## 5. Invariants, Concurrency & Edge Conditions
All computation is pure, stateless, and bitwise deterministic (`np.array_equal` verified across repeated batch runs). Verified automated invariants (`tests/`) include:
- **Oracle Parity:** Dirty price, duration, and convexity match a 50-digit `mpmath` oracle within `< 1e-10`.
- **Scalar-vs-Batch Parity:** Max absolute dirty-price difference across sample bonds is `1.421e-14` (`< 1e-9` across 200 randomized heterogeneous bonds).
- **Financial Identities:** $\text{Clean} + \text{Accrued} = \text{Dirty}$, par-bond exactness ($y=c \implies P_{\text{clean}}=100$), principal conservation ($\sum \text{Principal}_i = \text{Face}$), Taylor 2nd-order DV01/convexity parity with $O(\Delta y^3)$ scaling, and $P_{\text{callable}} < P_{\text{straight}} < P_{\text{puttable}}$.
- **Edge & Adversarial Coverage:** Negative yields (`-0.8%`), 50-year zero-coupon bonds at 42% distressed yield, 1-day-to-maturity, post-maturity settlement, and strict Pydantic rejection of malformed term sheets.

## 6. Empirical Benchmarks & Performance Metrics
Measured on `Python 3.13.5 | NumPy 2.3.2 | Windows` (`10,000` synthetic multi-convention bonds, `200` scalar trials):
- **Scalar Latency:** `p50 = 2,243.1 µs`, `p95 = 4,169.7 µs`, `p99 = 5,311.2 µs` (`425 bonds/s`).
- **Batch 10k Total:** `5,619.64 ms` (`4,950.96 ms` schedule prep + `668.68 ms` vectorized solve).
- **Batch Solve Throughput:** `14,955 bonds/s` (`35.2×` over scalar solve; `1,779 bonds/s` end-to-end, `4.19×` speedup).
- **Test Suite:** `24/24` tests passing in `0.329 s`.

## 7. Trade-Off Analysis & Scalability Limits
Using Python + NumPy float64 instead of `decimal.Decimal` or C++ trades single-bond schedule construction speed (`~495 µs/bond`) for rapid maintainability and native vectorized SIMD execution in `solve`. At **10× scale (100,000 bonds)**, Python date-loop schedule generation becomes the dominant bottleneck (`~49.5 s`), whereas vectorized pricing remains `~6.7 s`. Remediation: cache immutable `PreparedBatchPortfolio` tensors across curve shocks (making 100k scenario re-valuations sub-7s) and offload schedule expansion to Cython/Rust or multiprocessing workers partitioned by bond ID.

## 8. AI Assistance Audit Log (Mandatory)
- **Tools Used:** Gemini coding assistant for architecture scaffolding, code generation, and test synthesis.
- **Detected Flaw & Fix:** Initial par-curve bootstrapping (`curves.py`) evaluated intermediate coupon discount factors with piecewise-linear `np.interp` while the resulting `ZeroCurve` used `MONOTONE_PCHIP`. Because PCHIP Hermite tangents at node $k$ depend on later nodes $k+1$, sequential bootstrapping produced a `2.92e-5` (0.29 bps) par-yield round-trip error caught by `test_par_curve_bootstrapping_roundtrip`. **Fix:** Added a multi-pass joint Gauss-Seidel refinement loop inside `bootstrap_from_par_yields` using the target `MONOTONE_PCHIP` interpolator directly, reducing par round-trip error below `1e-10`.
