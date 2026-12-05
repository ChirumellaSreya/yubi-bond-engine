"""Market data yield curves, bootstrapping, and deterministic curve shocks."""

from __future__ import annotations

from datetime import date
from typing import Literal, Sequence

import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq

from yubi_bond_engine.daycount import year_fraction
from yubi_bond_engine.types import DayCountConvention


class CurvePoint(BaseModel):
    model_config = ConfigDict(frozen=True)

    tenor_years: float = Field(..., gt=0.0)
    rate: float = Field(..., ge=-0.10, le=1.0)


class MarketDataInput(BaseModel):
    model_config = ConfigDict(frozen=True)

    valuation_date: date
    settlement_days: int = Field(default=1, ge=0, le=10)
    calendar: str = Field(default="INDIA_FIMMDA")
    day_count: DayCountConvention = DayCountConvention.ACT_365F
    interpolation: Literal["MONOTONE_PCHIP", "LOG_LINEAR_DF", "LINEAR_ZERO"] = (
        "MONOTONE_PCHIP"
    )
    curve_type: Literal["ZERO", "PAR"] = "ZERO"
    par_frequency: int = Field(default=2, ge=1, le=12)
    short_rate_volatility: float = Field(default=0.012, ge=0.0, le=0.25)
    points: list[CurvePoint] = Field(..., min_length=2)


class ZeroCurve:
    """
    Deterministic continuously-compounded zero-rate yield curve.

    Supports monotone cubic PCHIP interpolation on zero rates, log-linear
    interpolation on discount factors, par-curve bootstrapping, and triangular
    key-rate shocks.
    """

    def __init__(
        self,
        reference_date: date,
        tenors_years: Sequence[float],
        zero_rates: Sequence[float],
        day_count: DayCountConvention = DayCountConvention.ACT_365F,
        interpolation: str = "MONOTONE_PCHIP",
    ) -> None:
        if len(tenors_years) != len(zero_rates) or len(tenors_years) < 2:
            raise ValueError("tenors_years and zero_rates must have equal length >= 2")

        t_arr = np.asarray(tenors_years, dtype=np.float64)
        r_arr = np.asarray(zero_rates, dtype=np.float64)
        if np.any(np.diff(t_arr) <= 0.0) or np.any(t_arr <= 0.0):
            raise ValueError("tenors_years must be strictly positive and strictly increasing")

        self.reference_date = reference_date
        self.tenors_years = t_arr
        self.zero_rates = r_arr
        self.day_count = day_count
        self.interpolation = interpolation
        self._neg_log_dfs = t_arr * r_arr

        if interpolation == "MONOTONE_PCHIP":
            self._pchip = PchipInterpolator(t_arr, r_arr, extrapolate=True)
        else:
            self._pchip = None

    @classmethod
    def from_market_data(cls, mkt: MarketDataInput) -> "ZeroCurve":
        sorted_pts = sorted(mkt.points, key=lambda p: p.tenor_years)
        tenors = [p.tenor_years for p in sorted_pts]
        rates = [p.rate for p in sorted_pts]
        if mkt.curve_type == "PAR":
            return cls.bootstrap_from_par_yields(
                reference_date=mkt.valuation_date,
                tenors_years=tenors,
                par_yields=rates,
                frequency=mkt.par_frequency,
                day_count=mkt.day_count,
                interpolation=mkt.interpolation,
            )
        return cls(
            reference_date=mkt.valuation_date,
            tenors_years=tenors,
            zero_rates=rates,
            day_count=mkt.day_count,
            interpolation=mkt.interpolation,
        )

    @classmethod
    def bootstrap_from_par_yields(
        cls,
        reference_date: date,
        tenors_years: Sequence[float],
        par_yields: Sequence[float],
        frequency: int = 2,
        day_count: DayCountConvention = DayCountConvention.ACT_365F,
        interpolation: str = "MONOTONE_PCHIP",
    ) -> "ZeroCurve":
        """
        Bootstrap continuously compounded zero rates from par bond yields.
        """
        t_arr = np.asarray(tenors_years, dtype=np.float64)
        y_arr = np.asarray(par_yields, dtype=np.float64)
        if len(t_arr) != len(y_arr) or len(t_arr) < 2:
            raise ValueError("Need at least 2 par curve nodes")

        known_t: list[float] = []
        known_z: list[float] = []
        dt = 1.0 / frequency

        for tenor, par_y in zip(t_arr, y_arr):
            if tenor <= dt + 1e-9:
                # Single-period instrument: (1 + par_y * tenor) * DF(tenor) = 1
                df = 1.0 / (1.0 + par_y * tenor)
                z = -np.log(df) / tenor
                known_t.append(float(tenor))
                known_z.append(float(z))
                continue

            # Build coupon dates up to tenor
            n_cpns = max(1, int(round(tenor * frequency)))
            cpn_times = np.linspace(dt, tenor, n_cpns)
            cpn_amt = par_y / frequency

            def _residual(z_candidate: float) -> float:
                cur_t = np.asarray(known_t + [float(tenor)], dtype=np.float64)
                cur_z = np.asarray(known_z + [z_candidate], dtype=np.float64)
                if len(cur_t) >= 2:
                    temp_curve = cls(
                        reference_date=reference_date,
                        tenors_years=cur_t,
                        zero_rates=cur_z,
                        day_count=day_count,
                        interpolation=interpolation,
                    )
                    dfs = temp_curve.discount_factors_t(cpn_times)
                else:
                    dfs = np.exp(-z_candidate * cpn_times)
                pv = float(np.sum(cpn_amt * dfs) + dfs[-1])
                return pv - 1.0

            z_sol = brentq(_residual, -0.10, 1.0, xtol=1e-13)
            known_t.append(float(tenor))
            known_z.append(float(z_sol))

        # For non-local spline interpolators (PCHIP), adding later nodes shifts
        # earlier Hermite slopes; refine all nodes jointly to < 1e-12 par error.
        if interpolation == "MONOTONE_PCHIP" and len(known_t) >= 3:
            for _ in range(8):
                max_err = 0.0
                for idx_k, (tenor, par_y) in enumerate(zip(t_arr, y_arr)):
                    if tenor <= dt + 1e-9:
                        continue
                    n_cpns = max(1, int(round(tenor * frequency)))
                    cpn_times = np.linspace(dt, tenor, n_cpns)
                    cpn_amt = par_y / frequency

                    def _joint_res(z_cand: float) -> float:
                        z_vec = list(known_z)
                        z_vec[idx_k] = z_cand
                        temp_c = cls(
                            reference_date=reference_date,
                            tenors_years=known_t,
                            zero_rates=z_vec,
                            day_count=day_count,
                            interpolation=interpolation,
                        )
                        dfs = temp_c.discount_factors_t(cpn_times)
                        return float(np.sum(cpn_amt * dfs) + dfs[-1]) - 1.0

                    err_now = abs(_joint_res(known_z[idx_k]))
                    max_err = max(max_err, err_now)
                    if err_now > 1e-13:
                        known_z[idx_k] = float(
                            brentq(
                                _joint_res,
                                known_z[idx_k] - 0.05,
                                known_z[idx_k] + 0.05,
                                xtol=1e-13,
                            )
                        )
                if max_err < 1e-12:
                    break

        return cls(
            reference_date=reference_date,
            tenors_years=known_t,
            zero_rates=known_z,
            day_count=day_count,
            interpolation=interpolation,
        )

    def zero_rates_t(self, t: np.ndarray) -> np.ndarray:
        t_pos = np.maximum(t, 1e-8)
        if self.interpolation == "MONOTONE_PCHIP" and self._pchip is not None:
            t_clipped = np.clip(t_pos, self.tenors_years[0], self.tenors_years[-1])
            return np.asarray(self._pchip(t_clipped), dtype=np.float64)
        if self.interpolation == "LOG_LINEAR_DF":
            neg_log_df = np.interp(t_pos, self.tenors_years, self._neg_log_dfs)
            # Linear extrapolation at boundaries using boundary zero rates
            low_mask = t_pos < self.tenors_years[0]
            high_mask = t_pos > self.tenors_years[-1]
            res = neg_log_df / t_pos
            if np.any(low_mask):
                res = np.where(low_mask, self.zero_rates[0], res)
            if np.any(high_mask):
                res = np.where(high_mask, self.zero_rates[-1], res)
            return res
        # LINEAR_ZERO
        return np.interp(t_pos, self.tenors_years, self.zero_rates)

    def discount_factors_t(self, t: np.ndarray) -> np.ndarray:
        t_arr = np.asarray(t, dtype=np.float64)
        z = self.zero_rates_t(t_arr)
        dfs = np.exp(-z * np.maximum(t_arr, 0.0))
        return np.where(t_arr <= 0.0, 1.0, dfs)

    def zero_rate_t(self, t: float) -> float:
        return float(self.zero_rates_t(np.array([t], dtype=np.float64))[0])

    def discount_factor_t(self, t: float) -> float:
        if t <= 0.0:
            return 1.0
        return float(np.exp(-self.zero_rate_t(t) * t))

    def time_from_reference(self, d: date) -> float:
        if d <= self.reference_date:
            return 0.0
        return year_fraction(self.reference_date, d, self.day_count)

    def discount_factor(self, d: date) -> float:
        return self.discount_factor_t(self.time_from_reference(d))

    def forward_rate(self, d1: date, d2: date) -> float:
        """Simple annualized forward rate over [d1, d2]."""
        if d2 <= d1:
            return self.zero_rate_t(max(self.time_from_reference(d1), 1e-4))
        t1 = self.time_from_reference(d1)
        t2 = self.time_from_reference(d2)
        dt = year_fraction(d1, d2, self.day_count)
        if dt <= 0.0:
            return 0.0
        df1 = self.discount_factor_t(t1)
        df2 = self.discount_factor_t(t2)
        return (df1 / df2 - 1.0) / dt

    def par_yield_at(self, maturity_years: float, frequency: int = 2) -> float:
        """Implied par yield at `maturity_years` from this zero curve."""
        if maturity_years <= 0.0:
            return self.zero_rate_t(1e-4)
        n = max(1, int(round(maturity_years * frequency)))
        times = np.linspace(maturity_years / n, maturity_years, n)
        dfs = self.discount_factors_t(times)
        annuity = float(np.sum(dfs)) * (maturity_years / n)
        if annuity <= 0.0:
            return self.zero_rate_t(maturity_years)
        return (1.0 - float(dfs[-1])) / annuity

    def parallel_shift(self, bps: float) -> "ZeroCurve":
        shift = bps * 1e-4
        return ZeroCurve(
            reference_date=self.reference_date,
            tenors_years=self.tenors_years,
            zero_rates=self.zero_rates + shift,
            day_count=self.day_count,
            interpolation=self.interpolation,
        )

    def key_rate_shift(
        self,
        key_tenor: float,
        bps: float,
        left_tenor: float | None = None,
        right_tenor: float | None = None,
    ) -> "ZeroCurve":
        """Apply a triangular tent shock centered at `key_tenor`."""
        shift = bps * 1e-4
        weights = np.zeros_like(self.tenors_years)
        for idx, t in enumerate(self.tenors_years):
            if abs(t - key_tenor) < 1e-9:
                weights[idx] = 1.0
            elif left_tenor is not None and left_tenor < t < key_tenor:
                weights[idx] = (t - left_tenor) / (key_tenor - left_tenor)
            elif left_tenor is None and t < key_tenor:
                weights[idx] = 1.0
            elif right_tenor is not None and key_tenor < t < right_tenor:
                weights[idx] = (right_tenor - t) / (right_tenor - key_tenor)
            elif right_tenor is None and t > key_tenor:
                weights[idx] = 1.0

        # Ensure key_tenor exists as an explicit node if not already in grid
        if np.all(np.abs(self.tenors_years - key_tenor) > 1e-9):
            all_t = np.sort(np.append(self.tenors_years, key_tenor))
            base_r = self.zero_rates_t(all_t)
            w = np.zeros_like(all_t)
            for idx, t in enumerate(all_t):
                if abs(t - key_tenor) < 1e-9:
                    w[idx] = 1.0
                elif left_tenor is not None and left_tenor < t < key_tenor:
                    w[idx] = (t - left_tenor) / (key_tenor - left_tenor)
                elif left_tenor is None and t < key_tenor:
                    w[idx] = 1.0
                elif right_tenor is not None and key_tenor < t < right_tenor:
                    w[idx] = (right_tenor - t) / (right_tenor - key_tenor)
                elif right_tenor is None and t > key_tenor:
                    w[idx] = 1.0
            return ZeroCurve(
                reference_date=self.reference_date,
                tenors_years=all_t,
                zero_rates=base_r + shift * w,
                day_count=self.day_count,
                interpolation=self.interpolation,
            )

        return ZeroCurve(
            reference_date=self.reference_date,
            tenors_years=self.tenors_years,
            zero_rates=self.zero_rates + shift * weights,
            day_count=self.day_count,
            interpolation=self.interpolation,
        )
