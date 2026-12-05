"""Immutable domain models and financial term-sheet conventions."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from enum import Enum
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator


class DayCountConvention(str, Enum):
    ACT_360 = "ACT/360"
    ACT_365F = "ACT/365F"
    ACT_365L = "ACT/365L"
    THIRTY_360_US = "30/360_US"
    THIRTY_E_360 = "30E/360"
    THIRTY_E_360_ISDA = "30E/360_ISDA"
    ACT_ACT_ISDA = "ACT/ACT_ISDA"
    ACT_ACT_ICMA = "ACT/ACT_ICMA"


class BusinessDayConvention(str, Enum):
    UNADJUSTED = "UNADJUSTED"
    FOLLOWING = "FOLLOWING"
    MODIFIED_FOLLOWING = "MODIFIED_FOLLOWING"
    PRECEDING = "PRECEDING"
    MODIFIED_PRECEDING = "MODIFIED_PRECEDING"


class CompoundingConvention(str, Enum):
    ANNUAL = "ANNUAL"
    SEMI_ANNUAL = "SEMI_ANNUAL"
    QUARTERLY = "QUARTERLY"
    MONTHLY = "MONTHLY"
    CONTINUOUS = "CONTINUOUS"
    SIMPLE = "SIMPLE"

    @property
    def periods_per_year(self) -> int:
        mapping = {
            CompoundingConvention.ANNUAL: 1,
            CompoundingConvention.SEMI_ANNUAL: 2,
            CompoundingConvention.QUARTERLY: 4,
            CompoundingConvention.MONTHLY: 12,
            CompoundingConvention.CONTINUOUS: 0,
            CompoundingConvention.SIMPLE: -1,
        }
        return mapping[self]


class CouponType(str, Enum):
    FIXED = "FIXED"
    ZERO_COUPON = "ZERO_COUPON"
    STEP_UP = "STEP_UP"
    FLOATING = "FLOATING"


class StubType(str, Enum):
    AUTO_SHORT_FRONT = "AUTO_SHORT_FRONT"
    SHORT_FRONT = "SHORT_FRONT"
    LONG_FRONT = "LONG_FRONT"
    SHORT_BACK = "SHORT_BACK"
    LONG_BACK = "LONG_BACK"
    NONE = "NONE"


class AmortizationType(str, Enum):
    BULLET = "BULLET"
    LINEAR = "LINEAR"
    ANNUITY = "ANNUITY"
    CUSTOM = "CUSTOM"


class OptionType(str, Enum):
    CALL = "CALL"
    PUT = "PUT"


class StepCouponRule(BaseModel):
    model_config = ConfigDict(frozen=True)

    effective_date: date
    rate: float = Field(..., ge=0.0, le=1.0)


class EmbeddedOption(BaseModel):
    model_config = ConfigDict(frozen=True)

    option_type: OptionType
    exercise_date: date
    strike_price: float = Field(..., gt=0.0)


class BondTermSheet(BaseModel):
    model_config = ConfigDict(frozen=True)

    bond_id: str = Field(..., min_length=1)
    issuer: str = Field(default="YUBI_ISSUER")
    currency: str = Field(default="INR")
    face_value: float = Field(default=100.0, gt=0.0)
    issue_date: date
    maturity_date: date
    dated_date: Optional[date] = None
    first_coupon_date: Optional[date] = None
    last_coupon_date: Optional[date] = None
    coupon_type: CouponType = CouponType.FIXED
    coupon_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    frequency: int = Field(default=2)
    day_count: DayCountConvention = DayCountConvention.ACT_ACT_ICMA
    business_day_convention: BusinessDayConvention = (
        BusinessDayConvention.MODIFIED_FOLLOWING
    )
    calendar: str = Field(default="INDIA_FIMMDA")
    end_of_month: bool = True
    stub_type: StubType = StubType.AUTO_SHORT_FRONT
    compounding: CompoundingConvention = CompoundingConvention.SEMI_ANNUAL
    step_schedule: list[StepCouponRule] = Field(default_factory=list)
    floating_spread: float = Field(default=0.0, ge=-0.5, le=0.5)
    floating_floor: Optional[float] = None
    floating_cap: Optional[float] = None
    amortization_type: AmortizationType = AmortizationType.BULLET
    custom_principal_pcts: Optional[list[float]] = None
    embedded_options: list[EmbeddedOption] = Field(default_factory=list)
    credit_spread_bps: float = Field(default=0.0, ge=-500.0, le=10000.0)

    @model_validator(mode="after")
    def _validate_term_sheet(self) -> "BondTermSheet":
        start = self.dated_date or self.issue_date
        if self.maturity_date <= start:
            raise ValueError(
                f"maturity_date ({self.maturity_date}) must be strictly after start ({start})"
            )
        if self.coupon_type == CouponType.ZERO_COUPON:
            if self.coupon_rate != 0.0:
                raise ValueError("ZERO_COUPON bond must have coupon_rate == 0.0")
        else:
            if self.frequency not in (1, 2, 4, 12):
                raise ValueError(
                    f"frequency must be in (1, 2, 4, 12) for coupon-bearing bond, got {self.frequency}"
                )
        if self.first_coupon_date is not None and self.first_coupon_date <= start:
            raise ValueError("first_coupon_date must be after dated/issue date")
        if (
            self.last_coupon_date is not None
            and self.last_coupon_date >= self.maturity_date
        ):
            raise ValueError("last_coupon_date must be before maturity_date")
        if (
            self.floating_floor is not None
            and self.floating_cap is not None
            and self.floating_floor > self.floating_cap
        ):
            raise ValueError("floating_floor cannot exceed floating_cap")
        if self.custom_principal_pcts is not None:
            total = sum(self.custom_principal_pcts)
            if abs(total - 1.0) > 1e-6:
                raise ValueError(
                    f"custom_principal_pcts must sum to 1.0, got {total}"
                )
        return self

    @property
    def effective_dated_date(self) -> date:
        return self.dated_date or self.issue_date


@dataclass(frozen=True, slots=True)
class CashFlowPeriod:
    period_index: int
    unadjusted_start: date
    unadjusted_end: date
    accrual_start: date
    accrual_end: date
    payment_date: date
    ref_start: date
    ref_end: date
    year_fraction: float
    coupon_rate: float
    notional_before: float
    coupon_amount: float
    principal_amount: float
    total_cashflow: float
    notional_after: float
    is_stub: bool = False


@dataclass(frozen=True, slots=True)
class CashFlowSchedule:
    bond_id: str
    face_value: float
    periods: tuple[CashFlowPeriod, ...]


class PricingResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    bond_id: str
    valuation_date: date
    settlement_date: date
    dirty_price: float
    clean_price: float
    accrued_interest: float
    ytm: float
    z_spread_bps: float
    g_spread_bps: float
    macaulay_duration: float
    modified_duration: float
    effective_duration: float
    convexity: float
    dv01: float
    option_adjusted_price: Optional[float] = None
    option_value: float = 0.0
    oas_bps: Optional[float] = None
    key_rate_dv01: dict[str, float] = Field(default_factory=dict)
