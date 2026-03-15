"""
Unified Cashflow Framework for QuantPricer.

Provides a standardized cashflow representation that works across all
product types: bonds, loans, swaps, CDS, structured products, etc.

This module consolidates the various cashflow implementations into a
single, extensible design that supports:

- Generic cashflow processing and analysis
- Cross-product portfolio analytics
- Standardized metrics (duration, WAL, PV)
- Product-specific extensibility via metadata

Example::

    from quantpricer.core.cashflow import UnifiedCashflow, CashflowType

    # Create a coupon cashflow
    cf = UnifiedCashflow(
        payment_date=date(2025, 6, 15),
        amount=50000.0,
        cashflow_type=CashflowType.COUPON,
        currency="USD",
        accrual_start=date(2024, 12, 15),
        accrual_end=date(2025, 6, 15),
    )

    # Create a loan payment with decomposition
    loan_cf = UnifiedCashflow(
        payment_date=date(2025, 1, 15),
        amount=15000.0,
        cashflow_type=CashflowType.SCHEDULED,
        currency="USD",
        principal_component=10000.0,
        interest_component=5000.0,
        balance_before=100000.0,
        balance_after=90000.0,
    )
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from enum import Enum
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, TYPE_CHECKING, Union

import numpy as np

if TYPE_CHECKING:
    from quantpricer.core.schedule import Schedule


class CashflowType(Enum):
    """
    Classification of cashflow types.

    This enum categorizes cashflows by their economic purpose,
    enabling filtering, aggregation, and type-specific processing.
    """

    # Fixed Income / Bonds
    COUPON = "coupon"
    PRINCIPAL = "principal"
    REDEMPTION = "redemption"

    # Loans
    SCHEDULED = "scheduled"  # Regular loan payment (P+I)
    INTEREST = "interest"
    FEE = "fee"
    PREPAYMENT = "prepayment"
    DRAWDOWN = "drawdown"

    # Swaps / Derivatives
    FIXED_LEG = "fixed_leg"
    FLOATING_LEG = "floating_leg"
    INITIAL_EXCHANGE = "initial_exchange"
    FINAL_EXCHANGE = "final_exchange"
    INTERIM_EXCHANGE = "interim_exchange"

    # Credit Derivatives
    PREMIUM = "premium"
    PROTECTION = "protection"
    RECOVERY = "recovery"
    ACCRUED_PREMIUM = "accrued_premium"

    # Structured Products
    TRANCHE_INTEREST = "tranche_interest"
    TRANCHE_PRINCIPAL = "tranche_principal"
    COLLATERAL = "collateral"

    # Other
    DIVIDEND = "dividend"
    OTHER = "other"


@dataclass
class UnifiedCashflow:
    """
    Unified cashflow representation supporting all product types.

    Design Principles:

    1. Core required fields: payment_date, amount, cashflow_type, currency
    2. Common optional fields for accrual, balances, decomposition
    3. Product-specific extensibility via metadata dict
    4. Type classification for filtering/aggregation

    Attributes:
        payment_date: Date when the cashflow is paid/received.
        amount: Total cashflow amount (positive = receive, negative = pay).
        cashflow_type: Classification of the cashflow purpose.
        currency: ISO currency code (e.g., "USD", "EUR").
        accrual_start: Start of accrual period (for coupons/interest).
        accrual_end: End of accrual period.
        accrual_days: Number of accrual days.
        day_count: Day count convention used (e.g., "ACT/360").
        balance_before: Outstanding balance before this payment.
        balance_after: Outstanding balance after this payment.
        principal_component: Principal portion of payment.
        interest_component: Interest portion of payment.
        fee_component: Fee portion of payment.
        rate: Interest/coupon rate applicable to this period.
        discount_factor: Pre-computed discount factor (optional).
        survival_probability: Survival probability for credit products.
        is_contingent: Whether payment is contingent on an event.
        period: Period number in the schedule (0-indexed).
        leg_id: Identifier for multi-leg instruments ("fixed", "float", etc.).
        scenario: Scenario name for projections ("base", "stress", etc.).
        metadata: Product-specific additional data.

    Example::

        # Bond coupon
        coupon = UnifiedCashflow(
            payment_date=date(2025, 6, 15),
            amount=25000.0,
            cashflow_type=CashflowType.COUPON,
            currency="USD",
            accrual_start=date(2024, 12, 15),
            accrual_end=date(2025, 6, 15),
            rate=0.05,
        )

        # CDS premium payment
        cds_premium = UnifiedCashflow(
            payment_date=date(2025, 3, 20),
            amount=-12500.0,  # Protection buyer pays
            cashflow_type=CashflowType.PREMIUM,
            currency="USD",
            survival_probability=0.98,
        )
    """

    # Core required fields
    payment_date: date
    amount: float
    cashflow_type: CashflowType
    currency: str = "USD"

    # Accrual period
    accrual_start: Optional[date] = None
    accrual_end: Optional[date] = None
    accrual_days: Optional[int] = None
    day_count: Optional[str] = None

    # Balance tracking (loans, amortizing bonds)
    balance_before: Optional[float] = None
    balance_after: Optional[float] = None

    # Payment decomposition
    principal_component: Optional[float] = None
    interest_component: Optional[float] = None
    fee_component: Optional[float] = None

    # Rate information
    rate: Optional[float] = None

    # Discounting
    discount_factor: Optional[float] = None

    # Credit-specific
    survival_probability: Optional[float] = None
    is_contingent: bool = False

    # Schedule/leg identification
    period: Optional[int] = None
    leg_id: Optional[str] = None
    scenario: Optional[str] = None

    # Extensibility
    metadata: Dict[str, Any] = field(default_factory=dict)

    # -------------------------------------------------------------------------
    # Properties
    # -------------------------------------------------------------------------

    @property
    def is_coupon(self) -> bool:
        """Whether this is a coupon/interest payment."""
        return self.cashflow_type in (
            CashflowType.COUPON,
            CashflowType.INTEREST,
            CashflowType.TRANCHE_INTEREST,
        )

    @property
    def is_principal(self) -> bool:
        """Whether this is a principal payment."""
        return self.cashflow_type in (
            CashflowType.PRINCIPAL,
            CashflowType.REDEMPTION,
            CashflowType.PREPAYMENT,
            CashflowType.TRANCHE_PRINCIPAL,
        )

    @property
    def is_fee(self) -> bool:
        """Whether this is a fee payment."""
        return self.cashflow_type == CashflowType.FEE

    @property
    def is_credit(self) -> bool:
        """Whether this is a credit derivative cashflow."""
        return self.cashflow_type in (
            CashflowType.PREMIUM,
            CashflowType.PROTECTION,
            CashflowType.RECOVERY,
            CashflowType.ACCRUED_PREMIUM,
        )

    @property
    def total_decomposed(self) -> float:
        """Sum of decomposed components (if available)."""
        components = [
            self.principal_component,
            self.interest_component,
            self.fee_component,
        ]
        available = [c for c in components if c is not None]
        return sum(available) if available else self.amount

    @property
    def accrual_fraction(self) -> Optional[float]:
        """Accrual fraction if accrual dates are set."""
        if self.accrual_start and self.accrual_end:
            return (self.accrual_end - self.accrual_start).days / 365.0
        return None

    # -------------------------------------------------------------------------
    # Methods
    # -------------------------------------------------------------------------

    def pv(self, discount_factor: Optional[float] = None) -> float:
        """
        Calculate present value of this cashflow.

        Args:
            discount_factor: Discount factor to apply. If None, uses
                the pre-computed discount_factor attribute.

        Returns:
            Present value of the cashflow.
        """
        df = discount_factor if discount_factor is not None else self.discount_factor
        if df is None:
            df = 1.0
        return self.amount * df

    def with_discount_factor(self, df: float) -> UnifiedCashflow:
        """Return a copy with the discount factor set."""
        return UnifiedCashflow(
            payment_date=self.payment_date,
            amount=self.amount,
            cashflow_type=self.cashflow_type,
            currency=self.currency,
            accrual_start=self.accrual_start,
            accrual_end=self.accrual_end,
            accrual_days=self.accrual_days,
            day_count=self.day_count,
            balance_before=self.balance_before,
            balance_after=self.balance_after,
            principal_component=self.principal_component,
            interest_component=self.interest_component,
            fee_component=self.fee_component,
            rate=self.rate,
            discount_factor=df,
            survival_probability=self.survival_probability,
            is_contingent=self.is_contingent,
            period=self.period,
            leg_id=self.leg_id,
            scenario=self.scenario,
            metadata=self.metadata.copy(),
        )

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary representation."""
        result = {
            "payment_date": self.payment_date.isoformat(),
            "amount": self.amount,
            "cashflow_type": self.cashflow_type.value,
            "currency": self.currency,
        }
        # Add optional fields if set
        for attr in [
            "accrual_start",
            "accrual_end",
            "accrual_days",
            "day_count",
            "balance_before",
            "balance_after",
            "principal_component",
            "interest_component",
            "fee_component",
            "rate",
            "discount_factor",
            "survival_probability",
            "is_contingent",
            "period",
            "leg_id",
            "scenario",
        ]:
            val = getattr(self, attr)
            if val is not None and val is not False:
                if isinstance(val, date):
                    result[attr] = val.isoformat()
                else:
                    result[attr] = val
        if self.metadata:
            result["metadata"] = self.metadata
        return result


@dataclass
class CashflowSchedule:
    """
    A collection of cashflows with analytics capabilities.

    Provides filtering, aggregation, and analytical methods for
    working with cashflow streams from any instrument type.

    Attributes:
        cashflows: List of unified cashflows.
        instrument_id: Optional identifier for the source instrument.
        currency: Primary currency of the schedule.

    Example::

        schedule = CashflowSchedule(
            cashflows=bond.to_unified_cashflows(),
            instrument_id="BOND-001",
            currency="USD",
        )

        # Filter to coupons only
        coupons = schedule.filter(lambda cf: cf.is_coupon)

        # Calculate WAL
        wal = schedule.weighted_average_life(as_of=date.today())

        # Get PV
        pv = schedule.present_value(discount_curve)
    """

    cashflows: List[UnifiedCashflow]
    instrument_id: Optional[str] = None
    currency: str = "USD"

    @classmethod
    def from_schedule(
        cls,
        schedule: "Schedule",
        notional: float,
        rate: float,
        cashflow_type: Optional[CashflowType] = None,
        currency: str = "USD",
        day_count: Optional[str] = None,
        include_principal: bool = False,
        instrument_id: Optional[str] = None,
    ) -> "CashflowSchedule":
        """
        Create a CashflowSchedule from a Schedule (date schedule).

        This factory method provides integration between the date generation
        layer (schedule.py) and the cashflow analytics layer (cashflow.py).

        Args:
            schedule: Schedule object with date periods.
            notional: Principal/notional amount.
            rate: Annual coupon/interest rate (as decimal, e.g., 0.05 for 5%).
            cashflow_type: Type for coupon cashflows. Defaults to COUPON.
            currency: ISO currency code.
            day_count: Day count convention string (e.g., "ACT/360").
            include_principal: If True, adds a principal redemption at maturity.
            instrument_id: Optional identifier for the instrument.

        Returns:
            CashflowSchedule with calculated cashflow amounts.

        Example:
            >>> from quantpricer.core.schedule import generate_schedule
            >>> from quantpricer.core.enums import Frequency
            >>> date_schedule = generate_schedule(
            ...     effective_date=date(2024, 1, 15),
            ...     termination_date=date(2029, 1, 15),
            ...     frequency=Frequency.SEMI_ANNUAL,
            ... )
            >>> cf_schedule = CashflowSchedule.from_schedule(
            ...     schedule=date_schedule,
            ...     notional=1_000_000,
            ...     rate=0.05,
            ...     include_principal=True,
            ... )
        """
        # Import here to avoid circular import
        from quantpricer.core.schedule import Schedule

        if cashflow_type is None:
            cashflow_type = CashflowType.COUPON

        cashflows = []

        # Resolve day count convention if provided
        if day_count is not None:
            from quantpricer.core.conventions import DayCount
            from quantpricer.core.enums import DayCountConvention
            convention = DayCountConvention(day_count)
        else:
            convention = None

        for i, period in enumerate(schedule.periods):
            # Calculate coupon amount: notional * rate * accrual_fraction
            if convention is not None:
                accrual_fraction = DayCount.year_fraction(
                    period.start_date, period.end_date, convention
                )
            else:
                accrual_fraction = period.days / 365.0
            coupon_amount = notional * rate * accrual_fraction

            cf = UnifiedCashflow(
                payment_date=period.payment_date,
                amount=coupon_amount,
                cashflow_type=cashflow_type,
                currency=currency,
                accrual_start=period.start_date,
                accrual_end=period.end_date,
                accrual_days=period.days,
                day_count=day_count,
                rate=rate,
                period=i,
                metadata={"is_stub": period.is_stub},
            )
            cashflows.append(cf)

        # Add principal redemption at maturity if requested
        if include_principal and schedule.periods:
            last_period = schedule.periods[-1]
            principal_cf = UnifiedCashflow(
                payment_date=last_period.payment_date,
                amount=notional,
                cashflow_type=CashflowType.PRINCIPAL,
                currency=currency,
                period=len(schedule.periods) - 1,
            )
            cashflows.append(principal_cf)

        return cls(
            cashflows=cashflows,
            instrument_id=instrument_id,
            currency=currency,
        )

    def __len__(self) -> int:
        return len(self.cashflows)

    def __iter__(self) -> Iterator[UnifiedCashflow]:
        return iter(self.cashflows)

    def __getitem__(self, idx: int) -> UnifiedCashflow:
        return self.cashflows[idx]

    # -------------------------------------------------------------------------
    # Filtering
    # -------------------------------------------------------------------------

    def filter(
        self, predicate: Callable[[UnifiedCashflow], bool]
    ) -> CashflowSchedule:
        """
        Filter cashflows by a predicate function.

        Args:
            predicate: Function that returns True for cashflows to keep.

        Returns:
            New CashflowSchedule with filtered cashflows.
        """
        filtered = [cf for cf in self.cashflows if predicate(cf)]
        return CashflowSchedule(
            cashflows=filtered,
            instrument_id=self.instrument_id,
            currency=self.currency,
        )

    def filter_by_type(
        self, *types: CashflowType
    ) -> CashflowSchedule:
        """Filter to cashflows of specific types."""
        return self.filter(lambda cf: cf.cashflow_type in types)

    def filter_by_date_range(
        self,
        start: Optional[date] = None,
        end: Optional[date] = None,
    ) -> CashflowSchedule:
        """Filter to cashflows within a date range."""

        def in_range(cf: UnifiedCashflow) -> bool:
            if start and cf.payment_date < start:
                return False
            if end and cf.payment_date > end:
                return False
            return True

        return self.filter(in_range)

    def filter_future(self, as_of: date) -> CashflowSchedule:
        """Filter to future cashflows only."""
        return self.filter(lambda cf: cf.payment_date > as_of)

    def filter_by_leg(self, leg_id: str) -> CashflowSchedule:
        """Filter to cashflows from a specific leg."""
        return self.filter(lambda cf: cf.leg_id == leg_id)

    def filter_by_scenario(self, scenario: str) -> CashflowSchedule:
        """Filter to cashflows from a specific scenario."""
        return self.filter(lambda cf: cf.scenario == scenario)

    def filter_by_currency(self, currency: str) -> CashflowSchedule:
        """
        Filter to cashflows in a specific currency.

        Args:
            currency: ISO currency code (e.g., "USD", "EUR")

        Returns:
            New CashflowSchedule with only cashflows in that currency
        """
        return self.filter(lambda cf: cf.currency == currency)

    # -------------------------------------------------------------------------
    # Multi-Currency Support
    # -------------------------------------------------------------------------

    @property
    def currencies(self) -> List[str]:
        """Get list of unique currencies in this schedule."""
        return sorted(set(cf.currency for cf in self.cashflows))

    @property
    def is_multi_currency(self) -> bool:
        """Check if schedule contains multiple currencies."""
        return len(self.currencies) > 1

    def group_by_currency(self) -> Dict[str, "CashflowSchedule"]:
        """
        Group cashflows by currency.

        Returns:
            Dictionary mapping currency code to CashflowSchedule
        """
        result: Dict[str, CashflowSchedule] = {}
        for currency in self.currencies:
            result[currency] = self.filter_by_currency(currency)
        return result

    def total_by_currency(self) -> Dict[str, float]:
        """
        Get total amount by currency.

        Returns:
            Dictionary mapping currency code to total amount
        """
        totals: Dict[str, float] = {}
        for cf in self.cashflows:
            totals[cf.currency] = totals.get(cf.currency, 0.0) + cf.amount
        return totals

    def convert_to_currency(
        self,
        target_currency: str,
        fx_rates: Dict[str, float],
        as_of: Optional[date] = None,
    ) -> "CashflowSchedule":
        """
        Convert all cashflows to a single currency.

        Args:
            target_currency: Target currency code
            fx_rates: Dict of currency -> rate to target (e.g., {"EUR": 1.10} means 1 EUR = 1.10 USD)
            as_of: Optional date for FX rate lookup (for future: time-varying rates)

        Returns:
            New CashflowSchedule with all amounts in target currency

        Example:
            >>> # Convert EUR and GBP cashflows to USD
            >>> fx_rates = {"EUR": 1.10, "GBP": 1.27, "USD": 1.0}
            >>> usd_schedule = schedule.convert_to_currency("USD", fx_rates)
        """
        converted_cashflows = []

        for cf in self.cashflows:
            if cf.currency == target_currency:
                converted_cashflows.append(cf)
            else:
                # Get FX rate
                fx_rate = fx_rates.get(cf.currency)
                if fx_rate is None:
                    raise ValueError(
                        f"Missing FX rate for {cf.currency} -> {target_currency}"
                    )

                # Create converted cashflow
                converted = UnifiedCashflow(
                    payment_date=cf.payment_date,
                    amount=cf.amount * fx_rate,
                    cashflow_type=cf.cashflow_type,
                    currency=target_currency,
                    accrual_start=cf.accrual_start,
                    accrual_end=cf.accrual_end,
                    accrual_days=cf.accrual_days,
                    day_count=cf.day_count,
                    balance_before=cf.balance_before * fx_rate if cf.balance_before is not None else None,
                    balance_after=cf.balance_after * fx_rate if cf.balance_after is not None else None,
                    principal_component=cf.principal_component * fx_rate if cf.principal_component is not None else None,
                    interest_component=cf.interest_component * fx_rate if cf.interest_component is not None else None,
                    fee_component=cf.fee_component * fx_rate if cf.fee_component is not None else None,
                    rate=cf.rate,
                    discount_factor=cf.discount_factor,
                    survival_probability=cf.survival_probability,
                    is_contingent=cf.is_contingent,
                    period=cf.period,
                    leg_id=cf.leg_id,
                    scenario=cf.scenario,
                    metadata={
                        **cf.metadata,
                        "original_currency": cf.currency,
                        "original_amount": cf.amount,
                        "fx_rate": fx_rate,
                    },
                )
                converted_cashflows.append(converted)

        return CashflowSchedule(
            cashflows=converted_cashflows,
            instrument_id=self.instrument_id,
            currency=target_currency,
        )

    def present_value_by_currency(
        self,
        discount_curves: Dict[str, Callable[[date], float]],
        as_of: Optional[date] = None,
    ) -> Dict[str, float]:
        """
        Calculate present value separately for each currency.

        Args:
            discount_curves: Dict of currency -> discount curve function
            as_of: Valuation date

        Returns:
            Dict of currency -> PV
        """
        result: Dict[str, float] = {}

        for currency, cf_schedule in self.group_by_currency().items():
            curve = discount_curves.get(currency)
            if curve is None:
                raise ValueError(f"Missing discount curve for {currency}")
            result[currency] = cf_schedule.present_value(curve, as_of)

        return result

    # -------------------------------------------------------------------------
    # Aggregation
    # -------------------------------------------------------------------------

    def total_amount(self) -> float:
        """Sum of all cashflow amounts."""
        return sum(cf.amount for cf in self.cashflows)

    def total_principal(self) -> float:
        """Sum of principal components."""
        return sum(
            cf.principal_component or 0.0
            for cf in self.cashflows
            if cf.principal_component is not None
        )

    def total_interest(self) -> float:
        """Sum of interest components."""
        return sum(
            cf.interest_component or 0.0
            for cf in self.cashflows
            if cf.interest_component is not None
        )

    def group_by_period(self) -> Dict[int, List[UnifiedCashflow]]:
        """Group cashflows by period number."""
        result: Dict[int, List[UnifiedCashflow]] = {}
        for cf in self.cashflows:
            period = cf.period or 0
            if period not in result:
                result[period] = []
            result[period].append(cf)
        return result

    def group_by_type(self) -> Dict[CashflowType, List[UnifiedCashflow]]:
        """Group cashflows by type."""
        result: Dict[CashflowType, List[UnifiedCashflow]] = {}
        for cf in self.cashflows:
            if cf.cashflow_type not in result:
                result[cf.cashflow_type] = []
            result[cf.cashflow_type].append(cf)
        return result

    def group_by_year(self) -> Dict[int, List[UnifiedCashflow]]:
        """Group cashflows by payment year."""
        result: Dict[int, List[UnifiedCashflow]] = {}
        for cf in self.cashflows:
            year = cf.payment_date.year
            if year not in result:
                result[year] = []
            result[year].append(cf)
        return result

    # -------------------------------------------------------------------------
    # Analytics
    # -------------------------------------------------------------------------

    def present_value(
        self,
        discount_curve: Optional[Callable[[date], float]] = None,
        as_of: Optional[date] = None,
    ) -> float:
        """
        Calculate present value of all cashflows.

        Args:
            discount_curve: Function mapping payment date to discount factor.
                If None, uses pre-computed discount_factor on each cashflow.
            as_of: Valuation date. If provided, excludes past cashflows.

        Returns:
            Total present value.
        """
        pv = 0.0
        for cf in self.cashflows:
            if as_of and cf.payment_date <= as_of:
                continue
            if discount_curve:
                df = discount_curve(cf.payment_date)
            else:
                df = cf.discount_factor if cf.discount_factor else 1.0
            pv += cf.amount * df
        return pv

    def weighted_average_life(self, as_of: date) -> float:
        """
        Calculate weighted average life (WAL) of principal cashflows.

        WAL = sum(t_i * P_i) / sum(P_i)

        where t_i is time in years from as_of to payment i,
        and P_i is the principal amount of payment i.

        Args:
            as_of: Reference date for time calculation.

        Returns:
            WAL in years.
        """
        total_principal = 0.0
        weighted_time = 0.0

        for cf in self.cashflows:
            if cf.payment_date <= as_of:
                continue

            # Use principal component if available, else check if principal type
            principal = cf.principal_component
            if principal is None and cf.is_principal:
                principal = cf.amount

            if principal and principal > 0:
                years = (cf.payment_date - as_of).days / 365.0
                weighted_time += years * principal
                total_principal += principal

        if total_principal <= 0:
            return 0.0
        return weighted_time / total_principal

    def macaulay_duration(
        self,
        as_of: date,
        discount_curve: Callable[[date], float],
    ) -> float:
        """
        Calculate Macaulay duration.

        Duration = sum(t_i * PV_i) / sum(PV_i)

        Args:
            as_of: Valuation date.
            discount_curve: Function mapping date to discount factor.

        Returns:
            Macaulay duration in years.
        """
        total_pv = 0.0
        weighted_pv_time = 0.0

        for cf in self.cashflows:
            if cf.payment_date <= as_of:
                continue
            df = discount_curve(cf.payment_date)
            pv = cf.amount * df
            years = (cf.payment_date - as_of).days / 365.0
            weighted_pv_time += years * pv
            total_pv += pv

        if total_pv <= 0:
            return 0.0
        return weighted_pv_time / total_pv

    def to_dataframe(self):
        """
        Convert to pandas DataFrame for analysis.

        Returns:
            DataFrame with one row per cashflow.
        """
        try:
            import pandas as pd
        except ImportError:
            raise ImportError("pandas is required for to_dataframe()")

        records = [cf.to_dict() for cf in self.cashflows]
        df = pd.DataFrame(records)
        if "payment_date" in df.columns:
            df["payment_date"] = pd.to_datetime(df["payment_date"])
        return df

    def sorted(self, reverse: bool = False) -> CashflowSchedule:
        """Return schedule sorted by payment date."""
        sorted_cfs = sorted(
            self.cashflows,
            key=lambda cf: cf.payment_date,
            reverse=reverse,
        )
        return CashflowSchedule(
            cashflows=sorted_cfs,
            instrument_id=self.instrument_id,
            currency=self.currency,
        )


# =============================================================================
# Conversion Functions
# =============================================================================


def from_legacy_cashflow(
    cf: Any,
    cashflow_type: Optional[CashflowType] = None,
) -> UnifiedCashflow:
    """
    Convert legacy Cashflow (products/base.py) to UnifiedCashflow.

    Args:
        cf: Legacy Cashflow instance from products.base.
        cashflow_type: Override for cashflow type classification.

    Returns:
        UnifiedCashflow instance.
    """
    # Determine type from legacy cashflow
    if cashflow_type is None:
        if getattr(cf, "is_principal", False):
            cashflow_type = CashflowType.PRINCIPAL
        elif getattr(cf, "accrual_start", None) is not None:
            cashflow_type = CashflowType.COUPON
        else:
            cashflow_type = CashflowType.OTHER

    currency = getattr(cf, "currency", None)
    currency_str = currency.value if hasattr(currency, "value") else str(currency or "USD")

    return UnifiedCashflow(
        payment_date=cf.payment_date,
        amount=cf.amount,
        cashflow_type=cashflow_type,
        currency=currency_str,
        accrual_start=getattr(cf, "accrual_start", None),
        accrual_end=getattr(cf, "accrual_end", None),
        metadata={"description": getattr(cf, "description", "")},
    )


def from_loan_cashflow(cf: Any) -> UnifiedCashflow:
    """
    Convert loan CashFlow (engine/cashflows/cashflow.py) to UnifiedCashflow.

    Args:
        cf: Loan CashFlow instance.

    Returns:
        UnifiedCashflow instance.
    """
    # Determine type based on components
    if getattr(cf, "prepayment", 0) > 0:
        cashflow_type = CashflowType.PREPAYMENT
    elif getattr(cf, "fee", 0) > 0 and getattr(cf, "principal", 0) == 0:
        cashflow_type = CashflowType.FEE
    else:
        cashflow_type = CashflowType.SCHEDULED

    total = (
        getattr(cf, "principal", 0)
        + getattr(cf, "interest", 0)
        + getattr(cf, "fee", 0)
        + getattr(cf, "prepayment", 0)
    )

    return UnifiedCashflow(
        payment_date=cf.date,
        amount=total,
        cashflow_type=cashflow_type,
        currency="USD",  # Loans typically don't carry currency
        principal_component=getattr(cf, "principal", 0) + getattr(cf, "prepayment", 0),
        interest_component=getattr(cf, "interest", 0),
        fee_component=getattr(cf, "fee", 0),
        balance_before=getattr(cf, "balance_before", None),
        balance_after=getattr(cf, "balance_after", None),
        rate=getattr(cf, "rate", None),
        accrual_days=getattr(cf, "days", None),
        period=getattr(cf, "period", None),
    )


def from_cds_cashflow(cf: Any, notional: float, spread: float) -> UnifiedCashflow:
    """
    Convert CDSCashflow (products/credit/cds.py) to UnifiedCashflow.

    Args:
        cf: CDSCashflow instance.
        notional: CDS notional amount.
        spread: CDS spread (annual).

    Returns:
        UnifiedCashflow instance.
    """
    accrual_frac = getattr(cf, "accrual_fraction", 0.25)
    amount = -notional * spread * accrual_frac  # Negative = buyer pays

    return UnifiedCashflow(
        payment_date=cf.payment_date,
        amount=amount,
        cashflow_type=CashflowType.PREMIUM,
        currency="USD",
        accrual_start=getattr(cf, "accrual_start", None),
        accrual_end=getattr(cf, "accrual_end", None),
        metadata={"accrual_fraction": accrual_frac},
    )


# =============================================================================
# Exports
# =============================================================================

__all__ = [
    "CashflowType",
    "UnifiedCashflow",
    "CashflowSchedule",
    "from_legacy_cashflow",
    "from_loan_cashflow",
    "from_cds_cashflow",
]
