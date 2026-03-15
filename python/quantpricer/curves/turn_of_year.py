"""
Turn of Year Effect Module.

Implements the turn of year effect described in Section 4.8 of
Ametrano & Bianchetti (2013) "Everything You Always Wanted to Know
About Multiple Interest Rate Curve Bootstrapping".

The turn of year effect is a jump observed in overnight rates
spanning across year-end dates. This is caused by:
- Regulatory reporting requirements (balance sheet window dressing)
- Year-end liquidity constraints
- Accounting considerations

From the paper:
    - 2007 turn of year: 64 bps (29th Nov 2007)
    - 2008 turn of year: 22 bps (27th Nov 2008)
    - 2013 turn of year: +10.2 bps (Dec 2012 data)
    - 2014 turn of year: +8.5 bps (Dec 2012 data)

The effect diminishes for longer tenors:
    - 1M tenor: ~1/20 of ON jump
    - 3M tenor: ~1/3 of 1M jump

Usage:
    >>> from quantpricer.curves.turn_of_year import TurnOfYearAdjuster, TurnOfYearJump
    >>>
    >>> jumps = [
    ...     TurnOfYearJump(year=2024, jump_size_bps=10.0),
    ...     TurnOfYearJump(year=2025, jump_size_bps=8.0),
    ... ]
    >>> adjuster = TurnOfYearAdjuster(jumps)
    >>>
    >>> # Adjust a discount factor
    >>> adjusted_df = adjuster.adjust_discount_factor(
    ...     reference_date=date(2024, 12, 15),
    ...     target_date=date(2025, 6, 15),
    ...     base_df=0.975,
    ... )
"""

from dataclasses import dataclass, field
from datetime import date, timedelta
from enum import Enum
from typing import Dict, List, Optional, Tuple
import math


class TurnOfYearMethod(Enum):
    """Method for estimating turn of year jump."""
    FUTURES_3M = "futures_3m"      # From 3M futures strip
    FRA_6M = "fra_6m"              # From 6M FRA quotes
    OIS_1M = "ois_1m"              # From 1M OIS quotes
    BROKER_QUOTE = "broker_quote"  # Direct broker quote
    HISTORICAL = "historical"      # Historical average


@dataclass
class TurnOfYearJump:
    """
    Represents a turn of year jump.

    The jump coefficient captures the overnight rate increase
    observed around year-end.
    """
    year: int
    jump_size_bps: float
    jump_date: Optional[date] = None
    estimated_from: TurnOfYearMethod = TurnOfYearMethod.HISTORICAL
    confidence: float = 1.0

    def __post_init__(self):
        """Compute jump date if not provided."""
        if self.jump_date is None:
            self.jump_date = get_turn_of_year_date(self.year)

    @property
    def jump_size(self) -> float:
        """Jump size in decimal (e.g., 0.001 for 10 bps)."""
        return self.jump_size_bps / 10000.0

    def get_tenor_adjusted_jump(self, tenor_months: int) -> float:
        """
        Get the jump size adjusted for tenor.

        Longer tenor instruments experience smaller jumps because
        the overnight jump is averaged over more days.

        From paper:
            "Considering rates with longer tenors, there are still single
            jumping over night rates, but with smaller weights."

        The weight is approximately 1 / (business days in tenor).

        Args:
            tenor_months: Tenor in months (0 = overnight)

        Returns:
            Adjusted jump size in decimal
        """
        if tenor_months <= 0:
            return self.jump_size

        # Approximate business days per month
        business_days_per_month = 22
        total_business_days = tenor_months * business_days_per_month

        # Jump weight is 1 / total_business_days
        weight = 1.0 / total_business_days

        return self.jump_size * weight

    def get_tenor_adjusted_jump_bps(self, tenor_months: int) -> float:
        """Get tenor-adjusted jump in basis points."""
        return self.get_tenor_adjusted_jump(tenor_months) * 10000.0

    def __repr__(self) -> str:
        return (f"TurnOfYearJump(year={self.year}, "
                f"date={self.jump_date}, "
                f"size={self.jump_size_bps:.1f}bps)")


@dataclass
class TurnOfYearConfig:
    """Configuration for turn of year handling."""
    enabled: bool = True
    max_years_ahead: int = 2       # Only model first N turn of years
    default_jump_bps: float = 10.0  # Default if not estimated
    min_jump_bps: float = 1.0      # Minimum significant jump


def get_turn_of_year_date(year: int) -> date:
    """
    Get the turn of year jump date (first business day of year).

    Args:
        year: The year

    Returns:
        First business day of the year
    """
    jan_1 = date(year, 1, 1)

    # Simple weekend adjustment (no calendar)
    while jan_1.weekday() >= 5:  # Saturday=5, Sunday=6
        jan_1 += timedelta(days=1)

    return jan_1


def get_upcoming_turn_of_years(
    reference_date: date,
    n_years: int = 2,
) -> List[date]:
    """
    Get upcoming turn of year dates.

    Args:
        reference_date: Reference date
        n_years: Number of future turn of years to return

    Returns:
        List of turn of year dates
    """
    result = []
    current_year = reference_date.year

    for i in range(n_years):
        toy_date = get_turn_of_year_date(current_year + 1 + i)
        if toy_date > reference_date:
            result.append(toy_date)

    return result


def is_affected_by_turn_of_year(
    start_date: date,
    end_date: date,
    turn_of_year_dates: List[date],
) -> Tuple[bool, List[date]]:
    """
    Check if a period is affected by turn of year jumps.

    Args:
        start_date: Period start date
        end_date: Period end date
        turn_of_year_dates: List of turn of year dates to check

    Returns:
        Tuple of (is_affected, list of crossing dates)
    """
    crossing_dates = []

    for toy_date in turn_of_year_dates:
        if start_date < toy_date <= end_date:
            crossing_dates.append(toy_date)

    return len(crossing_dates) > 0, crossing_dates


class TurnOfYearEstimator:
    """
    Estimates turn of year jumps from market data.

    From paper Section 4.8:
        "The jump coefficient can be estimated from market quotations
        using different approaches"

    Methods:
    1. Futures 3M strip: Compare crossing vs non-crossing FRAs
    2. FRA 6M: Interpolate between non-crossing FRAs
    3. OIS 1M: Direct observation from OIS quotes
    4. Historical: Use historical averages
    """

    def __init__(self, default_jump_bps: float = 10.0):
        """
        Initialize estimator.

        Args:
            default_jump_bps: Default jump size when estimation not possible
        """
        self.default_jump_bps = default_jump_bps
        self._cached_jumps: Dict[int, TurnOfYearJump] = {}

    def estimate_from_futures_strip(
        self,
        futures_prices: Dict[date, float],
        reference_date: date,
        year: int,
    ) -> Optional[TurnOfYearJump]:
        """
        Estimate turn of year jump from Futures 3M strip.

        The method:
        1. Find futures that cross year-end vs those that don't
        2. Interpolate expected rate for crossing futures from non-crossing
        3. Jump = actual crossing rate - interpolated rate

        From paper:
            "The rate jump coefficient is given by the difference between
            the [interpolated] value and the quoted value."

        Args:
            futures_prices: Dictionary of expiry date -> price (e.g., 99.50 for 0.50%)
            reference_date: Reference date
            year: Year for which to estimate jump

        Returns:
            TurnOfYearJump if estimation successful, None otherwise
        """
        toy_date = get_turn_of_year_date(year)

        # Categorize futures
        crossing_futures = []
        non_crossing_before = []
        non_crossing_after = []

        for expiry, price in sorted(futures_prices.items()):
            # Futures cover ~3 months from expiry (IMM convention)
            coverage_end = expiry + timedelta(days=90)

            if expiry < toy_date <= coverage_end:
                crossing_futures.append((expiry, price))
            elif coverage_end < toy_date:
                non_crossing_before.append((expiry, price))
            else:
                non_crossing_after.append((expiry, price))

        if not crossing_futures or not non_crossing_before:
            return None

        # Get the first crossing future
        crossing_expiry, crossing_price = crossing_futures[0]
        crossing_rate = (100.0 - crossing_price) / 100.0

        # Interpolate expected rate from non-crossing futures
        if non_crossing_before and non_crossing_after:
            before_expiry, before_price = non_crossing_before[-1]
            after_expiry, after_price = non_crossing_after[0]

            before_rate = (100.0 - before_price) / 100.0
            after_rate = (100.0 - after_price) / 100.0

            # Linear interpolation
            total_days = (after_expiry - before_expiry).days
            crossing_days = (crossing_expiry - before_expiry).days

            if total_days > 0:
                interpolated_rate = (
                    before_rate +
                    (after_rate - before_rate) * crossing_days / total_days
                )
                jump_bps = (crossing_rate - interpolated_rate) * 10000

                return TurnOfYearJump(
                    year=year,
                    jump_size_bps=jump_bps,
                    jump_date=toy_date,
                    estimated_from=TurnOfYearMethod.FUTURES_3M,
                    confidence=0.8,
                )

        return None

    def estimate_from_ois_spread(
        self,
        ois_rates: Dict[str, float],
        reference_date: date,
        year: int,
    ) -> Optional[TurnOfYearJump]:
        """
        Estimate turn of year jump from OIS rate spread.

        Compare 1M OIS rates spanning year-end vs not spanning.

        Args:
            ois_rates: Dictionary of tenor -> rate
            reference_date: Reference date
            year: Year for which to estimate jump

        Returns:
            TurnOfYearJump if estimation successful
        """
        # This would require more sophisticated rate analysis
        # For now, return None and fall back to default
        return None

    def get_default_jump(
        self,
        year: int,
        reference_date: date,
    ) -> TurnOfYearJump:
        """
        Get default turn of year jump based on historical patterns.

        From paper (Dec 2012 data):
            - 2013: +10.2 bps
            - 2014: +8.5 bps

        Args:
            year: Year
            reference_date: Reference date

        Returns:
            Default TurnOfYearJump
        """
        years_ahead = year - reference_date.year

        # Default jumps diminish for further years (more uncertainty)
        if years_ahead == 1:
            default_bps = 10.0
        elif years_ahead == 2:
            default_bps = 8.0
        else:
            default_bps = 5.0

        return TurnOfYearJump(
            year=year,
            jump_size_bps=default_bps,
            jump_date=get_turn_of_year_date(year),
            estimated_from=TurnOfYearMethod.HISTORICAL,
            confidence=0.5,
        )

    def get_jumps_for_period(
        self,
        reference_date: date,
        end_date: date,
        futures_prices: Optional[Dict[date, float]] = None,
    ) -> List[TurnOfYearJump]:
        """
        Get all turn of year jumps affecting a period.

        Args:
            reference_date: Start date
            end_date: End date
            futures_prices: Optional futures for estimation

        Returns:
            List of TurnOfYearJump objects
        """
        jumps = []
        current_year = reference_date.year

        while True:
            toy_date = get_turn_of_year_date(current_year + 1)
            if toy_date > end_date:
                break

            if toy_date > reference_date:
                # Try to estimate, fall back to default
                jump = None
                if futures_prices:
                    jump = self.estimate_from_futures_strip(
                        futures_prices, reference_date, current_year + 1
                    )

                if jump is None:
                    jump = self.get_default_jump(current_year + 1, reference_date)

                jumps.append(jump)

            current_year += 1

        return jumps


class TurnOfYearAdjuster:
    """
    Adjusts curves for turn of year effects.

    From paper:
        "The jump effect can be modeled simply through a multiplicative
        coefficient applied to discount factors, or, equivalently, an
        additive coefficient applied to zero rates"

    The adjuster can:
    1. Add jumps to smooth curves (for pricing)
    2. Remove jumps from market data (for curve construction)
    """

    def __init__(
        self,
        jumps: List[TurnOfYearJump],
        config: Optional[TurnOfYearConfig] = None,
    ):
        """
        Initialize adjuster.

        Args:
            jumps: List of turn of year jumps to apply
            config: Configuration (default used if None)
        """
        self.jumps = sorted(jumps, key=lambda j: j.jump_date)
        self.config = config or TurnOfYearConfig()

    @property
    def enabled(self) -> bool:
        """Check if adjustment is enabled."""
        return self.config.enabled and len(self.jumps) > 0

    def adjust_discount_factor(
        self,
        reference_date: date,
        target_date: date,
        base_df: float,
    ) -> float:
        """
        Adjust discount factor for turn of year effects.

        The adjustment adds a spread to the zero rate:
            z_adj = z_base + sum(jumps)
            DF_adj = exp(-z_adj * T) = DF_base * exp(-jump * T)

        Args:
            reference_date: Curve reference date
            target_date: Target date for discount factor
            base_df: Unadjusted discount factor

        Returns:
            Adjusted discount factor
        """
        if not self.enabled:
            return base_df

        # Count jumps between reference and target
        total_jump = 0.0

        for jump in self.jumps:
            if reference_date < jump.jump_date <= target_date:
                total_jump += jump.jump_size

        if total_jump == 0:
            return base_df

        # Year fraction for adjustment
        year_frac = (target_date - reference_date).days / 365.0

        if year_frac > 0:
            # DF_adj = DF_base * exp(-jump * T)
            adjusted_df = base_df * math.exp(-total_jump * year_frac)
            return adjusted_df

        return base_df

    def adjust_zero_rate(
        self,
        reference_date: date,
        target_date: date,
        base_rate: float,
    ) -> float:
        """
        Adjust zero rate for turn of year effects.

        Simply adds the jump to the zero rate.

        Args:
            reference_date: Curve reference date
            target_date: Target date
            base_rate: Unadjusted zero rate (continuous compounding)

        Returns:
            Adjusted zero rate
        """
        if not self.enabled:
            return base_rate

        total_jump = 0.0

        for jump in self.jumps:
            if reference_date < jump.jump_date <= target_date:
                total_jump += jump.jump_size

        return base_rate + total_jump

    def adjust_forward_rate(
        self,
        start_date: date,
        end_date: date,
        base_rate: float,
        tenor_months: int = 0,
    ) -> float:
        """
        Adjust forward rate for turn of year effects.

        For forward rates, we apply the tenor-adjusted jump.

        Args:
            start_date: Forward start date
            end_date: Forward end date
            base_rate: Unadjusted forward rate
            tenor_months: Tenor in months (for weight calculation)

        Returns:
            Adjusted forward rate
        """
        if not self.enabled:
            return base_rate

        total_adjustment = 0.0

        for jump in self.jumps:
            if start_date < jump.jump_date <= end_date:
                adj_jump = jump.get_tenor_adjusted_jump(tenor_months)
                total_adjustment += adj_jump

        return base_rate + total_adjustment

    def remove_jumps_from_curve(
        self,
        pillar_dates: List[date],
        discount_factors: List[float],
        reference_date: date,
    ) -> List[float]:
        """
        Remove turn of year jumps from a curve.

        From paper:
            "any jump must be removed, and added back only at the end
            of the smooth curve construction"

        This is used when bootstrapping: remove jumps from market data,
        build smooth curve, then add jumps back.

        Args:
            pillar_dates: Curve pillar dates
            discount_factors: Discount factors at pillars
            reference_date: Curve reference date

        Returns:
            Adjusted discount factors with jumps removed
        """
        if not self.enabled:
            return list(discount_factors)

        adjusted_dfs = []

        for pillar, df in zip(pillar_dates, discount_factors):
            # Calculate total jump to remove
            total_jump = 0.0
            for jump in self.jumps:
                if reference_date < jump.jump_date <= pillar:
                    total_jump += jump.jump_size

            if total_jump != 0:
                year_frac = (pillar - reference_date).days / 365.0
                if year_frac > 0:
                    # Remove jump: DF_smooth = DF_market * exp(+jump * T)
                    adjusted_df = df * math.exp(total_jump * year_frac)
                    adjusted_dfs.append(adjusted_df)
                else:
                    adjusted_dfs.append(df)
            else:
                adjusted_dfs.append(df)

        return adjusted_dfs

    def add_jumps_to_curve(
        self,
        pillar_dates: List[date],
        discount_factors: List[float],
        reference_date: date,
    ) -> List[float]:
        """
        Add turn of year jumps back to a smooth curve.

        Args:
            pillar_dates: Curve pillar dates
            discount_factors: Smooth discount factors (jumps removed)
            reference_date: Curve reference date

        Returns:
            Discount factors with jumps added
        """
        if not self.enabled:
            return list(discount_factors)

        adjusted_dfs = []

        for pillar, df in zip(pillar_dates, discount_factors):
            adjusted_df = self.adjust_discount_factor(reference_date, pillar, df)
            adjusted_dfs.append(adjusted_df)

        return adjusted_dfs

    def get_jump_dates_in_range(
        self,
        start_date: date,
        end_date: date,
    ) -> List[TurnOfYearJump]:
        """
        Get all jumps affecting a date range.

        Args:
            start_date: Range start
            end_date: Range end

        Returns:
            List of affecting jumps
        """
        return [
            jump for jump in self.jumps
            if start_date < jump.jump_date <= end_date
        ]

    def total_jump_in_range(
        self,
        start_date: date,
        end_date: date,
    ) -> float:
        """
        Get total jump size in a date range.

        Args:
            start_date: Range start
            end_date: Range end

        Returns:
            Total jump in decimal
        """
        return sum(
            jump.jump_size
            for jump in self.get_jump_dates_in_range(start_date, end_date)
        )

    def total_jump_in_range_bps(
        self,
        start_date: date,
        end_date: date,
    ) -> float:
        """Get total jump in basis points."""
        return self.total_jump_in_range(start_date, end_date) * 10000.0


# Historical reference data from paper (December 2012)
PAPER_TOY_JUMPS_DEC_2012 = [
    TurnOfYearJump(
        year=2013,
        jump_size_bps=10.2,
        jump_date=date(2013, 1, 2),
        estimated_from=TurnOfYearMethod.HISTORICAL,
        confidence=1.0,
    ),
    TurnOfYearJump(
        year=2014,
        jump_size_bps=8.5,
        jump_date=date(2014, 1, 2),
        estimated_from=TurnOfYearMethod.HISTORICAL,
        confidence=0.9,
    ),
]


def create_default_adjustments(
    reference_date: date,
    n_years: int = 2,
) -> TurnOfYearAdjuster:
    """
    Create a TurnOfYearAdjuster with default jumps.

    Convenience function for quick setup.

    Args:
        reference_date: Reference date
        n_years: Number of years ahead to include

    Returns:
        TurnOfYearAdjuster with default jumps
    """
    estimator = TurnOfYearEstimator()
    end_date = date(reference_date.year + n_years + 1, 12, 31)
    jumps = estimator.get_jumps_for_period(reference_date, end_date)
    return TurnOfYearAdjuster(jumps)


__all__ = [
    "TurnOfYearMethod",
    "TurnOfYearJump",
    "TurnOfYearConfig",
    "TurnOfYearEstimator",
    "TurnOfYearAdjuster",
    "get_turn_of_year_date",
    "get_upcoming_turn_of_years",
    "is_affected_by_turn_of_year",
    "create_default_adjustments",
    "PAPER_TOY_JUMPS_DEC_2012",
]
