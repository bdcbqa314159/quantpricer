"""
Credit curve implementation using intensity-based model.

Provides credit curves based on hazard rates (default intensity),
with survival probabilities and default probabilities.

The intensity model assumes:
    - Hazard rate λ(t) = instantaneous conditional default probability
    - Survival probability S(t) = exp(-∫₀ᵗ λ(s)ds)
    - Default probability Q(t) = 1 - S(t)

References:
    - O'Kane, "Modelling Single-name and Multi-name Credit Derivatives"
    - Schönbucher, "Credit Derivatives Pricing Models"
    - Lando, "Credit Risk Modeling"
"""

from dataclasses import dataclass
from datetime import date
from typing import Sequence, Optional
import math

import numpy as np

from quantpricer.core.enums import DayCountConvention
from quantpricer.core.conventions import DayCount
from quantpricer.core.constants import RECOVERY_RATES
from quantpricer.curves.base import Curve
from quantpricer.curves.interpolation import create_interpolator


@dataclass
class CreditCurvePoint:
    """
    A single point on a credit curve.
    """
    date: date
    time: float
    survival_probability: float
    hazard_rate: float


class CreditCurve(Curve):
    """
    Credit curve based on intensity/hazard rate model.

    Stores survival probabilities S(t) and provides:
    - Survival probabilities
    - Default probabilities
    - Hazard rates (instantaneous default intensity)
    - Forward default probabilities

    The curve can be constructed from:
    - Survival probabilities directly
    - Hazard rates
    - CDS spreads (via bootstrapping)
    """

    def __init__(
        self,
        reference_date: date,
        times: Sequence[float],
        survival_probabilities: Sequence[float],
        day_count: DayCountConvention = DayCountConvention.ACT_365_FIXED,
        interpolation: str = "log_linear",
        name: str = "",
        recovery_rate: float = RECOVERY_RATES.DEFAULT,
    ):
        """
        Initialize a credit curve.

        Args:
            reference_date: Curve reference date (t=0)
            times: Pillar times in years
            survival_probabilities: Survival probabilities at pillar times
            day_count: Day count convention
            interpolation: Interpolation method for survival probabilities
            name: Optional curve name
            recovery_rate: Assumed recovery rate (default from RECOVERY_RATES.DEFAULT)
        """
        super().__init__(reference_date, day_count)

        if len(times) != len(survival_probabilities):
            raise ValueError("times and survival_probabilities must have same length")

        # Store as numpy arrays
        self._times = np.array(times, dtype=float)
        self._survival_probs = np.array(survival_probabilities, dtype=float)
        self._name = name
        self._recovery_rate = recovery_rate

        # Ensure times are sorted
        sort_idx = np.argsort(self._times)
        self._times = self._times[sort_idx]
        self._survival_probs = self._survival_probs[sort_idx]

        # Prepend t=0, S(0)=1 if not present
        if len(self._times) == 0 or self._times[0] > 0:
            self._times = np.concatenate([[0.0], self._times])
            self._survival_probs = np.concatenate([[1.0], self._survival_probs])

        # Validate survival probabilities
        if np.any(self._survival_probs < 0) or np.any(self._survival_probs > 1):
            raise ValueError("Survival probabilities must be in [0, 1]")

        # Build interpolator (log-linear on survival probs = piecewise constant hazard)
        self._interpolation_method = interpolation
        self._interpolator = create_interpolator(
            interpolation, self._times, self._survival_probs
        )

    @property
    def name(self) -> str:
        """Curve name."""
        return self._name

    @property
    def recovery_rate(self) -> float:
        """Recovery rate assumption."""
        return self._recovery_rate

    @property
    def hazard_rate(self) -> float:
        """
        Average hazard rate (instantaneous default intensity).

        For a flat curve, this is the constant hazard rate.
        For non-flat curves, this is an approximation at t=1.
        """
        return self.hazard_rate_t(1.0)

    @classmethod
    def from_hazard_rates(
        cls,
        reference_date: date,
        times: Sequence[float],
        hazard_rates: Sequence[float],
        day_count: DayCountConvention = DayCountConvention.ACT_365_FIXED,
        interpolation: str = "log_linear",
        name: str = "",
        recovery_rate: float = RECOVERY_RATES.DEFAULT,
    ) -> "CreditCurve":
        """
        Create a credit curve from piecewise constant hazard rates.

        Args:
            reference_date: Curve reference date
            times: Pillar times (end of each hazard rate period)
            hazard_rates: Hazard rates for each period
            day_count: Day count convention
            interpolation: Interpolation method
            name: Optional curve name
            recovery_rate: Recovery rate assumption

        Returns:
            CreditCurve instance
        """
        times = np.array(times, dtype=float)
        rates = np.array(hazard_rates, dtype=float)

        # Compute survival probabilities from piecewise constant hazard rates
        # S(t) = exp(-∫₀ᵗ λ(s)ds) = exp(-Σ λᵢ * Δtᵢ)
        survival_probs = np.zeros_like(times)
        cumulative_hazard = 0.0
        prev_t = 0.0

        for i, (t, h) in enumerate(zip(times, rates)):
            cumulative_hazard += h * (t - prev_t)
            survival_probs[i] = math.exp(-cumulative_hazard)
            prev_t = t

        return cls(
            reference_date=reference_date,
            times=times,
            survival_probabilities=survival_probs,
            day_count=day_count,
            interpolation=interpolation,
            name=name,
            recovery_rate=recovery_rate,
        )

    @classmethod
    def flat(
        cls,
        reference_date: date,
        hazard_rate: float,
        max_time: float = 30.0,
        day_count: DayCountConvention = DayCountConvention.ACT_365_FIXED,
        name: str = "Flat",
        recovery_rate: float = RECOVERY_RATES.DEFAULT,
    ) -> "CreditCurve":
        """
        Create a flat hazard rate credit curve.

        Args:
            reference_date: Curve reference date
            hazard_rate: Constant hazard rate
            max_time: Maximum time for the curve
            day_count: Day count convention
            name: Optional curve name
            recovery_rate: Recovery rate assumption

        Returns:
            CreditCurve with constant hazard rate
        """
        times = [max_time]
        rates = [hazard_rate]

        return cls.from_hazard_rates(
            reference_date=reference_date,
            times=times,
            hazard_rates=rates,
            day_count=day_count,
            interpolation="log_linear",
            name=name,
            recovery_rate=recovery_rate,
        )

    @classmethod
    def from_pd(
        cls,
        reference_date: date,
        annual_pd: float,
        recovery_rate: float = RECOVERY_RATES.DEFAULT,
        max_time: float = 30.0,
        day_count: DayCountConvention = DayCountConvention.ACT_365_FIXED,
        name: str = "",
    ) -> "CreditCurve":
        """
        Create a flat credit curve from annual probability of default.

        Converts annual PD to hazard rate: h = -ln(1 - PD)

        Args:
            reference_date: Curve reference date
            annual_pd: Annual probability of default (e.g., 0.02 for 2%)
            recovery_rate: Recovery rate assumption
            max_time: Maximum time for the curve
            day_count: Day count convention
            name: Optional curve name

        Returns:
            CreditCurve with constant hazard rate implied by PD
        """
        if annual_pd > 1.0:
            raise ValueError(f"Annual PD must be <= 1.0, got {annual_pd}")
        elif annual_pd < 0.0:
            raise ValueError(f"Annual PD must be >= 0.0, got {annual_pd}")
        elif annual_pd == 0.0:
            hazard_rate = 0.0
        elif annual_pd >= 1.0 - 1e-10:
            # PD very close to or equal to 1.0 - use capped high hazard rate
            # hazard_rate of 10 gives survival probability of ~0.00005 at t=1
            hazard_rate = 10.0
        else:
            hazard_rate = -math.log(1 - annual_pd)

        return cls.flat(
            reference_date=reference_date,
            hazard_rate=hazard_rate,
            max_time=max_time,
            day_count=day_count,
            name=name or f"PD_{annual_pd*100:.2f}pct",
            recovery_rate=recovery_rate,
        )

    @classmethod
    def from_spread(
        cls,
        reference_date: date,
        spread: float,
        recovery_rate: float = RECOVERY_RATES.DEFAULT,
        max_time: float = 30.0,
        day_count: DayCountConvention = DayCountConvention.ACT_365_FIXED,
        name: str = "",
    ) -> "CreditCurve":
        """
        Create a flat credit curve from a CDS spread.

        Uses the approximation: hazard_rate ≈ spread / (1 - recovery_rate)

        Args:
            reference_date: Curve reference date
            spread: CDS spread (e.g., 0.01 for 100bp)
            recovery_rate: Recovery rate assumption
            max_time: Maximum time for the curve
            day_count: Day count convention
            name: Optional curve name

        Returns:
            CreditCurve
        """
        # Validate recovery rate
        if recovery_rate >= 1.0:
            raise ValueError(f"Recovery rate must be < 1.0, got {recovery_rate}")
        if recovery_rate < 0.0:
            raise ValueError(f"Recovery rate must be >= 0.0, got {recovery_rate}")

        # Approximate hazard rate from spread
        hazard_rate = spread / (1 - recovery_rate)

        return cls.flat(
            reference_date=reference_date,
            hazard_rate=hazard_rate,
            max_time=max_time,
            day_count=day_count,
            name=name or f"Spread_{int(spread*10000)}bp",
            recovery_rate=recovery_rate,
        )

    def survival_probability(self, d: date) -> float:
        """
        Get survival probability for a date.

        Args:
            d: Target date

        Returns:
            P(τ > T) = probability of no default by date d
        """
        t = DayCount.year_fraction(self.reference_date, d, self.day_count)
        return self.survival_probability_t(t)

    def survival_probability_t(self, t: float) -> float:
        """
        Get survival probability for a time.

        Args:
            t: Time in years from reference date

        Returns:
            S(t) = P(τ > t)
        """
        if t <= 0:
            return 1.0
        return max(0.0, min(1.0, self._interpolator(t)))

    def default_probability(self, d: date) -> float:
        """
        Get cumulative default probability for a date.

        Args:
            d: Target date

        Returns:
            Q(t) = P(τ ≤ T) = 1 - S(T)
        """
        return 1.0 - self.survival_probability(d)

    def default_probability_t(self, t: float) -> float:
        """
        Get cumulative default probability for a time.

        Args:
            t: Time in years

        Returns:
            Q(t) = 1 - S(t)
        """
        return 1.0 - self.survival_probability_t(t)

    def forward_default_probability(self, t1: float, t2: float) -> float:
        """
        Get forward default probability between two times.

        Also known as marginal default probability.

        Args:
            t1: Start time
            t2: End time

        Returns:
            P(t1 < τ ≤ t2 | τ > t1) = conditional probability of default
        """
        if t2 <= t1:
            return 0.0

        s1 = self.survival_probability_t(t1)
        s2 = self.survival_probability_t(t2)

        if s1 <= 0:
            return 0.0

        return (s1 - s2) / s1

    # Alias for loan pricing terminology
    marginal_default_probability = forward_default_probability

    def expected_loss(self, exposure: float, t: float) -> float:
        """
        Calculate expected loss to time t.

        EL = PD(t) × LGD × Exposure

        Args:
            exposure: Exposure at default (EAD)
            t: Time horizon in years

        Returns:
            Expected loss amount
        """
        pd = self.default_probability_t(t)
        lgd = 1 - self._recovery_rate
        return pd * lgd * exposure

    def expected_loss_rate(self, t: float = 1.0) -> float:
        """
        Calculate expected loss as annual rate/spread.

        EL rate = PD(t) × LGD

        Args:
            t: Time horizon in years (default 1 year)

        Returns:
            Expected loss rate (can be used as credit spread proxy)
        """
        pd = self.default_probability_t(t)
        lgd = 1 - self._recovery_rate
        return pd * lgd

    def hazard_rate_t(self, t: float) -> float:
        """
        Get instantaneous hazard rate at time t.

        The hazard rate is: λ(t) = -d/dt ln(S(t))

        Args:
            t: Time in years

        Returns:
            Instantaneous hazard rate
        """
        epsilon = 1e-6
        t_plus = t + epsilon
        t_minus = max(0.0, t - epsilon)

        s_plus = max(1e-15, self.survival_probability_t(t_plus))
        s_minus = max(1e-15, self.survival_probability_t(t_minus))

        if s_plus <= 1e-15 or s_minus <= 1e-15:
            return 0.0

        # Guard against division by zero when t_plus == t_minus
        denominator = t_plus - t_minus
        if denominator <= 1e-15:
            return 0.0

        # λ(t) = -d/dt ln(S(t)) ≈ -(ln(S(t+ε)) - ln(S(t-ε))) / (2ε)
        return -(math.log(s_plus) - math.log(s_minus)) / denominator

    def discount_factor(self, d: date) -> float:
        """
        Get risky discount factor (survival probability).

        IMPORTANT: This returns the SURVIVAL PROBABILITY, not a risk-free
        discount factor. The CreditCurve implements the Curve interface for
        polymorphic use, but the semantic meaning differs:

        - DiscountCurve.discount_factor() -> risk-free P(0,T)
        - CreditCurve.discount_factor() -> survival probability S(T)

        For explicit semantics, use survival_probability() instead.

        Returns:
            Survival probability S(T) where T is time to date d
        """
        return self.survival_probability(d)

    def discount_factor_t(self, t: float) -> float:
        """
        Get risky discount factor (survival probability) for a time.

        IMPORTANT: Returns survival probability, not risk-free discount factor.
        See discount_factor() for details.

        Returns:
            Survival probability S(t)
        """
        return self.survival_probability_t(t)

    def risky_discount_factor(self, d: date) -> float:
        """
        Explicit alias for survival probability.

        Use this method when you want to make it clear you're working with
        survival probabilities rather than risk-free discount factors.

        Returns:
            Survival probability S(T)
        """
        return self.survival_probability(d)

    def risky_discount_factor_t(self, t: float) -> float:
        """
        Explicit alias for survival probability at time t.

        Returns:
            Survival probability S(t)
        """
        return self.survival_probability_t(t)

    def shift_parallel(self, basis_points: float) -> "CreditCurve":
        """
        Create a parallel-shifted credit curve.

        Shifts all hazard rates by the specified amount.

        Args:
            basis_points: Shift in basis points (1bp = 0.0001)

        Returns:
            New shifted CreditCurve
        """
        shift = basis_points / 10000.0

        # Compute average hazard rates, shift them, recompute survival probs.
        # Note: shift is applied to average hazard rates, not piecewise instantaneous rates.
        new_survival_probs = []

        for t, s in zip(self._times, self._survival_probs):
            if t <= 0:
                new_survival_probs.append(1.0)
                continue

            # Original cumulative hazard up to t
            if s > 1e-15:
                orig_cumulative = -math.log(s)
            else:
                # Very small or non-positive survival probability indicates extreme credit risk
                # Use a capped value for numerical stability
                import warnings
                warnings.warn(f"Non-positive survival probability {s} at t={t}, using capped cumulative hazard")
                orig_cumulative = 15.0  # Corresponds to extremely high default probability

            # Original average hazard rate
            orig_avg_hazard = orig_cumulative / t

            # Shifted hazard rate
            new_avg_hazard = max(0.0, orig_avg_hazard + shift)

            # New survival probability
            new_s = math.exp(-new_avg_hazard * t)
            new_survival_probs.append(new_s)

        return CreditCurve(
            reference_date=self.reference_date,
            times=self._times[1:],  # Skip t=0
            survival_probabilities=new_survival_probs[1:],
            day_count=self.day_count,
            interpolation=self._interpolation_method,
            name=f"{self._name}_shifted_{basis_points}bp",
            recovery_rate=self._recovery_rate,
        )

    def pillar_points(self) -> list[CreditCurvePoint]:
        """Get all pillar points with their data."""
        from datetime import timedelta

        points = []
        for t, s in zip(self._times, self._survival_probs):
            days = int(t * 365)
            d = self.reference_date + timedelta(days=days)

            h = self.hazard_rate_t(t) if t > 0 else 0.0

            points.append(CreditCurvePoint(
                date=d,
                time=t,
                survival_probability=s,
                hazard_rate=h,
            ))

        return points

    def times(self) -> Sequence[float]:
        """Return pillar times."""
        return self._times.tolist()

    def survival_probabilities(self) -> Sequence[float]:
        """Return survival probabilities at pillar times."""
        return self._survival_probs.tolist()

    def cumulative_hazard(self, t: float) -> float:
        """
        Get cumulative hazard (integrated hazard rate) at time t.

        Cumulative hazard is defined as:
            Λ(t) = ∫₀ᵗ λ(s)ds = -ln(S(t))

        This represents the total accumulated default intensity from
        time 0 to time t.

        Args:
            t: Time in years

        Returns:
            Cumulative hazard Λ(t)
        """
        if t <= 0:
            return 0.0

        s = self.survival_probability_t(t)
        if s <= 0:
            return 10.0  # Cap for numerical stability

        return -math.log(s)

    def forward_hazard_rate(self, t1: float, t2: float) -> float:
        """
        Get forward hazard rate between two times.

        The forward hazard rate is the average hazard rate over
        the interval [t1, t2]: ``λ(t1, t2) = (Λ(t2) - Λ(t1)) / (t2 - t1)``

        This is useful for:
        - Forward default probability calculations
        - Pricing forward-starting credit derivatives
        - Credit curve interpolation analysis

        Args:
            t1: Start time in years
            t2: End time in years

        Returns:
            Forward hazard rate over [t1, t2]
        """
        if t2 <= t1:
            return 0.0

        # Using cumulative hazards
        lambda_1 = self.cumulative_hazard(t1)
        lambda_2 = self.cumulative_hazard(t2)

        return (lambda_2 - lambda_1) / (t2 - t1)

    def shift_term(
        self,
        tenor: float,
        basis_points: float,
        spread_to_neighbors: bool = True,
    ) -> "CreditCurve":
        """
        Create a credit curve with a specific tenor shifted.

        This is useful for:
        - Calculating tenor-specific sensitivities (key rate risk)
        - Scenario analysis on specific maturities
        - Curve steepening/flattening analysis

        Args:
            tenor: Time in years to shift (e.g., 5.0 for 5Y)
            basis_points: Shift in basis points (1bp = 0.0001)
            spread_to_neighbors: If True, smoothly spread shift to neighbors.
                               If False, only shift the exact tenor if present.

        Returns:
            New CreditCurve with shifted tenor

        Example:
            >>> shifted = curve.shift_term(5.0, 10)  # +10bp at 5Y
        """
        import numpy as np

        shift = basis_points / 10000.0

        # Compute current cumulative hazards at each pillar
        cumulative_hazards = []
        for t in self._times:
            cumulative_hazards.append(self.cumulative_hazard(t))

        # Create weight function for the shift
        # Weight is 1 at tenor, decays to neighbors
        weights = np.zeros(len(self._times))
        for i, t in enumerate(self._times):
            if t <= 0:
                continue
            if spread_to_neighbors:
                # Gaussian-like weight centered on tenor
                # Width of 1 year, so shift affects ~2 years on each side
                sigma = 1.0
                weights[i] = np.exp(-0.5 * ((t - tenor) / sigma) ** 2)
            else:
                # Only exact match (with tolerance)
                if abs(t - tenor) < 0.01:
                    weights[i] = 1.0

        # Apply weighted shift to cumulative hazards
        new_cumulative_hazards = []
        for i, (ch, w) in enumerate(zip(cumulative_hazards, weights)):
            if self._times[i] <= 0:
                new_cumulative_hazards.append(0.0)
            else:
                # Shift the average hazard rate
                avg_hazard = ch / self._times[i] if self._times[i] > 0 else 0
                new_avg_hazard = max(0.0, avg_hazard + shift * w)
                new_cumulative_hazards.append(new_avg_hazard * self._times[i])

        # Convert cumulative hazards back to survival probabilities
        new_survival_probs = []
        for ch in new_cumulative_hazards:
            new_survival_probs.append(np.exp(-ch))

        return CreditCurve(
            reference_date=self.reference_date,
            times=self._times[1:],  # Skip t=0
            survival_probabilities=new_survival_probs[1:],
            day_count=self.day_count,
            interpolation=self._interpolation_method,
            name=f"{self._name}_shifted_{tenor}Y_{basis_points}bp",
            recovery_rate=self._recovery_rate,
        )

    def __repr__(self) -> str:
        n_points = len(self._times)
        max_t = self._times[-1] if n_points > 0 else 0
        return (
            f"CreditCurve(name='{self._name}', "
            f"ref_date={self.reference_date}, "
            f"recovery={self._recovery_rate:.0%}, "
            f"n_points={n_points}, max_time={max_t:.1f}y)"
        )
