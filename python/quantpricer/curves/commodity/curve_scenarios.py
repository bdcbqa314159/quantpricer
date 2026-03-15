"""
Curve Scenario Generation Module.

Provides scenario generation for commodity forward curves:
- Parallel shifts
- Twist (steepening/flattening)
- Butterfly (curvature)
- Historical scenarios
- Monte Carlo scenarios
- PCA-based scenarios

Key features:
- Standard curve stress scenarios
- Historical scenario replay
- Correlation-aware scenario generation
- Integration with risk calculations

Example:
    >>> from quantpricer.curves.commodity import (
    ...     CurveScenarioGenerator,
    ...     ScenarioType,
    ... )
    >>>
    >>> generator = CurveScenarioGenerator(base_curve=forward_curve)
    >>> scenarios = generator.generate_standard_scenarios()
    >>> for name, curve in scenarios.items():
    ...     print(f"{name}: Front={curve[0]:.2f}, Back={curve[-1]:.2f}")

References:
    - Clewlow & Strickland "Energy Derivatives"
    - Jamshidian "Principal Component Analysis"
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from enum import Enum
from typing import Callable, Dict, List, Optional, Sequence, Tuple, TYPE_CHECKING

import numpy as np

from quantpricer.core.repr import ReprMixin

if TYPE_CHECKING:
    from quantpricer.numerics.linalg import LinearAlgebraSolver


class ScenarioType(Enum):
    """Type of curve scenario."""
    PARALLEL = "parallel"               # Parallel shift
    TWIST = "twist"                     # Steepening/flattening
    BUTTERFLY = "butterfly"             # Curvature change
    SEASONAL = "seasonal"               # Seasonal shock
    HISTORICAL = "historical"           # Historical replay
    PCA = "pca"                         # PCA-based
    MONTE_CARLO = "monte_carlo"         # MC simulation


class ShockDirection(Enum):
    """Direction of shock."""
    UP = "up"
    DOWN = "down"
    BOTH = "both"


@dataclass(frozen=True, repr=False)
class CurveShock(ReprMixin):
    """
    Definition of a curve shock.
    """
    _repr_fields_compact = ('name', 'scenario_type', 'magnitude')

    name: str
    scenario_type: ScenarioType
    magnitude: float                    # Size of shock
    direction: ShockDirection = ShockDirection.BOTH

    # Tenor-specific (for twist/butterfly)
    front_shock: float = 0.0
    back_shock: float = 0.0
    belly_shock: float = 0.0

    # Description
    description: str = ""


@dataclass(repr=False)
class CurveScenario(ReprMixin):
    """
    A realized curve scenario.
    """
    _repr_fields_compact = ('name', 'scenario_type', 'parallel_shift')

    name: str
    scenario_type: ScenarioType

    # Shocked curve
    expiries: np.ndarray = field(default_factory=lambda: np.array([]))
    prices: np.ndarray = field(default_factory=lambda: np.array([]))

    # Shock statistics
    parallel_shift: float = 0.0         # Average shift
    twist_amount: float = 0.0           # Back - Front shift
    curvature_change: float = 0.0       # Butterfly metric

    # Probability/weight
    probability: float = 1.0
    weight: float = 1.0

    def get_price(self, expiry: float) -> float:
        """Get price at expiry via linear interpolation."""
        if len(self.expiries) == 0:
            return 0.0

        idx = np.searchsorted(self.expiries, expiry)
        if idx == 0:
            return float(self.prices[0])
        if idx >= len(self.expiries):
            return float(self.prices[-1])

        t0, t1 = self.expiries[idx - 1], self.expiries[idx]
        p0, p1 = self.prices[idx - 1], self.prices[idx]

        # Guard against division by zero when t1 == t0
        if abs(t1 - t0) < 1e-12:
            return float(p0)

        alpha = (expiry - t0) / (t1 - t0)
        return float(p0 + alpha * (p1 - p0))


@dataclass(repr=False)
class ScenarioSet(ReprMixin):
    """
    A set of curve scenarios.
    """
    _repr_fields_compact = ('name', 'num_scenarios')

    name: str
    scenarios: List[CurveScenario] = field(default_factory=list)
    base_curve_expiries: np.ndarray = field(default_factory=lambda: np.array([]))
    base_curve_prices: np.ndarray = field(default_factory=lambda: np.array([]))

    @property
    def num_scenarios(self) -> int:
        return len(self.scenarios)

    def get_scenario(self, name: str) -> Optional[CurveScenario]:
        """Get scenario by name."""
        for s in self.scenarios:
            if s.name == name:
                return s
        return None


class CurveScenarioGenerator:
    """
    Generator for commodity curve scenarios.

    Creates stress scenarios for forward curves using various methods.

    Example:
        >>> generator = CurveScenarioGenerator(
        ...     base_expiries=[0.25, 0.5, 1.0, 2.0],
        ...     base_prices=[75.0, 74.0, 72.0, 70.0],
        ... )
        >>>
        >>> # Standard scenarios
        >>> std_scenarios = generator.generate_standard_scenarios()
        >>>
        >>> # Custom parallel shift
        >>> up_10 = generator.parallel_shift(magnitude=10.0)
    """

    def __init__(
        self,
        base_expiries: Sequence[float],
        base_prices: Sequence[float],
        commodity: str = "COMMODITY",
        linalg: Optional["LinearAlgebraSolver"] = None,
    ):
        """
        Initialize generator.

        Args:
            base_expiries: Base curve expiries
            base_prices: Base curve prices
            commodity: Commodity identifier
            linalg: Linear algebra backend (default: scipy)
        """
        from quantpricer.numerics.linalg import get_default_linalg_backend

        self.base_expiries = np.array(base_expiries)
        self.base_prices = np.array(base_prices)
        self.commodity = commodity
        self._linalg = linalg or get_default_linalg_backend()

    def generate_standard_scenarios(
        self,
        parallel_shock: float = 5.0,
        twist_shock: float = 3.0,
        butterfly_shock: float = 2.0,
    ) -> ScenarioSet:
        """
        Generate standard curve scenarios.

        Includes:
        - Parallel up/down
        - Twist (steepen/flatten)
        - Butterfly (positive/negative curvature)

        Args:
            parallel_shock: Size of parallel shift
            twist_shock: Size of twist at extremes
            butterfly_shock: Size of butterfly shock

        Returns:
            ScenarioSet with standard scenarios
        """
        scenarios = []

        # Parallel shifts
        scenarios.append(self.parallel_shift(parallel_shock, "Parallel +"))
        scenarios.append(self.parallel_shift(-parallel_shock, "Parallel -"))

        # Twist
        scenarios.append(self.twist(twist_shock, "Steepen"))
        scenarios.append(self.twist(-twist_shock, "Flatten"))

        # Butterfly
        scenarios.append(self.butterfly(butterfly_shock, "Positive Curve"))
        scenarios.append(self.butterfly(-butterfly_shock, "Negative Curve"))

        # Base case
        scenarios.append(CurveScenario(
            name="Base",
            scenario_type=ScenarioType.PARALLEL,
            expiries=self.base_expiries.copy(),
            prices=self.base_prices.copy(),
            parallel_shift=0.0,
        ))

        return ScenarioSet(
            name="Standard Scenarios",
            scenarios=scenarios,
            base_curve_expiries=self.base_expiries,
            base_curve_prices=self.base_prices,
        )

    def parallel_shift(
        self,
        magnitude: float,
        name: Optional[str] = None,
    ) -> CurveScenario:
        """
        Create parallel shift scenario.

        All tenors shift by the same amount.

        Args:
            magnitude: Shift amount ($ per unit)
            name: Scenario name

        Returns:
            CurveScenario
        """
        name = name or f"Parallel {magnitude:+.2f}"
        shifted_prices = self.base_prices + magnitude

        return CurveScenario(
            name=name,
            scenario_type=ScenarioType.PARALLEL,
            expiries=self.base_expiries.copy(),
            prices=shifted_prices,
            parallel_shift=magnitude,
        )

    def twist(
        self,
        magnitude: float,
        name: Optional[str] = None,
    ) -> CurveScenario:
        """
        Create twist (steepening/flattening) scenario.

        Front moves opposite to back. Zero impact at mid-curve.

        Args:
            magnitude: Twist amount (positive = steepen)
            name: Scenario name

        Returns:
            CurveScenario
        """
        name = name or f"Twist {magnitude:+.2f}"

        # Linear twist: front gets -magnitude/2, back gets +magnitude/2
        n = len(self.base_expiries)
        twist_factors = np.linspace(-0.5, 0.5, n)
        shifts = twist_factors * magnitude

        shifted_prices = self.base_prices + shifts

        return CurveScenario(
            name=name,
            scenario_type=ScenarioType.TWIST,
            expiries=self.base_expiries.copy(),
            prices=shifted_prices,
            twist_amount=magnitude,
        )

    def butterfly(
        self,
        magnitude: float,
        name: Optional[str] = None,
    ) -> CurveScenario:
        """
        Create butterfly (curvature) scenario.

        Belly moves opposite to wings. Zero impact at front and back.

        Args:
            magnitude: Butterfly amount (positive = belly up)
            name: Scenario name

        Returns:
            CurveScenario
        """
        name = name or f"Butterfly {magnitude:+.2f}"

        # Parabolic shape: max at belly, zero at wings
        n = len(self.base_expiries)
        t = np.linspace(-1, 1, n)
        butterfly_factors = 1 - t ** 2  # Parabola
        shifts = butterfly_factors * magnitude

        shifted_prices = self.base_prices + shifts

        return CurveScenario(
            name=name,
            scenario_type=ScenarioType.BUTTERFLY,
            expiries=self.base_expiries.copy(),
            prices=shifted_prices,
            curvature_change=magnitude,
        )

    def custom_shock(
        self,
        shock_vector: Sequence[float],
        name: str = "Custom",
    ) -> CurveScenario:
        """
        Create custom shock scenario.

        Args:
            shock_vector: Shock at each tenor
            name: Scenario name

        Returns:
            CurveScenario
        """
        shock_arr = np.array(shock_vector)
        if len(shock_arr) != len(self.base_expiries):
            raise ValueError("Shock vector must match curve length")

        shifted_prices = self.base_prices + shock_arr

        return CurveScenario(
            name=name,
            scenario_type=ScenarioType.PARALLEL,
            expiries=self.base_expiries.copy(),
            prices=shifted_prices,
            parallel_shift=np.mean(shock_arr),
        )

    def seasonal_shock(
        self,
        month_shocks: Dict[int, float],
        reference_date: date,
        name: str = "Seasonal",
    ) -> CurveScenario:
        """
        Create seasonal shock scenario.

        Args:
            month_shocks: Dict of month (1-12) -> shock
            reference_date: Reference date for month calculation
            name: Scenario name

        Returns:
            CurveScenario
        """
        from datetime import timedelta

        shifts = []
        for exp in self.base_expiries:
            expiry_date = reference_date + timedelta(days=int(exp * 365))
            month = expiry_date.month
            shifts.append(month_shocks.get(month, 0.0))

        shifted_prices = self.base_prices + np.array(shifts)

        return CurveScenario(
            name=name,
            scenario_type=ScenarioType.SEASONAL,
            expiries=self.base_expiries.copy(),
            prices=shifted_prices,
        )

    def generate_pca_scenarios(
        self,
        historical_curves: np.ndarray,
        n_components: int = 3,
        n_std: float = 2.0,
    ) -> ScenarioSet:
        """
        Generate PCA-based scenarios.

        Uses principal component analysis on historical curve changes.

        Args:
            historical_curves: Historical curve data (n_days, n_tenors)
            n_components: Number of PCA components to use
            n_std: Number of standard deviations for shock

        Returns:
            ScenarioSet with PCA scenarios
        """
        # Calculate curve changes
        changes = np.diff(historical_curves, axis=0)

        # Covariance matrix
        cov = np.cov(changes, rowvar=False)

        # Eigendecomposition
        eigenvalues, eigenvectors = self._linalg.eigh(cov)

        # Sort by eigenvalue (descending)
        idx = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[idx]
        eigenvectors = eigenvectors[:, idx]

        scenarios = []

        for i in range(min(n_components, len(eigenvalues))):
            component = eigenvectors[:, i]
            std = np.sqrt(eigenvalues[i])

            # Up scenario
            shock = component * std * n_std
            up_prices = self.base_prices + shock

            scenarios.append(CurveScenario(
                name=f"PC{i + 1} +{n_std:.0f}σ",
                scenario_type=ScenarioType.PCA,
                expiries=self.base_expiries.copy(),
                prices=up_prices,
                parallel_shift=np.mean(shock),
            ))

            # Down scenario
            down_prices = self.base_prices - shock

            scenarios.append(CurveScenario(
                name=f"PC{i + 1} -{n_std:.0f}σ",
                scenario_type=ScenarioType.PCA,
                expiries=self.base_expiries.copy(),
                prices=down_prices,
                parallel_shift=-np.mean(shock),
            ))

        return ScenarioSet(
            name="PCA Scenarios",
            scenarios=scenarios,
            base_curve_expiries=self.base_expiries,
            base_curve_prices=self.base_prices,
        )

    def generate_monte_carlo(
        self,
        volatility: float,
        correlation: float = 0.9,
        n_scenarios: int = 1000,
        horizon_days: int = 1,
        seed: Optional[int] = None,
    ) -> ScenarioSet:
        """
        Generate Monte Carlo curve scenarios.

        Args:
            volatility: Annualized volatility
            correlation: Correlation between adjacent tenors
            n_scenarios: Number of scenarios
            horizon_days: Time horizon
            seed: Random seed

        Returns:
            ScenarioSet with MC scenarios
        """
        rng = np.random.default_rng(seed)
        n = len(self.base_expiries)

        # Build correlation matrix
        corr = np.eye(n)
        for i in range(n):
            for j in range(n):
                if i != j:
                    corr[i, j] = correlation ** abs(i - j)

        # Cholesky decomposition
        L = self._linalg.cholesky(corr, lower=True)

        # Time factor
        dt = horizon_days / 252
        vol_factor = volatility * np.sqrt(dt)

        scenarios = []

        for i in range(n_scenarios):
            # Generate correlated shocks
            z = rng.standard_normal(n)
            correlated_z = L @ z

            # Price shocks (percentage)
            shocks = correlated_z * vol_factor * self.base_prices

            scenario = CurveScenario(
                name=f"MC_{i + 1}",
                scenario_type=ScenarioType.MONTE_CARLO,
                expiries=self.base_expiries.copy(),
                prices=self.base_prices + shocks,
                parallel_shift=np.mean(shocks),
                probability=1.0 / n_scenarios,
            )
            scenarios.append(scenario)

        return ScenarioSet(
            name="Monte Carlo Scenarios",
            scenarios=scenarios,
            base_curve_expiries=self.base_expiries,
            base_curve_prices=self.base_prices,
        )

    def historical_replay(
        self,
        historical_curves: np.ndarray,
        lookback_days: int = 252,
    ) -> ScenarioSet:
        """
        Generate scenarios from historical curve changes.

        Args:
            historical_curves: Historical curve data
            lookback_days: Number of days to include

        Returns:
            ScenarioSet with historical scenarios
        """
        n_days = min(lookback_days, len(historical_curves) - 1)

        # Calculate daily changes
        changes = np.diff(historical_curves, axis=0)[-n_days:]

        scenarios = []

        for i, change in enumerate(changes):
            scenario = CurveScenario(
                name=f"Hist_D-{n_days - i}",
                scenario_type=ScenarioType.HISTORICAL,
                expiries=self.base_expiries.copy(),
                prices=self.base_prices + change,
                parallel_shift=np.mean(change),
                probability=1.0 / n_days,
            )
            scenarios.append(scenario)

        return ScenarioSet(
            name="Historical Scenarios",
            scenarios=scenarios,
            base_curve_expiries=self.base_expiries,
            base_curve_prices=self.base_prices,
        )


def generate_curve_scenarios(
    expiries: Sequence[float],
    prices: Sequence[float],
    parallel_shock: float = 5.0,
    twist_shock: float = 3.0,
) -> Dict[str, np.ndarray]:
    """
    Convenience function to generate standard scenarios.

    Args:
        expiries: Base curve expiries
        prices: Base curve prices
        parallel_shock: Parallel shift size
        twist_shock: Twist size

    Returns:
        Dict of scenario_name -> prices
    """
    generator = CurveScenarioGenerator(expiries, prices)
    scenario_set = generator.generate_standard_scenarios(
        parallel_shock=parallel_shock,
        twist_shock=twist_shock,
    )

    return {s.name: s.prices for s in scenario_set.scenarios}
