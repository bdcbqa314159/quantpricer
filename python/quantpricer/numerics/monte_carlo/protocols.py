"""
Protocol definitions for Monte Carlo simulation.

Defines the core interfaces (Protocols) that all MC components must implement,
enabling flexible swapping of implementations.

Protocols:
- PathGenerator: Generates price/rate paths for different dynamics
- MonteCarloEngine: Combines path generation with pricing logic
- VarianceReduction: Variance reduction techniques
"""

from typing import Any, Callable, Dict, Optional, Protocol, Tuple, TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from quantpricer.numerics.monte_carlo.config import MonteCarloConfig
    from quantpricer.numerics.monte_carlo.results import MonteCarloResult
    from quantpricer.core.types import SimulationPaths


class PathGenerator(Protocol):
    """
    Protocol for stochastic path generation.

    Implementations generate price/rate paths for different dynamics:
    - GBM (geometric Brownian motion)
    - Heston (stochastic volatility)
    - LocalVol (deterministic volatility function)
    - JumpDiffusion (Merton, Kou, Bates)
    - MultiAsset (correlated assets)

    Example:
        >>> gen = get_path_generator('heston',
        ...     spot=100, v0=0.04, kappa=2.0, theta=0.04,
        ...     xi=0.3, rho=-0.7, r=0.05
        ... )
        >>> paths = gen.generate(T=1.0, n_paths=10000, n_steps=252, rng=rng)
        >>> terminal = gen.generate_terminal(T=1.0, n_paths=10000, rng=rng)
    """

    @property
    def dynamics_type(self) -> str:
        """
        Type of dynamics (gbm, heston, local_vol, merton, etc.).

        Used for identification and logging.
        """
        ...

    @property
    def spot(self) -> float:
        """Initial spot price."""
        ...

    def generate(
        self,
        T: float,
        n_paths: int,
        n_steps: int,
        rng: np.random.Generator,
        antithetic: bool = False,
    ) -> "SimulationPaths":
        """
        Generate price paths.

        Args:
            T: Time horizon in years
            n_paths: Number of paths to simulate
            n_steps: Number of time steps
            rng: NumPy random generator for reproducibility
            antithetic: Use antithetic variates

        Returns:
            SimulationPaths container with paths, times, and metadata
        """
        ...

    def generate_terminal(
        self,
        T: float,
        n_paths: int,
        rng: np.random.Generator,
        antithetic: bool = False,
    ) -> np.ndarray:
        """
        Generate terminal values only (efficient for European options).

        For path-independent payoffs, this is more efficient than
        generating full paths.

        Args:
            T: Time horizon in years
            n_paths: Number of paths
            rng: NumPy random generator
            antithetic: Use antithetic variates

        Returns:
            Array of terminal spot values [n_paths]
        """
        ...


class MonteCarloEngine(Protocol):
    """
    Protocol for Monte Carlo pricing engines.

    Combines path generation with pricing logic, handling variance
    reduction and statistics computation.

    Example:
        >>> engine = get_mc_engine('standard', MonteCarloConfig(n_paths=50000))
        >>> result = engine.price(payoff, path_gen, T=1.0, df=0.95)
        >>> print(f"Price: {result.value:.4f} +/- {result.std_error:.4f}")
    """

    @property
    def config(self) -> "MonteCarloConfig":
        """Engine configuration."""
        ...

    def price(
        self,
        payoff: Callable[["SimulationPaths"], np.ndarray],
        path_generator: PathGenerator,
        T: float,
        discount_factor: float,
    ) -> "MonteCarloResult":
        """
        Price a derivative using Monte Carlo.

        Args:
            payoff: Function mapping paths to payoffs [n_paths]
            path_generator: Dynamics for path simulation
            T: Time to maturity in years
            discount_factor: Discount factor to apply to payoffs

        Returns:
            MonteCarloResult with price, std_error, and statistics
        """
        ...

    def price_terminal(
        self,
        payoff: Callable[[np.ndarray], np.ndarray],
        path_generator: PathGenerator,
        T: float,
        discount_factor: float,
    ) -> "MonteCarloResult":
        """
        Price a path-independent derivative efficiently.

        Uses only terminal values, not full paths.

        Args:
            payoff: Function mapping terminal values to payoffs [n_paths]
            path_generator: Dynamics for simulation
            T: Time to maturity
            discount_factor: Discount factor

        Returns:
            MonteCarloResult with price and statistics
        """
        ...


class AmericanEngine(Protocol):
    """
    Protocol for American/Bermudan option pricing engines.

    Uses Longstaff-Schwartz (LSM) or similar regression-based methods.
    """

    @property
    def config(self) -> "MonteCarloConfig":
        """Engine configuration."""
        ...

    def price(
        self,
        payoff: Callable[[np.ndarray, float], np.ndarray],
        path_generator: PathGenerator,
        T: float,
        exercise_dates: np.ndarray,
        discount_curve: Callable[[float], float],
    ) -> "MonteCarloResult":
        """
        Price American/Bermudan option using LSM.

        Args:
            payoff: Function (spots, time) -> intrinsic values [n_paths]
            path_generator: Dynamics for simulation
            T: Final maturity
            exercise_dates: Array of possible exercise times
            discount_curve: Function t -> discount factor from t to 0

        Returns:
            AmericanMCResult with price and early exercise analysis
        """
        ...


class VarianceReduction(Protocol):
    """
    Protocol for variance reduction techniques.

    Variance reduction wraps around payoff calculation to reduce
    estimation variance. Techniques include:
    - Antithetic variates
    - Control variates
    - Importance sampling
    - Stratified sampling
    - Moment matching

    Example:
        >>> vr = get_variance_reduction('control_variate',
        ...     control_type='geometric_asian', K=100, r=0.05
        ... )
        >>> adjusted_payoffs, vr_factor = vr.apply_to_payoffs(payoffs, paths, {})
    """

    @property
    def name(self) -> str:
        """Technique name for identification."""
        ...

    def apply_to_payoffs(
        self,
        payoffs: np.ndarray,
        paths: "SimulationPaths",
        auxiliary_data: Dict[str, Any],
    ) -> Tuple[np.ndarray, float]:
        """
        Apply variance reduction to payoffs.

        Args:
            payoffs: Raw payoffs [n_paths]
            paths: Simulation paths used to compute payoffs
            auxiliary_data: Additional data (e.g., analytical values)

        Returns:
            Tuple of (adjusted_payoffs, variance_reduction_factor)

            variance_reduction_factor > 1 means VR helped
        """
        ...


class CompositeVarianceReduction:
    """
    Stack multiple variance reduction techniques.

    Applies techniques in sequence, combining their effects.

    Example:
        >>> vr = CompositeVarianceReduction([
        ...     get_variance_reduction('antithetic'),
        ...     get_variance_reduction('control_variate', control_type='delta'),
        ... ])
    """

    def __init__(self, techniques: list):
        """
        Initialize with list of VR techniques.

        Args:
            techniques: List of VarianceReduction implementations
        """
        self.techniques = techniques

    @property
    def name(self) -> str:
        """Combined technique names."""
        return "+".join(t.name for t in self.techniques)

    def apply_to_payoffs(
        self,
        payoffs: np.ndarray,
        paths: "SimulationPaths",
        auxiliary_data: Dict[str, Any],
    ) -> Tuple[np.ndarray, float]:
        """
        Apply all techniques in sequence.

        Returns:
            Tuple of (adjusted_payoffs, combined_vr_factor)
        """
        current_payoffs = payoffs
        total_vr_factor = 1.0

        for technique in self.techniques:
            current_payoffs, vr_factor = technique.apply_to_payoffs(
                current_payoffs, paths, auxiliary_data
            )
            total_vr_factor *= vr_factor

        return current_payoffs, total_vr_factor
