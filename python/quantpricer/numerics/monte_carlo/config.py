"""
Configuration for Monte Carlo simulation.

Centralizes all MC settings, replacing scattered configs
(AsianMCConfig, BarrierMCConfig, etc.) with a unified configuration.
"""

from dataclasses import dataclass, replace
from enum import Enum
from typing import Optional


class VarianceReductionType(Enum):
    """Variance reduction techniques."""

    NONE = "none"
    ANTITHETIC = "antithetic"
    CONTROL_VARIATE = "control_variate"
    IMPORTANCE_SAMPLING = "importance_sampling"
    STRATIFIED = "stratified"
    MOMENT_MATCHING = "moment_matching"


class LSMBasisType(Enum):
    """Basis functions for Longstaff-Schwartz regression."""

    POLYNOMIAL = "polynomial"
    LAGUERRE = "laguerre"
    HERMITE = "hermite"
    CHEBYSHEV = "chebyshev"


class QuasiSequenceType(Enum):
    """Quasi-random sequence types."""

    SOBOL = "sobol"
    HALTON = "halton"


@dataclass
class MonteCarloConfig:
    """
    Configuration for Monte Carlo simulation.

    Centralizes all MC settings for path generation, variance reduction,
    convergence control, and performance tuning.

    Attributes:
        n_paths: Number of simulation paths
        n_steps: Number of time steps per path
        seed: Random seed for reproducibility
        antithetic: Use antithetic variates
        variance_reduction: Variance reduction technique
        control_variate_type: Type of control variate (if applicable)
        use_quasi_mc: Use quasi-Monte Carlo sequences
        quasi_mc_sequence: Quasi-random sequence type
        lsm_basis: Basis functions for LSM regression
        lsm_n_basis: Number of basis functions
        lsm_use_itm_only: Only regress on ITM paths
        target_std_error: Target standard error (for adaptive methods)
        max_paths: Maximum paths for adaptive methods
        batch_size: Batch size for adaptive/parallel methods
        parallel: Enable parallel computation
        n_workers: Number of parallel workers

    Example:
        >>> config = MonteCarloConfig(
        ...     n_paths=100000,
        ...     antithetic=True,
        ...     variance_reduction=VarianceReductionType.CONTROL_VARIATE,
        ...     control_variate_type="geometric_asian",
        ... )
        >>> engine = get_mc_engine("standard", config)
    """

    # Path generation
    n_paths: int = 100_000
    n_steps: int = 252  # Daily for 1 year
    seed: Optional[int] = None

    # Variance reduction
    antithetic: bool = True
    variance_reduction: VarianceReductionType = VarianceReductionType.NONE
    control_variate_type: Optional[str] = None  # geometric_asian, delta, etc.

    # Quasi-Monte Carlo
    use_quasi_mc: bool = False
    quasi_mc_sequence: QuasiSequenceType = QuasiSequenceType.SOBOL

    # LSM settings (American options)
    lsm_basis: LSMBasisType = LSMBasisType.LAGUERRE
    lsm_n_basis: int = 4
    lsm_use_itm_only: bool = True

    # Convergence (adaptive methods)
    target_std_error: Optional[float] = None
    max_paths: int = 1_000_000
    batch_size: int = 10_000

    # Performance
    parallel: bool = False
    n_workers: Optional[int] = None

    def __post_init__(self):
        """Validate configuration."""
        if self.n_paths <= 0:
            raise ValueError("n_paths must be positive")
        if self.n_steps <= 0:
            raise ValueError("n_steps must be positive")
        if self.lsm_n_basis <= 0:
            raise ValueError("lsm_n_basis must be positive")

        # Convert string variance_reduction to enum if needed
        if isinstance(self.variance_reduction, str):
            self.variance_reduction = VarianceReductionType(self.variance_reduction)
        if isinstance(self.lsm_basis, str):
            self.lsm_basis = LSMBasisType(self.lsm_basis)
        if isinstance(self.quasi_mc_sequence, str):
            self.quasi_mc_sequence = QuasiSequenceType(self.quasi_mc_sequence)

    def with_paths(self, n_paths: int) -> "MonteCarloConfig":
        """Return copy with different path count."""
        return replace(self, n_paths=n_paths)

    def with_steps(self, n_steps: int) -> "MonteCarloConfig":
        """Return copy with different step count."""
        return replace(self, n_steps=n_steps)

    def with_seed(self, seed: int) -> "MonteCarloConfig":
        """Return copy with specific seed."""
        return replace(self, seed=seed)

    def with_variance_reduction(
        self,
        technique: VarianceReductionType,
        control_variate_type: Optional[str] = None,
    ) -> "MonteCarloConfig":
        """Return copy with variance reduction settings."""
        return replace(
            self,
            variance_reduction=technique,
            control_variate_type=control_variate_type,
        )

    def for_european(self) -> "MonteCarloConfig":
        """
        Return config optimized for European options.

        Uses single step (terminal values only) for efficiency.
        """
        return replace(self, n_steps=1)

    def for_path_dependent(self, n_steps: Optional[int] = None) -> "MonteCarloConfig":
        """
        Return config for path-dependent options.

        Args:
            n_steps: Number of observation points (default: daily)
        """
        steps = n_steps if n_steps is not None else self.n_steps
        return replace(self, n_steps=steps)

    def for_american(
        self,
        n_exercise_dates: int = 50,
        basis: LSMBasisType = LSMBasisType.LAGUERRE,
        n_basis: int = 4,
    ) -> "MonteCarloConfig":
        """
        Return config optimized for American options with LSM.

        Args:
            n_exercise_dates: Number of possible exercise dates
            basis: Basis function type for regression
            n_basis: Number of basis functions
        """
        return replace(
            self,
            n_steps=n_exercise_dates,
            lsm_basis=basis,
            lsm_n_basis=n_basis,
        )

    def summary(self) -> str:
        """Human-readable summary of configuration."""
        lines = [
            f"Paths:    {self.n_paths:,}",
            f"Steps:    {self.n_steps}",
            f"Seed:     {self.seed if self.seed else 'random'}",
        ]

        if self.antithetic:
            lines.append("VR:       Antithetic variates")

        if self.variance_reduction != VarianceReductionType.NONE:
            vr_str = self.variance_reduction.value
            if self.control_variate_type:
                vr_str += f" ({self.control_variate_type})"
            lines.append(f"VR:       {vr_str}")

        if self.use_quasi_mc:
            lines.append(f"QMC:      {self.quasi_mc_sequence.value}")

        if self.parallel:
            workers = self.n_workers or "auto"
            lines.append(f"Parallel: {workers} workers")

        return "\n".join(lines)
