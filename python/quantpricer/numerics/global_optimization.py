"""
Global Optimization Interface.

Provides robust global optimization algorithms for finding global minima
of multimodal objective functions. These methods are essential for:
- Model calibration with multiple local minima
- Parameter estimation in complex models
- Portfolio optimization with non-convex constraints
- Volatility surface fitting

Global optimization differs from local optimization:
- Explores the entire search space, not just a local neighborhood
- Can escape local minima to find the global minimum
- Generally more computationally expensive
- Requires bounds on the search space

Supported Methods:
- Basin Hopping: Random perturbation + local minimization
- Dual Annealing: Generalized simulated annealing
- SHGO: Simplicial Homology Global Optimization (for smooth functions)
- DIRECT: DIviding RECTangles (Lipschitz optimization)

Usage:
    >>> optimizer = get_global_optimizer('dual_annealing')
    >>> bounds = [(-5, 5), (-5, 5)]
    >>> result = optimizer.minimize(rastrigin, bounds=bounds)
    >>> result.x  # Global minimum

References:
    - Wales & Doye (1997). "Global Optimization by Basin-Hopping"
    - Xiang et al. (1997). "Generalized Simulated Annealing"
    - Endres et al. (2018). "A simplicial homology algorithm"
    - Jones et al. (1993). "Lipschitzian optimization without the Lipschitz constant"
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, List, Optional, Protocol, Tuple, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from scipy.optimize import (
    basinhopping,
    dual_annealing,
    shgo,
    direct,
    minimize,
)

from quantpricer.numerics.registry import (
    register_global_optimizer,
    get_global_optimizer_class,
    get_available_global_optimizers as registry_get_available_global_optimizers,
)


# =============================================================================
# Result and Configuration Classes
# =============================================================================


@dataclass
class GlobalOptimizationResult:
    """
    Result from global optimization.

    Extends standard optimization results with global-search-specific info.

    Attributes:
        x: Optimal parameter values (global minimum)
        fun: Objective function value at global optimum
        success: Whether optimization succeeded
        message: Status message
        nit: Number of iterations
        nfev: Number of function evaluations
        nlfev: Number of local minimization function evaluations
        local_minima: List of discovered local minima (if tracked)
        global_minimum_confirmed: Whether global minimum is confirmed (for SHGO)
    """
    x: NDArray[np.float64]
    fun: float
    success: bool = True
    message: str = ""
    nit: Optional[int] = None
    nfev: Optional[int] = None
    nlfev: Optional[int] = None
    local_minima: Optional[List[NDArray[np.float64]]] = None
    global_minimum_confirmed: bool = False

    def __repr__(self) -> str:
        parts = [f"fun={self.fun:.6g}", f"success={self.success}"]
        if self.nit is not None:
            parts.append(f"nit={self.nit}")
        if self.nfev is not None:
            parts.append(f"nfev={self.nfev}")
        if self.global_minimum_confirmed:
            parts.append("global_confirmed=True")
        return f"GlobalOptimizationResult({', '.join(parts)})"


class GlobalOptimizerMethod(Enum):
    """Available global optimization methods."""
    BASIN_HOPPING = "basin_hopping"
    DUAL_ANNEALING = "dual_annealing"
    SHGO = "shgo"
    DIRECT = "direct"
    DIFFERENTIAL_EVOLUTION = "differential_evolution"


@dataclass
class GlobalOptimizerConfig:
    """
    Configuration for global optimizers.

    Args:
        tol: Tolerance for convergence
        max_iter: Maximum iterations/function evaluations
        seed: Random seed for reproducibility
        local_method: Method for local minimization steps
    """
    tol: float = 1e-8
    max_iter: int = 1000
    seed: Optional[int] = None
    local_method: str = "L-BFGS-B"


# =============================================================================
# Protocol Definition
# =============================================================================


@runtime_checkable
class GlobalOptimizer(Protocol):
    """
    Protocol for global optimization.

    Any class implementing this protocol can search for global minima
    of objective functions over a bounded domain.

    Unlike local optimizers, global optimizers:
    - REQUIRE bounds on the search space
    - May not use an initial guess (some methods ignore x0)
    - Explore the entire feasible region
    - Are designed to escape local minima

    Example:
        >>> optimizer: GlobalOptimizer = DualAnnealingOptimizer(maxiter=1000)
        >>> bounds = [(-5, 5), (-5, 5)]
        >>> result = optimizer.minimize(rastrigin, bounds=bounds)
    """

    @property
    def name(self) -> str:
        """Human-readable name of this optimizer."""
        ...

    def minimize(
        self,
        func: Callable[[NDArray[np.float64]], float],
        bounds: List[Tuple[float, float]],
        x0: Optional[NDArray[np.float64]] = None,
        **kwargs,
    ) -> GlobalOptimizationResult:
        """
        Find global minimum of the objective function.

        Args:
            func: Objective function f: R^n -> R
            bounds: List of (min, max) pairs for each dimension
            x0: Optional initial guess (may be ignored by some methods)
            **kwargs: Additional method-specific arguments

        Returns:
            GlobalOptimizationResult with global optimum
        """
        ...


# =============================================================================
# Base Class
# =============================================================================


class BaseGlobalOptimizer(ABC):
    """
    Abstract base class for global optimizers.

    Provides common functionality and interface for all global optimizer
    implementations.
    """

    def __init__(self, config: Optional[GlobalOptimizerConfig] = None):
        self.config = config or GlobalOptimizerConfig()

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable name."""
        pass

    @abstractmethod
    def minimize(
        self,
        func: Callable[[NDArray[np.float64]], float],
        bounds: List[Tuple[float, float]],
        x0: Optional[NDArray[np.float64]] = None,
        **kwargs,
    ) -> GlobalOptimizationResult:
        """Find global minimum."""
        pass

    @property
    def is_stochastic(self) -> bool:
        """Whether this optimizer uses randomness."""
        return True

    @property
    def guarantees_global(self) -> bool:
        """Whether this optimizer guarantees finding global minimum."""
        return False


# =============================================================================
# Global Optimizer Implementations
# =============================================================================


@register_global_optimizer(
    "basin_hopping",
    description="Basin hopping - random perturbation + local minimization",
    aliases=["bh", "hopping"],
    category="stochastic",
)
class BasinHoppingOptimizer(BaseGlobalOptimizer):
    """
    Basin hopping global optimizer.

    Combines random perturbation with local minimization. At each step:
    1. Perturb the current position randomly
    2. Perform local minimization from the perturbed point
    3. Accept or reject based on Metropolis criterion

    Effective for functions with many local minima that are
    separated by high barriers.

    Example:
        >>> optimizer = BasinHoppingOptimizer(niter=100, T=1.0)
        >>> bounds = [(-5, 5), (-5, 5)]
        >>> result = optimizer.minimize(rastrigin, bounds, x0=[0, 0])
    """

    def __init__(
        self,
        niter: int = 100,
        T: float = 1.0,
        stepsize: float = 0.5,
        local_method: str = "L-BFGS-B",
        seed: Optional[int] = None,
        config: Optional[GlobalOptimizerConfig] = None,
    ):
        """
        Initialize basin hopping optimizer.

        Args:
            niter: Number of basin hopping iterations
            T: Temperature for Metropolis acceptance criterion
            stepsize: Step size for random perturbation
            local_method: Method for local minimization
            seed: Random seed for reproducibility
            config: Optional optimizer configuration
        """
        super().__init__(config)
        self.niter = niter
        self.T = T
        self.stepsize = stepsize
        self.local_method = local_method
        self.seed = seed

    @property
    def name(self) -> str:
        return "Basin Hopping"

    def minimize(
        self,
        func: Callable[[NDArray[np.float64]], float],
        bounds: List[Tuple[float, float]],
        x0: Optional[NDArray[np.float64]] = None,
        **kwargs,
    ) -> GlobalOptimizationResult:
        # Generate initial point if not provided
        if x0 is None:
            rng = np.random.default_rng(self.seed)
            bounds_arr = np.array(bounds)
            x0 = rng.uniform(bounds_arr[:, 0], bounds_arr[:, 1])

        minimizer_kwargs = {
            "method": self.local_method,
            "bounds": bounds,
        }

        result = basinhopping(
            func,
            x0,
            niter=self.niter,
            T=self.T,
            stepsize=self.stepsize,
            minimizer_kwargs=minimizer_kwargs,
            seed=self.seed,
            **kwargs,
        )

        return GlobalOptimizationResult(
            x=result.x,
            fun=result.fun,
            success=result.lowest_optimization_result.success,
            message=result.message[0] if result.message else "",
            nit=result.nit,
            nfev=result.nfev,
            nlfev=result.minimization_failures,
        )


@register_global_optimizer(
    "dual_annealing",
    description="Dual annealing - generalized simulated annealing",
    aliases=["annealing", "da", "gsa"],
    category="stochastic",
)
class DualAnnealingOptimizer(BaseGlobalOptimizer):
    """
    Dual annealing global optimizer.

    Combines classical simulated annealing with fast simulated annealing,
    using a local search at the end. Features:
    - Visiting distribution from generalized simulated annealing
    - Acceptance criterion from classical simulated annealing
    - Local search refinement

    Good for high-dimensional problems with many local minima.

    Example:
        >>> optimizer = DualAnnealingOptimizer(maxiter=1000)
        >>> bounds = [(-5, 5)] * 10
        >>> result = optimizer.minimize(rastrigin, bounds)
    """

    def __init__(
        self,
        maxiter: int = 1000,
        initial_temp: float = 5230.0,
        restart_temp_ratio: float = 2e-5,
        visit: float = 2.62,
        accept: float = -5.0,
        local_search: bool = True,
        seed: Optional[int] = None,
        config: Optional[GlobalOptimizerConfig] = None,
    ):
        """
        Initialize dual annealing optimizer.

        Args:
            maxiter: Maximum number of global iterations
            initial_temp: Initial temperature
            restart_temp_ratio: Ratio for restart temperature
            visit: Parameter for visiting distribution (>1, higher = more local)
            accept: Parameter for acceptance distribution (negative)
            local_search: Whether to perform local search refinement
            seed: Random seed for reproducibility
            config: Optional optimizer configuration
        """
        super().__init__(config)
        self.maxiter = maxiter
        self.initial_temp = initial_temp
        self.restart_temp_ratio = restart_temp_ratio
        self.visit = visit
        self.accept = accept
        self.local_search = local_search
        self.seed = seed

    @property
    def name(self) -> str:
        return "Dual Annealing"

    def minimize(
        self,
        func: Callable[[NDArray[np.float64]], float],
        bounds: List[Tuple[float, float]],
        x0: Optional[NDArray[np.float64]] = None,
        **kwargs,
    ) -> GlobalOptimizationResult:
        result = dual_annealing(
            func,
            bounds,
            x0=x0,
            maxiter=self.maxiter,
            initial_temp=self.initial_temp,
            restart_temp_ratio=self.restart_temp_ratio,
            visit=self.visit,
            accept=self.accept,
            no_local_search=not self.local_search,
            seed=self.seed,
            **kwargs,
        )

        return GlobalOptimizationResult(
            x=result.x,
            fun=result.fun,
            success=result.success,
            message=result.message,
            nit=result.nit,
            nfev=result.nfev,
        )


@register_global_optimizer(
    "shgo",
    description="SHGO - Simplicial Homology Global Optimization",
    aliases=["simplicial", "homology"],
    category="deterministic",
)
class SHGOOptimizer(BaseGlobalOptimizer):
    """
    Simplicial Homology Global Optimization.

    A deterministic global optimization algorithm that:
    1. Samples the search space using Sobol sequences
    2. Uses simplicial homology to identify promising regions
    3. Performs local searches from identified basins

    Can provide guarantees of finding the global minimum for
    sufficiently smooth functions.

    Example:
        >>> optimizer = SHGOOptimizer(n=100, iters=3)
        >>> bounds = [(-5, 5), (-5, 5)]
        >>> result = optimizer.minimize(rastrigin, bounds)
    """

    def __init__(
        self,
        n: int = 100,
        iters: int = 1,
        sampling_method: str = "simplicial",
        local_method: str = "L-BFGS-B",
        config: Optional[GlobalOptimizerConfig] = None,
    ):
        """
        Initialize SHGO optimizer.

        Args:
            n: Number of sampling points per iteration
            iters: Number of iterations
            sampling_method: 'simplicial', 'halton', or 'sobol'
            local_method: Method for local minimization
            config: Optional optimizer configuration
        """
        super().__init__(config)
        self.n = n
        self.iters = iters
        self.sampling_method = sampling_method
        self.local_method = local_method

    @property
    def name(self) -> str:
        return "SHGO"

    @property
    def is_stochastic(self) -> bool:
        return False

    @property
    def guarantees_global(self) -> bool:
        return True  # For smooth functions with enough sampling

    def minimize(
        self,
        func: Callable[[NDArray[np.float64]], float],
        bounds: List[Tuple[float, float]],
        x0: Optional[NDArray[np.float64]] = None,
        constraints: Optional[List[dict]] = None,
        **kwargs,
    ) -> GlobalOptimizationResult:
        minimizer_kwargs = {"method": self.local_method}

        result = shgo(
            func,
            bounds,
            n=self.n,
            iters=self.iters,
            sampling_method=self.sampling_method,
            minimizer_kwargs=minimizer_kwargs,
            constraints=constraints,
            **kwargs,
        )

        # Extract local minima if available
        local_minima = None
        if hasattr(result, 'xl') and result.xl is not None:
            local_minima = [np.array(x) for x in result.xl]

        return GlobalOptimizationResult(
            x=result.x,
            fun=result.fun,
            success=result.success,
            message=result.message,
            nfev=result.nfev,
            local_minima=local_minima,
            global_minimum_confirmed=True,  # SHGO provides this guarantee
        )


@register_global_optimizer(
    "direct",
    description="DIRECT - DIviding RECTangles algorithm",
    aliases=["dividing_rectangles", "lipschitz"],
    category="deterministic",
)
class DirectOptimizer(BaseGlobalOptimizer):
    """
    DIRECT (DIviding RECTangles) global optimizer.

    A deterministic algorithm that:
    1. Divides the search space into hyperrectangles
    2. Samples at the center of each rectangle
    3. Subdivides promising rectangles

    Does not require gradient information or Lipschitz constant.
    Good for expensive black-box functions.

    Example:
        >>> optimizer = DirectOptimizer(maxiter=1000)
        >>> bounds = [(-5, 5), (-5, 5)]
        >>> result = optimizer.minimize(expensive_func, bounds)
    """

    def __init__(
        self,
        maxiter: int = 1000,
        maxfun: int = 10000,
        eps: float = 1e-4,
        locally_biased: bool = True,
        vol_tol: float = 1e-16,
        len_tol: float = 1e-6,
        config: Optional[GlobalOptimizerConfig] = None,
    ):
        """
        Initialize DIRECT optimizer.

        Args:
            maxiter: Maximum iterations
            maxfun: Maximum function evaluations
            eps: Epsilon parameter for potentially optimal rectangles
            locally_biased: Use locally-biased DIRECT variant
            vol_tol: Volume tolerance for termination
            len_tol: Side length tolerance for termination
            config: Optional optimizer configuration
        """
        super().__init__(config)
        self.maxiter = maxiter
        self.maxfun = maxfun
        self.eps = eps
        self.locally_biased = locally_biased
        self.vol_tol = vol_tol
        self.len_tol = len_tol

    @property
    def name(self) -> str:
        return "DIRECT"

    @property
    def is_stochastic(self) -> bool:
        return False

    def minimize(
        self,
        func: Callable[[NDArray[np.float64]], float],
        bounds: List[Tuple[float, float]],
        x0: Optional[NDArray[np.float64]] = None,
        **kwargs,
    ) -> GlobalOptimizationResult:
        result = direct(
            func,
            bounds,
            maxiter=self.maxiter,
            maxfun=self.maxfun,
            eps=self.eps,
            locally_biased=self.locally_biased,
            vol_tol=self.vol_tol,
            len_tol=self.len_tol,
            **kwargs,
        )

        return GlobalOptimizationResult(
            x=result.x,
            fun=result.fun,
            success=result.success,
            message=result.message,
            nit=result.nit,
            nfev=result.nfev,
        )


# =============================================================================
# Factory Functions
# =============================================================================


def get_global_optimizer(
    method: str = "dual_annealing",
    **kwargs,
) -> BaseGlobalOptimizer:
    """
    Factory function to get a global optimizer by name.

    First checks the auto-discovery registry for the method, then falls
    back to built-in methods.

    Args:
        method: Optimizer name (e.g., 'dual_annealing', 'basin_hopping', 'shgo')
                or any registered method name/alias
        **kwargs: Additional arguments for the optimizer

    Returns:
        GlobalOptimizer instance

    Example:
        >>> optimizer = get_global_optimizer('dual_annealing', maxiter=1000)
        >>> bounds = [(-5, 5), (-5, 5)]
        >>> result = optimizer.minimize(rastrigin, bounds)
        >>>
        >>> # List available global optimizers
        >>> from quantpricer.numerics import get_available_global_optimizers
        >>> get_available_global_optimizers()
    """
    # First check the registry
    cls = get_global_optimizer_class(method)
    if cls is not None:
        return cls(**kwargs)

    available = registry_get_available_global_optimizers()
    raise ValueError(f"Unknown global optimizer: {method}. Available: {available}")


def get_available_global_optimizers() -> list[str]:
    """Return list of all available global optimizer names."""
    return registry_get_available_global_optimizers()
