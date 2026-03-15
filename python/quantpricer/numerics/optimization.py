"""
Optimization Interface.

Provides a unified protocol-based interface for numerical optimization,
allowing flexible swapping of different methods (scipy.optimize.minimize,
Levenberg-Marquardt, etc.).

Design Philosophy:
- Protocol-based for duck typing and flexibility
- Implementations wrap scipy and other optimization libraries
- Consistent return types across implementations
- Configurable via NumericsConfig

Supported Methods:
- Nelder-Mead: Derivative-free simplex method
- BFGS: Quasi-Newton with approximate Hessian
- L-BFGS-B: Limited-memory BFGS with bounds
- Powell: Derivative-free direction set method
- Levenberg-Marquardt: Least-squares optimization
- Differential Evolution: Global optimization

Usage:
    >>> optimizer = get_optimizer('bfgs')
    >>> result = optimizer.minimize(lambda x: (x[0]-1)**2 + (x[1]-2)**2, [0, 0])
    >>> result.x  # ~[1, 2]

References:
    - Numerical Recipes, Press et al.
    - scipy.optimize documentation
    - Nocedal & Wright, "Numerical Optimization"
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, List, Optional, Protocol, Tuple, Union, runtime_checkable

import numpy as np
from scipy.optimize import minimize, least_squares, differential_evolution

from quantpricer.numerics.registry import (
    register_optimizer,
    get_optimizer_class,
    get_available_optimizers as registry_get_available_optimizers,
)


# =============================================================================
# Result and Configuration Classes
# =============================================================================


@dataclass
class OptimizationResult:
    """
    Result from optimization.

    Attributes:
        x: Optimal parameter values
        fun: Objective function value at optimum
        success: Whether optimization succeeded
        message: Status message
        nit: Number of iterations
        nfev: Number of function evaluations
        jac: Jacobian at solution (if available)
        hess: Hessian at solution (if available)
    """
    x: np.ndarray
    fun: float
    success: bool = True
    message: str = ""
    nit: Optional[int] = None
    nfev: Optional[int] = None
    jac: Optional[np.ndarray] = None
    hess: Optional[np.ndarray] = None

    def __repr__(self) -> str:
        parts = [f"fun={self.fun:.6g}", f"success={self.success}"]
        if self.nit is not None:
            parts.append(f"nit={self.nit}")
        return f"OptimizationResult({', '.join(parts)})"


@dataclass
class LeastSquaresResult:
    """
    Result from least-squares optimization.

    Attributes:
        x: Optimal parameter values
        cost: Sum of squared residuals at optimum
        residuals: Residual values at optimum
        success: Whether optimization succeeded
        message: Status message
        nfev: Number of function evaluations
        njev: Number of Jacobian evaluations
    """
    x: np.ndarray
    cost: float
    residuals: np.ndarray
    success: bool = True
    message: str = ""
    nfev: Optional[int] = None
    njev: Optional[int] = None

    def __repr__(self) -> str:
        parts = [f"cost={self.cost:.6g}", f"success={self.success}"]
        if self.nfev is not None:
            parts.append(f"nfev={self.nfev}")
        return f"LeastSquaresResult({', '.join(parts)})"


class OptimizerMethod(Enum):
    """Available optimization methods."""
    NELDER_MEAD = "nelder_mead"
    POWELL = "powell"
    BFGS = "bfgs"
    L_BFGS_B = "l_bfgs_b"
    SLSQP = "slsqp"
    LEVENBERG_MARQUARDT = "levenberg_marquardt"
    DIFFERENTIAL_EVOLUTION = "differential_evolution"


@dataclass
class OptimizerConfig:
    """
    Configuration for optimizers.

    Args:
        default_tol: Default tolerance for convergence
        max_iter: Maximum iterations
        max_fev: Maximum function evaluations
    """
    default_tol: float = 1e-8
    max_iter: int = 1000
    max_fev: int = 10000


# =============================================================================
# Protocol Definition
# =============================================================================


@runtime_checkable
class Optimizer(Protocol):
    """
    Protocol for optimization.

    Any class implementing this protocol can minimize objective functions.
    This enables swapping implementations based on:
    - Derivative availability
    - Bounds/constraints
    - Global vs local optimization

    Example:
        >>> optimizer: Optimizer = BFGSOptimizer(tol=1e-10)
        >>> result = optimizer.minimize(rosenbrock, [0, 0])
    """

    @property
    def name(self) -> str:
        """Human-readable name of this optimizer."""
        ...

    def minimize(
        self,
        func: Callable[[np.ndarray], float],
        x0: np.ndarray,
        **kwargs,
    ) -> OptimizationResult:
        """
        Minimize the objective function.

        Args:
            func: Objective function f: R^n -> R
            x0: Initial guess
            **kwargs: Additional method-specific arguments

        Returns:
            OptimizationResult with optimal x and function value
        """
        ...


# =============================================================================
# Base Class
# =============================================================================


class BaseOptimizer(ABC):
    """
    Abstract base class for optimizers.

    Provides common functionality and interface for all optimizer implementations.
    """

    def __init__(self, config: Optional[OptimizerConfig] = None):
        self.config = config or OptimizerConfig()

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable name."""
        pass

    @abstractmethod
    def minimize(
        self,
        func: Callable[[np.ndarray], float],
        x0: np.ndarray,
        **kwargs,
    ) -> OptimizationResult:
        """Minimize the objective function."""
        pass

    @property
    def supports_bounds(self) -> bool:
        """Whether this optimizer supports bound constraints."""
        return False

    @property
    def supports_constraints(self) -> bool:
        """Whether this optimizer supports general constraints."""
        return False

    @property
    def requires_gradient(self) -> bool:
        """Whether this optimizer requires gradient information."""
        return False


# =============================================================================
# Optimizer Implementations
# =============================================================================


@register_optimizer(
    "nelder_mead",
    description="Nelder-Mead simplex - derivative-free, robust",
    aliases=["simplex", "amoeba"],
    category="derivative_free",
)
class NelderMeadOptimizer(BaseOptimizer):
    """
    Nelder-Mead simplex optimizer.

    Derivative-free method that uses a simplex of n+1 points.
    Robust but can be slow for high dimensions.

    Example:
        >>> optimizer = NelderMeadOptimizer(tol=1e-8)
        >>> result = optimizer.minimize(lambda x: x[0]**2 + x[1]**2, [1, 1])
    """

    def __init__(
        self,
        tol: float = 1e-8,
        max_iter: int = 1000,
        config: Optional[OptimizerConfig] = None,
    ):
        super().__init__(config)
        self.tol = tol
        self.max_iter = max_iter

    @property
    def name(self) -> str:
        return "Nelder-Mead"

    def minimize(
        self,
        func: Callable[[np.ndarray], float],
        x0: np.ndarray,
        **kwargs,
    ) -> OptimizationResult:
        result = minimize(
            func,
            np.asarray(x0),
            method='Nelder-Mead',
            options={'xatol': self.tol, 'fatol': self.tol, 'maxiter': self.max_iter},
        )
        return OptimizationResult(
            x=result.x,
            fun=result.fun,
            success=result.success,
            message=result.message,
            nit=result.nit,
            nfev=result.nfev,
        )


@register_optimizer(
    "powell",
    description="Powell's method - derivative-free, direction set",
    category="derivative_free",
)
class PowellOptimizer(BaseOptimizer):
    """
    Powell's conjugate direction optimizer.

    Derivative-free method using direction set.
    Often faster than Nelder-Mead for smooth functions.

    Example:
        >>> optimizer = PowellOptimizer()
        >>> result = optimizer.minimize(rosenbrock, [0, 0])
    """

    def __init__(
        self,
        tol: float = 1e-8,
        max_iter: int = 1000,
        config: Optional[OptimizerConfig] = None,
    ):
        super().__init__(config)
        self.tol = tol
        self.max_iter = max_iter

    @property
    def name(self) -> str:
        return "Powell"

    def minimize(
        self,
        func: Callable[[np.ndarray], float],
        x0: np.ndarray,
        **kwargs,
    ) -> OptimizationResult:
        result = minimize(
            func,
            np.asarray(x0),
            method='Powell',
            options={'xtol': self.tol, 'ftol': self.tol, 'maxiter': self.max_iter},
        )
        return OptimizationResult(
            x=result.x,
            fun=result.fun,
            success=result.success,
            message=result.message,
            nit=result.nit,
            nfev=result.nfev,
        )


@register_optimizer(
    "bfgs",
    description="BFGS quasi-Newton - fast with approximate Hessian",
    category="quasi_newton",
)
class BFGSOptimizer(BaseOptimizer):
    """
    BFGS quasi-Newton optimizer.

    Uses approximate Hessian built from gradient information.
    Fast convergence for smooth, well-conditioned problems.

    Example:
        >>> optimizer = BFGSOptimizer(tol=1e-10)
        >>> result = optimizer.minimize(rosenbrock, [0, 0])
    """

    def __init__(
        self,
        tol: float = 1e-8,
        max_iter: int = 1000,
        config: Optional[OptimizerConfig] = None,
    ):
        super().__init__(config)
        self.tol = tol
        self.max_iter = max_iter

    @property
    def name(self) -> str:
        return "BFGS"

    @property
    def requires_gradient(self) -> bool:
        return True

    def minimize(
        self,
        func: Callable[[np.ndarray], float],
        x0: np.ndarray,
        jac: Callable[[np.ndarray], np.ndarray] = None,
        **kwargs,
    ) -> OptimizationResult:
        result = minimize(
            func,
            np.asarray(x0),
            method='BFGS',
            jac=jac,
            options={'gtol': self.tol, 'maxiter': self.max_iter},
        )
        return OptimizationResult(
            x=result.x,
            fun=result.fun,
            success=result.success,
            message=result.message,
            nit=result.nit,
            nfev=result.nfev,
            jac=result.jac if hasattr(result, 'jac') else None,
        )


@register_optimizer(
    "l_bfgs_b",
    description="L-BFGS-B - limited-memory BFGS with bounds",
    aliases=["lbfgsb", "lbfgs"],
    category="quasi_newton",
)
class LBFGSBOptimizer(BaseOptimizer):
    """
    Limited-memory BFGS with bounds optimizer.

    Memory-efficient variant of BFGS that supports bound constraints.
    Good for large-scale problems.

    Example:
        >>> optimizer = LBFGSBOptimizer()
        >>> result = optimizer.minimize(func, [0, 0], bounds=[(0, 1), (0, 1)])
    """

    def __init__(
        self,
        tol: float = 1e-8,
        max_iter: int = 1000,
        config: Optional[OptimizerConfig] = None,
    ):
        super().__init__(config)
        self.tol = tol
        self.max_iter = max_iter

    @property
    def name(self) -> str:
        return "L-BFGS-B"

    @property
    def supports_bounds(self) -> bool:
        return True

    def minimize(
        self,
        func: Callable[[np.ndarray], float],
        x0: np.ndarray,
        bounds: List[Tuple[float, float]] = None,
        jac: Callable[[np.ndarray], np.ndarray] = None,
        **kwargs,
    ) -> OptimizationResult:
        result = minimize(
            func,
            np.asarray(x0),
            method='L-BFGS-B',
            jac=jac,
            bounds=bounds,
            options={'gtol': self.tol, 'maxiter': self.max_iter},
        )
        return OptimizationResult(
            x=result.x,
            fun=result.fun,
            success=result.success,
            message=result.message,
            nit=result.nit,
            nfev=result.nfev,
            jac=result.jac if hasattr(result, 'jac') else None,
        )


@register_optimizer(
    "slsqp",
    description="SLSQP - Sequential Least Squares with constraints",
    category="constrained",
)
class SLSQPOptimizer(BaseOptimizer):
    """
    Sequential Least Squares Programming optimizer.

    Supports both equality and inequality constraints.
    Good for constrained optimization problems.

    Example:
        >>> optimizer = SLSQPOptimizer()
        >>> constraints = [{'type': 'eq', 'fun': lambda x: x[0] + x[1] - 1}]
        >>> result = optimizer.minimize(func, [0.5, 0.5], constraints=constraints)
    """

    def __init__(
        self,
        tol: float = 1e-8,
        max_iter: int = 1000,
        config: Optional[OptimizerConfig] = None,
    ):
        super().__init__(config)
        self.tol = tol
        self.max_iter = max_iter

    @property
    def name(self) -> str:
        return "SLSQP"

    @property
    def supports_bounds(self) -> bool:
        return True

    @property
    def supports_constraints(self) -> bool:
        return True

    def minimize(
        self,
        func: Callable[[np.ndarray], float],
        x0: np.ndarray,
        bounds: List[Tuple[float, float]] = None,
        constraints: List[dict] = None,
        jac: Callable[[np.ndarray], np.ndarray] = None,
        **kwargs,
    ) -> OptimizationResult:
        result = minimize(
            func,
            np.asarray(x0),
            method='SLSQP',
            jac=jac,
            bounds=bounds,
            constraints=constraints or [],
            options={'ftol': self.tol, 'maxiter': self.max_iter},
        )
        return OptimizationResult(
            x=result.x,
            fun=result.fun,
            success=result.success,
            message=result.message,
            nit=result.nit,
            nfev=result.nfev,
        )


@register_optimizer(
    "levenberg_marquardt",
    description="Levenberg-Marquardt - least-squares optimization",
    aliases=["lm", "least_squares"],
    category="least_squares",
)
class LevenbergMarquardtOptimizer(BaseOptimizer):
    """
    Levenberg-Marquardt optimizer for least-squares problems.

    Specialized for minimizing sum of squared residuals.
    Interpolates between Gauss-Newton and gradient descent.

    Example:
        >>> optimizer = LevenbergMarquardtOptimizer()
        >>> result = optimizer.minimize_residuals(residual_func, [1, 1])
    """

    def __init__(
        self,
        tol: float = 1e-8,
        max_iter: int = 1000,
        config: Optional[OptimizerConfig] = None,
    ):
        super().__init__(config)
        self.tol = tol
        self.max_iter = max_iter

    @property
    def name(self) -> str:
        return "Levenberg-Marquardt"

    def minimize(
        self,
        func: Callable[[np.ndarray], float],
        x0: np.ndarray,
        **kwargs,
    ) -> OptimizationResult:
        """
        Minimize using Levenberg-Marquardt algorithm.

        Note: LM is designed for least-squares problems. For general minimization,
        the function is wrapped as a residual. This requires func to return
        non-negative values. If func returns negative values, they are clipped
        to zero which may solve a different problem than intended.
        """
        negative_detected = False

        def residual(x):
            nonlocal negative_detected
            val = func(x)
            if val < 0:
                negative_detected = True
                val = 0.0
            return np.array([np.sqrt(val)])

        result = least_squares(
            residual,
            np.asarray(x0),
            method='lm',
            ftol=self.tol,
            xtol=self.tol,
            max_nfev=self.max_iter,
        )

        message = result.message
        if negative_detected:
            import warnings
            warnings.warn(
                "LevenbergMarquardt.minimize() encountered negative function values "
                "which were clipped to zero. Results may not be valid for this problem. "
                "Consider using a different optimizer for non-least-squares problems.",
                RuntimeWarning,
            )
            message = f"{message} (Warning: negative function values clipped)"

        return OptimizationResult(
            x=result.x,
            fun=result.cost,
            success=result.success,
            message=message,
            nfev=result.nfev,
        )

    def minimize_residuals(
        self,
        residual_func: Callable[[np.ndarray], np.ndarray],
        x0: np.ndarray,
        bounds: Tuple[np.ndarray, np.ndarray] = (-np.inf, np.inf),
        jac: Union[str, Callable] = '2-point',
        **kwargs,
    ) -> LeastSquaresResult:
        """
        Minimize sum of squared residuals.

        Args:
            residual_func: Function returning residual vector
            x0: Initial guess
            bounds: Parameter bounds as (lower, upper)
            jac: Jacobian or method to compute it

        Returns:
            LeastSquaresResult with optimal parameters
        """
        result = least_squares(
            residual_func,
            np.asarray(x0),
            method='lm',
            jac=jac,
            bounds=bounds,
            ftol=self.tol,
            xtol=self.tol,
            max_nfev=self.max_iter,
        )
        return LeastSquaresResult(
            x=result.x,
            cost=result.cost,
            residuals=result.fun,
            success=result.success,
            message=result.message,
            nfev=result.nfev,
            njev=result.njev if hasattr(result, 'njev') else None,
        )


@register_optimizer(
    "differential_evolution",
    description="Differential Evolution - global optimization",
    aliases=["de", "global"],
    category="global",
)
class DifferentialEvolutionOptimizer(BaseOptimizer):
    """
    Differential Evolution global optimizer.

    Stochastic population-based method for global optimization.
    Good for non-convex problems with many local minima.

    Example:
        >>> optimizer = DifferentialEvolutionOptimizer()
        >>> bounds = [(-5, 5), (-5, 5)]
        >>> result = optimizer.minimize(rastrigin, bounds=bounds)
    """

    def __init__(
        self,
        tol: float = 1e-8,
        max_iter: int = 1000,
        popsize: int = 15,
        seed: int = None,
        config: Optional[OptimizerConfig] = None,
    ):
        super().__init__(config)
        self.tol = tol
        self.max_iter = max_iter
        self.popsize = popsize
        self.seed = seed

    @property
    def name(self) -> str:
        return "Differential Evolution"

    @property
    def supports_bounds(self) -> bool:
        return True

    def minimize(
        self,
        func: Callable[[np.ndarray], float],
        x0: np.ndarray = None,
        bounds: List[Tuple[float, float]] = None,
        **kwargs,
    ) -> OptimizationResult:
        if bounds is None:
            raise ValueError("Differential Evolution requires bounds")

        result = differential_evolution(
            func,
            bounds,
            x0=x0,
            tol=self.tol,
            maxiter=self.max_iter,
            popsize=self.popsize,
            seed=self.seed,
        )
        return OptimizationResult(
            x=result.x,
            fun=result.fun,
            success=result.success,
            message=result.message,
            nit=result.nit,
            nfev=result.nfev,
        )


# =============================================================================
# Additional Optimizer Implementations
# =============================================================================


@register_optimizer(
    "trust_region",
    description="Trust-Region method - robust constrained optimization",
    aliases=["trust_constr", "tr"],
    category="constrained",
)
class TrustRegionOptimizer(BaseOptimizer):
    """
    Trust-Region Constrained optimizer.

    Uses a trust-region algorithm that handles both equality and
    inequality constraints. More robust than SLSQP for difficult
    constrained problems.

    Features:
    - Supports bounds, linear, and nonlinear constraints
    - Automatic Hessian approximation (SR1, BFGS, or exact)
    - Interior point barrier method for inequalities

    Example:
        >>> optimizer = TrustRegionOptimizer()
        >>> constraints = [{'type': 'eq', 'fun': lambda x: x[0] + x[1] - 1}]
        >>> result = optimizer.minimize(func, [0.5, 0.5], constraints=constraints)
    """

    def __init__(
        self,
        tol: float = 1e-8,
        max_iter: int = 1000,
        initial_tr_radius: float = 1.0,
        config: Optional[OptimizerConfig] = None,
    ):
        """
        Initialize Trust Region optimizer.

        Args:
            tol: Tolerance for convergence
            max_iter: Maximum iterations
            initial_tr_radius: Initial trust region radius
            config: Optional optimizer configuration
        """
        super().__init__(config)
        self.tol = tol
        self.max_iter = max_iter
        self.initial_tr_radius = initial_tr_radius

    @property
    def name(self) -> str:
        return "Trust-Region Constrained"

    @property
    def supports_bounds(self) -> bool:
        return True

    @property
    def supports_constraints(self) -> bool:
        return True

    def minimize(
        self,
        func: Callable[[np.ndarray], float],
        x0: np.ndarray,
        bounds: List[Tuple[float, float]] = None,
        constraints: List[dict] = None,
        jac: Callable[[np.ndarray], np.ndarray] = None,
        hess: Callable[[np.ndarray], np.ndarray] = None,
        **kwargs,
    ) -> OptimizationResult:
        result = minimize(
            func,
            np.asarray(x0),
            method='trust-constr',
            jac=jac,
            hess=hess,
            bounds=bounds,
            constraints=constraints or [],
            options={
                'gtol': self.tol,
                'maxiter': self.max_iter,
                'initial_tr_radius': self.initial_tr_radius,
            },
        )
        return OptimizationResult(
            x=result.x,
            fun=result.fun,
            success=result.success,
            message=result.message,
            nit=result.nit,
            nfev=result.nfev,
            jac=result.jac if hasattr(result, 'jac') else None,
            hess=result.hess if hasattr(result, 'hess') else None,
        )


@register_optimizer(
    "proximal_gradient",
    description="Proximal Gradient - L1 regularization (LASSO/elastic net)",
    aliases=["proximal", "ista", "fista"],
    category="regularized",
)
class ProximalGradientOptimizer(BaseOptimizer):
    """
    Proximal Gradient optimizer for L1-regularized problems.

    Solves problems of the form::

        minimize f(x) + lambda * ||x||_1

    Uses FISTA (Fast Iterative Shrinkage-Thresholding Algorithm)
    for accelerated convergence.

    Useful for:
    - LASSO regression
    - Sparse signal recovery
    - Feature selection
    - Compressed sensing

    Example:
        >>> optimizer = ProximalGradientOptimizer(l1_weight=0.1)
        >>> result = optimizer.minimize(mse_loss, x0, jac=mse_gradient)
    """

    def __init__(
        self,
        l1_weight: float = 0.01,
        tol: float = 1e-8,
        max_iter: int = 1000,
        use_fista: bool = True,
        config: Optional[OptimizerConfig] = None,
    ):
        """
        Initialize Proximal Gradient optimizer.

        Args:
            l1_weight: Weight of L1 regularization (lambda)
            tol: Tolerance for convergence
            max_iter: Maximum iterations
            use_fista: Use accelerated FISTA (True) or plain ISTA (False)
            config: Optional optimizer configuration
        """
        super().__init__(config)
        self.l1_weight = l1_weight
        self.tol = tol
        self.max_iter = max_iter
        self.use_fista = use_fista

    @property
    def name(self) -> str:
        return "Proximal Gradient (FISTA)" if self.use_fista else "Proximal Gradient (ISTA)"

    @property
    def requires_gradient(self) -> bool:
        return True

    def _soft_threshold(self, x: np.ndarray, threshold: float) -> np.ndarray:
        """Soft thresholding (proximal operator for L1)."""
        return np.sign(x) * np.maximum(np.abs(x) - threshold, 0)

    def _backtracking_line_search(
        self,
        func: Callable[[np.ndarray], float],
        grad: np.ndarray,
        x: np.ndarray,
        beta: float = 0.5,
        max_iter: int = 20,
    ) -> float:
        """Find step size via backtracking line search."""
        L = 1.0  # Initial Lipschitz estimate
        L_max = 1e12  # Cap L to prevent overflow
        for _ in range(max_iter):
            x_new = self._soft_threshold(x - grad / L, self.l1_weight / L)
            f_new = func(x_new)
            f_quad = (
                func(x)
                + np.dot(grad, x_new - x)
                + 0.5 * L * np.sum((x_new - x) ** 2)
            )
            if f_new <= f_quad:
                return L
            L = min(L * 2, L_max)  # Prevent overflow
            if L >= L_max:
                break  # Stop if we hit the cap
        return L

    def minimize(
        self,
        func: Callable[[np.ndarray], float],
        x0: np.ndarray,
        jac: Callable[[np.ndarray], np.ndarray] = None,
        **kwargs,
    ) -> OptimizationResult:
        if jac is None:
            return OptimizationResult(
                x=np.asarray(x0),
                fun=func(np.asarray(x0)),
                success=False,
                message="Proximal Gradient requires gradient (jac)",
            )

        x = np.asarray(x0, dtype=np.float64)
        y = x.copy()  # For FISTA momentum
        t = 1.0  # FISTA momentum parameter
        n_calls = 0

        # Initial Lipschitz estimate
        L = 1.0

        for i in range(self.max_iter):
            # Compute gradient at current point
            if self.use_fista:
                grad = jac(y)
            else:
                grad = jac(x)
            n_calls += 1

            # Backtracking line search for step size
            if self.use_fista:
                L = self._backtracking_line_search(func, grad, y)
            else:
                L = self._backtracking_line_search(func, grad, x)

            # Proximal gradient step
            if self.use_fista:
                x_new = self._soft_threshold(y - grad / L, self.l1_weight / L)
            else:
                x_new = self._soft_threshold(x - grad / L, self.l1_weight / L)

            # Check convergence
            if np.max(np.abs(x_new - x)) < self.tol:
                f_val = func(x_new) + self.l1_weight * np.sum(np.abs(x_new))
                return OptimizationResult(
                    x=x_new,
                    fun=f_val,
                    success=True,
                    message="Converged",
                    nit=i + 1,
                    nfev=n_calls,
                )

            # FISTA momentum update
            if self.use_fista:
                # Cap t to prevent overflow in long runs
                t_new = min((1 + np.sqrt(1 + 4 * t * t)) / 2, 1e8)
                y = x_new + (t - 1) / t_new * (x_new - x)
                t = t_new

            x = x_new

        f_val = func(x) + self.l1_weight * np.sum(np.abs(x))
        return OptimizationResult(
            x=x,
            fun=f_val,
            success=False,
            message="Max iterations reached",
            nit=self.max_iter,
            nfev=n_calls,
        )


# CMA-ES requires optional cma package
_CMA_AVAILABLE = False
try:
    import cma
    _CMA_AVAILABLE = True
except ImportError:
    pass


if _CMA_AVAILABLE:
    @register_optimizer(
        "cmaes",
        description="CMA-ES - Covariance Matrix Adaptation Evolution Strategy",
        aliases=["cma", "evolution_strategy"],
        category="global",
    )
    class CMAESOptimizer(BaseOptimizer):
        """
        CMA-ES (Covariance Matrix Adaptation Evolution Strategy) optimizer.

        A state-of-the-art evolutionary algorithm for black-box optimization.
        Adapts the covariance matrix of the search distribution to efficiently
        explore the search space.

        Features:
        - No gradient required
        - Handles ill-conditioned problems
        - Invariant to monotonic transformations
        - Good for high-dimensional problems (10-100+ dims)

        Requires: pip install cma

        Example:
            >>> optimizer = CMAESOptimizer(sigma0=0.5)
            >>> result = optimizer.minimize(func, x0, bounds=bounds)
        """

        def __init__(
            self,
            sigma0: float = 0.5,
            tol: float = 1e-8,
            max_iter: int = 1000,
            popsize: int = None,
            seed: int = None,
            config: Optional[OptimizerConfig] = None,
        ):
            """
            Initialize CMA-ES optimizer.

            Args:
                sigma0: Initial step size (standard deviation)
                tol: Tolerance for convergence
                max_iter: Maximum iterations
                popsize: Population size (None = automatic)
                seed: Random seed for reproducibility
                config: Optional optimizer configuration
            """
            super().__init__(config)
            self.sigma0 = sigma0
            self.tol = tol
            self.max_iter = max_iter
            self.popsize = popsize
            self.seed = seed

        @property
        def name(self) -> str:
            return "CMA-ES"

        @property
        def supports_bounds(self) -> bool:
            return True

        def minimize(
            self,
            func: Callable[[np.ndarray], float],
            x0: np.ndarray,
            bounds: List[Tuple[float, float]] = None,
            **kwargs,
        ) -> OptimizationResult:
            x0 = np.asarray(x0)

            options = {
                'tolfun': self.tol,
                'maxiter': self.max_iter,
                'verbose': -9,  # Suppress output
            }

            if self.popsize is not None:
                options['popsize'] = self.popsize
            if self.seed is not None:
                options['seed'] = self.seed
            if bounds is not None:
                bounds_arr = np.array(bounds)
                options['bounds'] = [bounds_arr[:, 0].tolist(), bounds_arr[:, 1].tolist()]

            es = cma.CMAEvolutionStrategy(x0, self.sigma0, options)
            es.optimize(func)
            result = es.result

            return OptimizationResult(
                x=result.xbest,
                fun=result.fbest,
                success=not es.stop(),
                message=str(es.stop()),
                nit=result.iterations,
                nfev=result.evaluations,
            )


@register_optimizer(
    "newton_cg",
    description="Newton-CG - Truncated Newton with Conjugate Gradient",
    aliases=["ncg", "truncated_newton"],
    category="local",
)
class NewtonCGOptimizer(BaseOptimizer):
    """
    Newton-CG (Truncated Newton) optimizer.

    Uses conjugate gradient to approximately solve the Newton system
    at each iteration. Suitable for large-scale optimization where
    the Hessian is expensive to compute or store.

    Advantages:
    - Converges faster than quasi-Newton for well-conditioned problems
    - Memory efficient (doesn't store full Hessian)
    - Can use Hessian-vector products instead of full Hessian

    Best for:
    - Large-scale smooth optimization
    - Problems where Hessian information is available
    - Well-conditioned problems

    Example:
        >>> optimizer = NewtonCGOptimizer(tol=1e-8)
        >>> result = optimizer.minimize(func, x0, jac=gradient, hess=hessian)
    """

    def __init__(
        self,
        tol: float = 1e-8,
        max_iter: int = 1000,
        config: Optional[OptimizerConfig] = None,
    ):
        """
        Initialize Newton-CG optimizer.

        Args:
            tol: Tolerance for convergence
            max_iter: Maximum number of iterations
            config: Optional optimizer configuration
        """
        super().__init__(config)
        self.tol = tol
        self.max_iter = max_iter

    @property
    def name(self) -> str:
        return "Newton-CG"

    @property
    def requires_gradient(self) -> bool:
        return True

    def minimize(
        self,
        func: Callable[[np.ndarray], float],
        x0: np.ndarray,
        jac: Callable[[np.ndarray], np.ndarray] = None,
        hess: Callable[[np.ndarray], np.ndarray] = None,
        hessp: Callable[[np.ndarray, np.ndarray], np.ndarray] = None,
        **kwargs,
    ) -> OptimizationResult:
        """
        Minimize using Newton-CG.

        Args:
            func: Objective function
            x0: Initial guess
            jac: Gradient function (required)
            hess: Hessian function (optional, will use finite differences if not provided)
            hessp: Hessian-vector product function (alternative to hess)
            **kwargs: Additional scipy.optimize.minimize arguments

        Returns:
            OptimizationResult
        """
        x0 = np.asarray(x0)

        result = minimize(
            func,
            x0,
            method="Newton-CG",
            jac=jac,
            hess=hess,
            hessp=hessp,
            tol=self.tol,
            options={"maxiter": self.max_iter, "disp": False},
            **kwargs,
        )

        return OptimizationResult(
            x=result.x,
            fun=result.fun,
            success=result.success,
            message=result.message,
            nit=getattr(result, "nit", None),
            nfev=getattr(result, "nfev", None),
            jac=getattr(result, "jac", None),
            hess=getattr(result, "hess", None),
        )


@register_optimizer(
    "cg",
    description="Conjugate Gradient - Nonlinear CG for unconstrained optimization",
    aliases=["conjugate_gradient"],
    category="local",
)
class ConjugateGradientOptimizer(BaseOptimizer):
    """
    Nonlinear Conjugate Gradient optimizer.

    Uses the Polak-Ribière formula for the conjugate direction update.
    Memory efficient as it only stores a few vectors regardless of dimension.

    Advantages:
    - Very memory efficient (O(n) storage)
    - Good for very large-scale problems
    - Only requires gradient, not Hessian

    Best for:
    - Very large-scale unconstrained optimization
    - Problems where memory is limited
    - Smooth convex optimization

    Example:
        >>> optimizer = ConjugateGradientOptimizer(tol=1e-6)
        >>> result = optimizer.minimize(func, x0, jac=gradient)
    """

    def __init__(
        self,
        tol: float = 1e-8,
        max_iter: int = 1000,
        config: Optional[OptimizerConfig] = None,
    ):
        """
        Initialize Conjugate Gradient optimizer.

        Args:
            tol: Tolerance for convergence
            max_iter: Maximum number of iterations
            config: Optional optimizer configuration
        """
        super().__init__(config)
        self.tol = tol
        self.max_iter = max_iter

    @property
    def name(self) -> str:
        return "Conjugate Gradient"

    @property
    def requires_gradient(self) -> bool:
        return True

    def minimize(
        self,
        func: Callable[[np.ndarray], float],
        x0: np.ndarray,
        jac: Callable[[np.ndarray], np.ndarray] = None,
        **kwargs,
    ) -> OptimizationResult:
        """
        Minimize using Conjugate Gradient.

        Args:
            func: Objective function
            x0: Initial guess
            jac: Gradient function (required for efficiency)
            **kwargs: Additional scipy.optimize.minimize arguments

        Returns:
            OptimizationResult
        """
        x0 = np.asarray(x0)

        result = minimize(
            func,
            x0,
            method="CG",
            jac=jac,
            tol=self.tol,
            options={"maxiter": self.max_iter, "disp": False},
            **kwargs,
        )

        return OptimizationResult(
            x=result.x,
            fun=result.fun,
            success=result.success,
            message=result.message,
            nit=getattr(result, "nit", None),
            nfev=getattr(result, "nfev", None),
            jac=getattr(result, "jac", None),
        )


# =============================================================================
# Factory Functions
# =============================================================================


def get_optimizer(
    method: str = "bfgs",
    **kwargs,
) -> BaseOptimizer:
    """
    Factory function to get an optimizer by name.

    First checks the auto-discovery registry for the method, then falls
    back to built-in methods. New optimizers registered via @register_optimizer
    are automatically available here.

    Args:
        method: Optimizer name (e.g., 'bfgs', 'nelder_mead', 'l_bfgs_b')
                or any registered method name/alias
        **kwargs: Additional arguments for the optimizer

    Returns:
        Optimizer instance

    Example:
        >>> optimizer = get_optimizer('bfgs', tol=1e-10)
        >>> result = optimizer.minimize(rosenbrock, [0, 0])
        >>>
        >>> # List available optimizers
        >>> from quantpricer.numerics.registry import get_available_optimizers
        >>> get_available_optimizers()
    """
    cls = get_optimizer_class(method)
    if cls is not None:
        return cls(**kwargs)

    available = registry_get_available_optimizers()
    raise ValueError(f"Unknown optimizer: {method}. Available: {available}")
