"""
Diagnostics and Benchmarking for Numerical Methods.

Provides tools for monitoring, profiling, and comparing numerical solvers
and optimizers:
- Convergence history tracking
- Performance profiling
- Standard benchmark problems
- Automatic solver recommendation
- Logging integration

Usage:
    >>> from quantpricer.numerics.diagnostics import (
    ...     ConvergenceTracker,
    ...     benchmark_solvers,
    ...     get_benchmark_problems,
    ... )
    >>>
    >>> # Track convergence
    >>> tracker = ConvergenceTracker()
    >>> result = tracker.solve(solver, func, a, b)
    >>> tracker.plot_convergence()
    >>>
    >>> # Benchmark solvers
    >>> results = benchmark_solvers(['brent', 'bisection', 'ridder'])
    >>> print(results.summary())

References:
    - Moré et al. (1981). "Testing Unconstrained Optimization Software"
    - Jamil & Yang (2013). "A Literature Survey of Benchmark Functions"
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
from numpy.typing import NDArray

logger = logging.getLogger(__name__)


# =============================================================================
# Convergence History Tracking
# =============================================================================


@dataclass
class ConvergencePoint:
    """A single point in convergence history."""
    iteration: int
    x: Union[float, NDArray[np.float64]]
    f_value: float
    residual: Optional[float] = None
    elapsed_time: float = 0.0


@dataclass
class ConvergenceHistory:
    """
    Complete convergence history for a solver run.

    Attributes:
        points: List of convergence points
        solver_name: Name of the solver used
        problem_name: Name of the problem (if known)
        total_time: Total elapsed time
        converged: Whether the solver converged
        final_result: The final result from the solver
    """
    points: List[ConvergencePoint] = field(default_factory=list)
    solver_name: str = ""
    problem_name: str = ""
    total_time: float = 0.0
    converged: bool = False
    final_result: Any = None

    @property
    def iterations(self) -> int:
        """Number of iterations."""
        return len(self.points)

    @property
    def x_history(self) -> List[Union[float, NDArray]]:
        """History of x values."""
        return [p.x for p in self.points]

    @property
    def f_history(self) -> List[float]:
        """History of function values."""
        return [p.f_value for p in self.points]

    @property
    def residual_history(self) -> List[Optional[float]]:
        """History of residuals."""
        return [p.residual for p in self.points]

    def convergence_rate(self) -> Optional[float]:
        """
        Estimate convergence rate from history.

        Returns order of convergence (1=linear, 2=quadratic, etc.)
        Returns None if insufficient data or rate cannot be estimated.
        """
        if len(self.points) < 4:
            return None

        residuals = [p.residual for p in self.points if p.residual is not None]
        if len(residuals) < 4:
            return None

        # Estimate rate from last few iterations
        r = np.array(residuals[-4:])

        # Filter out zero/negative residuals (can happen at convergence or due to noise)
        if np.any(r <= 0):
            # Try to use only positive residuals
            r = r[r > 0]
            if len(r) < 3:
                return None

        # Add small epsilon to prevent log(0), use relative epsilon for numerical stability
        eps = np.finfo(float).eps * np.max(r)
        log_r = np.log(r + eps)

        ratios = []
        for i in range(1, len(log_r) - 1):
            denom = log_r[i] - log_r[i - 1]
            # Require meaningful difference to avoid division by near-zero
            if abs(denom) > 1e-10:
                ratio = (log_r[i + 1] - log_r[i]) / denom
                # Only include reasonable convergence rates
                if 0.5 < ratio < 4:
                    ratios.append(ratio)

        return float(np.mean(ratios)) if ratios else None

    def summary(self) -> str:
        """Return a summary string."""
        lines = [
            f"Convergence History: {self.solver_name}",
            f"  Problem: {self.problem_name or 'unknown'}",
            f"  Iterations: {self.iterations}",
            f"  Converged: {self.converged}",
            f"  Total time: {self.total_time*1000:.2f} ms",
        ]
        if self.points:
            lines.append(f"  Final f-value: {self.points[-1].f_value:.6e}")
            if self.points[-1].residual is not None:
                lines.append(f"  Final residual: {self.points[-1].residual:.6e}")
        rate = self.convergence_rate()
        if rate is not None:
            lines.append(f"  Est. convergence order: {rate:.2f}")
        return "\n".join(lines)


class ConvergenceTracker:
    """
    Wrapper that tracks convergence history of solvers and optimizers.

    Example:
        >>> tracker = ConvergenceTracker()
        >>> solver = get_solver('brent')
        >>> result = tracker.solve(solver, lambda x: x**2 - 2, 0, 2)
        >>> print(tracker.history.summary())
        >>> tracker.plot_convergence()
    """

    def __init__(self, log_level: int = logging.DEBUG):
        """
        Initialize tracker.

        Args:
            log_level: Logging level for convergence messages
        """
        self.history: Optional[ConvergenceHistory] = None
        self.log_level = log_level
        self._func_wrapper = None
        self._iteration = 0
        self._start_time = 0.0

    def _wrap_func(
        self,
        func: Callable,
        history: ConvergenceHistory,
    ) -> Callable:
        """Wrap function to track evaluations.

        Uses closure state for thread-safety when multiple solve() calls
        could be happening on different ConvergenceTracker instances.
        """
        # Use closure variables instead of instance variables for thread-safety
        iteration_counter = [0]  # Mutable container for closure
        start_time = self._start_time
        log_level = self.log_level

        def wrapped(x):
            f_val = func(x)
            elapsed = time.perf_counter() - start_time
            iteration_counter[0] += 1
            iteration = iteration_counter[0]

            # Compute residual for root-finding
            residual = abs(f_val) if np.isscalar(f_val) else np.linalg.norm(f_val)

            point = ConvergencePoint(
                iteration=iteration,
                x=np.copy(x) if isinstance(x, np.ndarray) else x,
                f_value=float(f_val) if np.isscalar(f_val) else float(np.sum(f_val**2)),
                residual=residual,
                elapsed_time=elapsed,
            )
            history.points.append(point)

            logger.log(
                log_level,
                f"Iter {iteration}: x={x}, f={f_val:.6e}, residual={residual:.6e}",
            )

            return f_val

        return wrapped

    def solve(
        self,
        solver,
        func: Callable[[float], float],
        a: float,
        b: float,
        problem_name: str = "",
        **kwargs,
    ):
        """
        Solve with convergence tracking (for scalar root-finding).

        Args:
            solver: Solver instance
            func: Function to find root of
            a: Lower bracket
            b: Upper bracket
            problem_name: Optional name for the problem
            **kwargs: Additional solver arguments

        Returns:
            SolverResult from the solver
        """
        self.history = ConvergenceHistory(
            solver_name=solver.name,
            problem_name=problem_name,
        )
        self._iteration = 0
        self._start_time = time.perf_counter()

        wrapped_func = self._wrap_func(func, self.history)
        result = solver.solve(wrapped_func, a, b, **kwargs)

        self.history.total_time = time.perf_counter() - self._start_time
        self.history.converged = result.converged
        self.history.final_result = result

        logger.info(
            f"{solver.name} {'converged' if result.converged else 'failed'} "
            f"in {self.history.iterations} iterations"
        )

        return result

    def minimize(
        self,
        optimizer,
        func: Callable[[NDArray], float],
        x0: NDArray,
        problem_name: str = "",
        **kwargs,
    ):
        """
        Minimize with convergence tracking.

        Args:
            optimizer: Optimizer instance
            func: Objective function
            x0: Initial guess
            problem_name: Optional name for the problem
            **kwargs: Additional optimizer arguments

        Returns:
            OptimizationResult from the optimizer
        """
        self.history = ConvergenceHistory(
            solver_name=optimizer.name,
            problem_name=problem_name,
        )
        self._iteration = 0
        self._start_time = time.perf_counter()

        wrapped_func = self._wrap_func(func, self.history)
        result = optimizer.minimize(wrapped_func, x0, **kwargs)

        self.history.total_time = time.perf_counter() - self._start_time
        self.history.converged = result.success
        self.history.final_result = result

        logger.info(
            f"{optimizer.name} {'converged' if result.success else 'failed'} "
            f"in {self.history.iterations} function evaluations"
        )

        return result

    def plot_convergence(self, show: bool = True):
        """
        Plot convergence history.

        Requires matplotlib.

        Args:
            show: Whether to call plt.show()
        """
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            raise ImportError("matplotlib is required for plotting: pip install matplotlib")

        if self.history is None or not self.history.points:
            raise ValueError("No convergence history to plot")

        fig, axes = plt.subplots(1, 2, figsize=(12, 4))

        # Plot residual convergence
        residuals = [p.residual for p in self.history.points if p.residual is not None]
        if residuals:
            axes[0].semilogy(range(1, len(residuals) + 1), residuals, 'b-o', markersize=3)
            axes[0].set_xlabel('Iteration')
            axes[0].set_ylabel('Residual')
            axes[0].set_title(f'{self.history.solver_name}: Residual Convergence')
            axes[0].grid(True, alpha=0.3)

        # Plot time per iteration
        times = [p.elapsed_time * 1000 for p in self.history.points]
        axes[1].plot(range(1, len(times) + 1), times, 'g-o', markersize=3)
        axes[1].set_xlabel('Iteration')
        axes[1].set_ylabel('Elapsed Time (ms)')
        axes[1].set_title(f'{self.history.solver_name}: Cumulative Time')
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        if show:
            plt.show()
        return fig


# =============================================================================
# Benchmark Problems
# =============================================================================


@dataclass
class BenchmarkProblem:
    """
    A standard benchmark problem for testing solvers/optimizers.

    Attributes:
        name: Problem name
        func: Objective function
        bounds: Search bounds [(min, max), ...]
        x_opt: Known optimal solution
        f_opt: Known optimal function value
        dimension: Problem dimension
        category: Problem category (e.g., 'unimodal', 'multimodal')
    """
    name: str
    func: Callable
    bounds: List[Tuple[float, float]]
    x_opt: NDArray[np.float64]
    f_opt: float
    dimension: int
    category: str = "general"
    description: str = ""


def rosenbrock(x: NDArray) -> float:
    """Rosenbrock function (banana function)."""
    x = np.asarray(x)
    return sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (1 - x[:-1]) ** 2)


def rastrigin(x: NDArray) -> float:
    """Rastrigin function (highly multimodal)."""
    x = np.asarray(x)
    A = 10
    n = len(x)
    return A * n + sum(xi**2 - A * np.cos(2 * np.pi * xi) for xi in x)


def sphere(x: NDArray) -> float:
    """Sphere function (simple convex)."""
    x = np.asarray(x)
    return np.sum(x**2)


def ackley(x: NDArray) -> float:
    """Ackley function (multimodal with global structure)."""
    x = np.asarray(x)
    n = len(x)
    sum1 = np.sum(x**2)
    sum2 = np.sum(np.cos(2 * np.pi * x))
    return -20 * np.exp(-0.2 * np.sqrt(sum1 / n)) - np.exp(sum2 / n) + 20 + np.e


def beale(x: NDArray) -> float:
    """Beale function (2D, non-convex)."""
    x1, x2 = x[0], x[1]
    return (
        (1.5 - x1 + x1 * x2) ** 2
        + (2.25 - x1 + x1 * x2**2) ** 2
        + (2.625 - x1 + x1 * x2**3) ** 2
    )


def himmelblau(x: NDArray) -> float:
    """Himmelblau function (2D, four equal minima)."""
    x1, x2 = x[0], x[1]
    return (x1**2 + x2 - 11) ** 2 + (x1 + x2**2 - 7) ** 2


def booth(x: NDArray) -> float:
    """Booth function (2D, simple)."""
    x1, x2 = x[0], x[1]
    return (x1 + 2 * x2 - 7) ** 2 + (2 * x1 + x2 - 5) ** 2


def get_benchmark_problems(dimension: int = 2) -> Dict[str, BenchmarkProblem]:
    """
    Get standard benchmark problems.

    Args:
        dimension: Problem dimension (some problems are fixed-dim)

    Returns:
        Dictionary of benchmark problems
    """
    problems = {}

    # Sphere - simple convex
    problems["sphere"] = BenchmarkProblem(
        name="Sphere",
        func=sphere,
        bounds=[(-5.12, 5.12)] * dimension,
        x_opt=np.zeros(dimension),
        f_opt=0.0,
        dimension=dimension,
        category="unimodal",
        description="Simple convex quadratic",
    )

    # Rosenbrock - classic non-convex
    problems["rosenbrock"] = BenchmarkProblem(
        name="Rosenbrock",
        func=rosenbrock,
        bounds=[(-5, 10)] * dimension,
        x_opt=np.ones(dimension),
        f_opt=0.0,
        dimension=dimension,
        category="unimodal",
        description="Banana-shaped valley, classic test problem",
    )

    # Rastrigin - highly multimodal
    problems["rastrigin"] = BenchmarkProblem(
        name="Rastrigin",
        func=rastrigin,
        bounds=[(-5.12, 5.12)] * dimension,
        x_opt=np.zeros(dimension),
        f_opt=0.0,
        dimension=dimension,
        category="multimodal",
        description="Highly multimodal with regular structure",
    )

    # Ackley - multimodal with global structure
    problems["ackley"] = BenchmarkProblem(
        name="Ackley",
        func=ackley,
        bounds=[(-5, 5)] * dimension,
        x_opt=np.zeros(dimension),
        f_opt=0.0,
        dimension=dimension,
        category="multimodal",
        description="Multimodal with nearly flat outer region",
    )

    # 2D-specific problems
    if dimension == 2:
        problems["beale"] = BenchmarkProblem(
            name="Beale",
            func=beale,
            bounds=[(-4.5, 4.5), (-4.5, 4.5)],
            x_opt=np.array([3.0, 0.5]),
            f_opt=0.0,
            dimension=2,
            category="unimodal",
            description="Non-convex with flat regions",
        )

        problems["himmelblau"] = BenchmarkProblem(
            name="Himmelblau",
            func=himmelblau,
            bounds=[(-5, 5), (-5, 5)],
            x_opt=np.array([3.0, 2.0]),  # One of four minima
            f_opt=0.0,
            dimension=2,
            category="multimodal",
            description="Four equal local/global minima",
        )

        problems["booth"] = BenchmarkProblem(
            name="Booth",
            func=booth,
            bounds=[(-10, 10), (-10, 10)],
            x_opt=np.array([1.0, 3.0]),
            f_opt=0.0,
            dimension=2,
            category="unimodal",
            description="Simple 2D quadratic",
        )

    return problems


def get_root_finding_problems() -> Dict[str, dict]:
    """
    Get standard root-finding benchmark problems.

    Returns:
        Dictionary of root-finding problems with func, bracket, and root
    """
    return {
        "polynomial": {
            "name": "x³ - x - 2",
            "func": lambda x: x**3 - x - 2,
            "bracket": (1.0, 2.0),
            "root": 1.5213797068045676,
            "description": "Simple cubic polynomial",
        },
        "trigonometric": {
            "name": "cos(x) - x",
            "func": lambda x: np.cos(x) - x,
            "bracket": (0.0, 1.0),
            "root": 0.7390851332151607,
            "description": "Fixed point of cosine",
        },
        "exponential": {
            "name": "e^x - 3x",
            "func": lambda x: np.exp(x) - 3 * x,
            "bracket": (0.0, 1.0),
            "root": 0.6190612867359451,
            "description": "Exponential vs linear",
        },
        "difficult": {
            "name": "(x-1)³",
            "func": lambda x: (x - 1) ** 3,
            "bracket": (0.0, 2.0),
            "root": 1.0,
            "description": "Triple root (difficult for many methods)",
        },
    }


# =============================================================================
# Benchmarking
# =============================================================================


@dataclass
class BenchmarkResult:
    """Result from a single benchmark run."""
    solver_name: str
    problem_name: str
    success: bool
    final_value: float
    error: float  # Distance from known optimum
    iterations: int
    function_calls: int
    time_seconds: float
    message: str = ""


@dataclass
class BenchmarkReport:
    """Complete benchmark report for multiple solvers/problems."""
    results: List[BenchmarkResult] = field(default_factory=list)
    timestamp: str = ""

    def summary(self) -> str:
        """Generate summary table."""
        if not self.results:
            return "No results"

        # Group by solver
        by_solver: Dict[str, List[BenchmarkResult]] = {}
        for r in self.results:
            by_solver.setdefault(r.solver_name, []).append(r)

        lines = ["Benchmark Summary", "=" * 60]

        for solver_name, solver_results in by_solver.items():
            n_success = sum(1 for r in solver_results if r.success)
            avg_time = np.mean([r.time_seconds for r in solver_results])
            avg_calls = np.mean([r.function_calls for r in solver_results])

            lines.append(f"\n{solver_name}:")
            lines.append(f"  Success rate: {n_success}/{len(solver_results)}")
            lines.append(f"  Avg time: {avg_time*1000:.2f} ms")
            lines.append(f"  Avg function calls: {avg_calls:.1f}")

            # Per-problem results
            for r in solver_results:
                status = "✓" if r.success else "✗"
                lines.append(
                    f"    {status} {r.problem_name}: "
                    f"error={r.error:.2e}, calls={r.function_calls}, "
                    f"time={r.time_seconds*1000:.2f}ms"
                )

        return "\n".join(lines)

    def to_dataframe(self):
        """Convert to pandas DataFrame (requires pandas)."""
        try:
            import pandas as pd
        except ImportError:
            raise ImportError("pandas is required: pip install pandas")

        return pd.DataFrame([
            {
                "solver": r.solver_name,
                "problem": r.problem_name,
                "success": r.success,
                "final_value": r.final_value,
                "error": r.error,
                "iterations": r.iterations,
                "function_calls": r.function_calls,
                "time_ms": r.time_seconds * 1000,
            }
            for r in self.results
        ])


def benchmark_solvers(
    solver_names: List[str],
    problems: Optional[Dict[str, dict]] = None,
    tol: float = 1e-8,
) -> BenchmarkReport:
    """
    Benchmark root-finding solvers on standard problems.

    Args:
        solver_names: List of solver names to benchmark
        problems: Problems to use (default: standard problems)
        tol: Tolerance for solvers

    Returns:
        BenchmarkReport with results

    Example:
        >>> report = benchmark_solvers(['brent', 'bisection', 'itp'])
        >>> print(report.summary())
    """
    from quantpricer.numerics.solvers import get_solver
    from datetime import datetime

    if problems is None:
        problems = get_root_finding_problems()

    report = BenchmarkReport(timestamp=datetime.now().isoformat())

    for solver_name in solver_names:
        solver = get_solver(solver_name, tol=tol)

        for prob_key, prob in problems.items():
            start_time = time.perf_counter()

            try:
                result = solver.solve(prob["func"], prob["bracket"][0], prob["bracket"][1])
                elapsed = time.perf_counter() - start_time

                error = abs(result.root - prob["root"])
                success = result.converged and error < 1e-6

                report.results.append(BenchmarkResult(
                    solver_name=solver.name,
                    problem_name=prob["name"],
                    success=success,
                    final_value=result.root,
                    error=error,
                    iterations=result.iterations or 0,
                    function_calls=result.function_calls or 0,
                    time_seconds=elapsed,
                ))

            except (ValueError, RuntimeError, np.linalg.LinAlgError) as e:
                elapsed = time.perf_counter() - start_time
                report.results.append(BenchmarkResult(
                    solver_name=solver.name,
                    problem_name=prob["name"],
                    success=False,
                    final_value=float('nan'),
                    error=float('inf'),
                    iterations=0,
                    function_calls=0,
                    time_seconds=elapsed,
                    message=str(e),
                ))

    return report


def benchmark_optimizers(
    optimizer_names: List[str],
    problems: Optional[Dict[str, BenchmarkProblem]] = None,
    dimension: int = 2,
    tol: float = 1e-6,
) -> BenchmarkReport:
    """
    Benchmark optimizers on standard problems.

    Args:
        optimizer_names: List of optimizer names to benchmark
        problems: Problems to use (default: standard problems)
        dimension: Problem dimension
        tol: Tolerance for optimizers

    Returns:
        BenchmarkReport with results

    Example:
        >>> report = benchmark_optimizers(['bfgs', 'nelder_mead', 'powell'])
        >>> print(report.summary())
    """
    from quantpricer.numerics.optimization import get_optimizer
    from datetime import datetime

    if problems is None:
        problems = get_benchmark_problems(dimension)

    report = BenchmarkReport(timestamp=datetime.now().isoformat())

    for opt_name in optimizer_names:
        optimizer = get_optimizer(opt_name, tol=tol)

        for prob_key, prob in problems.items():
            # Start from random point within bounds
            rng = np.random.default_rng(42)
            bounds_arr = np.array(prob.bounds)
            x0 = rng.uniform(bounds_arr[:, 0], bounds_arr[:, 1])

            start_time = time.perf_counter()

            try:
                if hasattr(optimizer, 'supports_bounds') and optimizer.supports_bounds:
                    result = optimizer.minimize(prob.func, x0, bounds=prob.bounds)
                else:
                    result = optimizer.minimize(prob.func, x0)
                elapsed = time.perf_counter() - start_time

                error = abs(result.fun - prob.f_opt)
                success = result.success and error < 1e-4

                report.results.append(BenchmarkResult(
                    solver_name=optimizer.name,
                    problem_name=prob.name,
                    success=success,
                    final_value=result.fun,
                    error=error,
                    iterations=result.nit or 0,
                    function_calls=result.nfev or 0,
                    time_seconds=elapsed,
                ))

            except (ValueError, RuntimeError, np.linalg.LinAlgError) as e:
                elapsed = time.perf_counter() - start_time
                report.results.append(BenchmarkResult(
                    solver_name=optimizer.name,
                    problem_name=prob.name,
                    success=False,
                    final_value=float('nan'),
                    error=float('inf'),
                    iterations=0,
                    function_calls=0,
                    time_seconds=elapsed,
                    message=str(e),
                ))

    return report


# =============================================================================
# Solver Recommendation
# =============================================================================


def recommend_solver(
    has_bracket: bool = True,
    has_derivative: bool = False,
    needs_robustness: bool = False,
    needs_speed: bool = False,
) -> str:
    """
    Recommend a root-finding solver based on problem characteristics.

    Args:
        has_bracket: Whether a bracket [a, b] is available
        has_derivative: Whether f'(x) is available
        needs_robustness: Prioritize reliability over speed
        needs_speed: Prioritize speed over reliability

    Returns:
        Recommended solver name
    """
    if has_bracket:
        if needs_robustness:
            return "bisection"
        elif has_derivative and needs_speed:
            return "newton"
        else:
            return "brent"
    else:
        if has_derivative:
            return "newton" if needs_speed else "halley"
        else:
            return "secant"


def recommend_optimizer(
    has_bounds: bool = False,
    has_constraints: bool = False,
    has_gradient: bool = False,
    has_hessian: bool = False,
    is_noisy: bool = False,
    is_multimodal: bool = False,
    n_params: int = 1,
) -> str:
    """
    Recommend an optimizer based on problem characteristics.

    Args:
        has_bounds: Whether bounds are present
        has_constraints: Whether constraints are present
        has_gradient: Whether gradient is available
        has_hessian: Whether Hessian is available
        is_noisy: Whether function is noisy
        is_multimodal: Whether function has multiple minima
        n_params: Number of parameters

    Returns:
        Recommended optimizer name
    """
    if is_multimodal:
        return "dual_annealing"

    if has_constraints:
        return "trust_region" if n_params > 10 else "slsqp"

    if is_noisy:
        return "nelder_mead"

    if has_bounds:
        return "l_bfgs_b"

    if has_gradient:
        return "bfgs"

    if n_params > 20:
        return "powell"

    return "nelder_mead"


# =============================================================================
# Logging Integration
# =============================================================================


def setup_numerics_logging(
    level: int = logging.INFO,
    format_string: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handler: Optional[logging.Handler] = None,
) -> logging.Logger:
    """
    Set up logging for numerics module.

    Args:
        level: Logging level
        format_string: Log format string
        handler: Optional custom handler

    Returns:
        Configured logger
    """
    numerics_logger = logging.getLogger("quantpricer.numerics")
    numerics_logger.setLevel(level)

    if handler is None:
        handler = logging.StreamHandler()

    handler.setFormatter(logging.Formatter(format_string))
    numerics_logger.addHandler(handler)

    return numerics_logger


class SolverLogger:
    """
    Context manager for logging solver/optimizer activity.

    Example:
        >>> with SolverLogger(level=logging.DEBUG):
        ...     result = solver.solve(func, a, b)
    """

    def __init__(self, level: int = logging.INFO):
        self.level = level
        self._previous_level = None
        self._logger = logging.getLogger("quantpricer.numerics")

    def __enter__(self):
        self._previous_level = self._logger.level
        self._logger.setLevel(self.level)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self._logger.setLevel(self._previous_level)
        return False
