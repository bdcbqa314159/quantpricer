"""
Utility Functions for AAD.

Provides tools for:
- Gradient verification: Compare AAD against finite differences
- Performance benchmarking: Compare AAD vs bump-and-reprice
- Memory profiling: Track memory usage during computation
- Debugging: Trace computation graphs

These utilities are essential for validating AAD implementations
and optimizing performance.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple
import time
import warnings

import numpy as np

# JAX imports with graceful fallback
try:
    import jax
    import jax.numpy as jnp
    JAX_AVAILABLE = True
except ImportError:
    JAX_AVAILABLE = False
    jnp = np


class FiniteDifferenceMethod(Enum):
    """Method for finite difference approximation."""
    FORWARD = "forward"     # f(x+h) - f(x)) / h
    CENTRAL = "central"     # (f(x+h) - f(x-h)) / 2h
    BACKWARD = "backward"   # (f(x) - f(x-h)) / h


@dataclass
class GradientCheckResult:
    """
    Result of gradient verification.
    """
    passed: bool
    max_abs_error: float
    max_rel_error: float
    input_name: str = ""
    aad_value: float = 0.0
    fd_value: float = 0.0
    details: Dict[str, Dict[str, float]] = field(default_factory=dict)

    def __repr__(self) -> str:
        status = "PASSED" if self.passed else "FAILED"
        return (f"GradientCheckResult({status}, "
                f"max_abs_error={self.max_abs_error:.2e}, "
                f"max_rel_error={self.max_rel_error:.2e})")


@dataclass
class BenchmarkResult:
    """
    Result of performance benchmark.
    """
    aad_time: float
    bump_time: float
    speedup: float
    n_sensitivities: int
    aad_memory_mb: float = 0.0

    def __repr__(self) -> str:
        return (f"BenchmarkResult(speedup={self.speedup:.1f}x, "
                f"AAD={self.aad_time:.4f}s, Bump={self.bump_time:.4f}s, "
                f"n_sensitivities={self.n_sensitivities})")


def verify_gradients(
    func: Callable,
    inputs: Dict[str, float],
    aad_gradients: Dict[str, float],
    eps: float = 1e-6,
    rtol: float = 1e-4,
    atol: float = 1e-6,
    method: FiniteDifferenceMethod = FiniteDifferenceMethod.CENTRAL,
) -> GradientCheckResult:
    """
    Verify AAD gradients against finite differences.

    This is the primary validation tool for ensuring AAD
    implementations are correct.

    Args:
        func: Function to check gradients for
        inputs: Input values
        aad_gradients: AAD-computed gradients to verify
        eps: Finite difference step size
        rtol: Relative tolerance
        atol: Absolute tolerance
        method: Finite difference method

    Returns:
        GradientCheckResult with comparison details

    Example:
        >>> def f(x, y):
        ...     return x**2 + 2*x*y + y**2
        >>>
        >>> from quantpricer.numerics.aad import compute_sensitivities
        >>> inputs = {'x': 1.0, 'y': 2.0}
        >>> aad_grads = compute_sensitivities(f, inputs)
        >>> result = verify_gradients(f, inputs, aad_grads)
        >>> print(result)
        GradientCheckResult(PASSED, max_abs_error=1.23e-10, ...)
    """
    details = {}
    max_abs_error = 0.0
    max_rel_error = 0.0
    worst_input = ""

    for name, aad_grad in aad_gradients.items():
        if name not in inputs:
            continue

        # Compute finite difference gradient
        fd_grad = _finite_difference(func, inputs, name, eps, method)

        # Compute errors
        abs_error = abs(aad_grad - fd_grad)
        denom = max(abs(aad_grad), abs(fd_grad), 1e-10)
        rel_error = abs_error / denom

        details[name] = {
            "aad": aad_grad,
            "fd": fd_grad,
            "abs_error": abs_error,
            "rel_error": rel_error,
        }

        if abs_error > max_abs_error:
            max_abs_error = abs_error
            worst_input = name

        if rel_error > max_rel_error:
            max_rel_error = rel_error

    # Check if passed
    passed = (max_abs_error <= atol) or (max_rel_error <= rtol)

    return GradientCheckResult(
        passed=passed,
        max_abs_error=max_abs_error,
        max_rel_error=max_rel_error,
        input_name=worst_input,
        aad_value=aad_gradients.get(worst_input, 0.0),
        fd_value=details.get(worst_input, {}).get("fd", 0.0),
        details=details,
    )


def gradient_check(
    func: Callable,
    inputs: Dict[str, float],
    input_names: Optional[List[str]] = None,
    eps: float = 1e-6,
    rtol: float = 1e-4,
    atol: float = 1e-6,
) -> GradientCheckResult:
    """
    Compute and verify gradients in one step.

    Convenience function that computes AAD gradients and
    verifies them against finite differences.

    Args:
        func: Function to check
        inputs: Input values
        input_names: Names of inputs to check (default: all)
        eps: Finite difference step size
        rtol: Relative tolerance
        atol: Absolute tolerance

    Returns:
        GradientCheckResult
    """
    if not JAX_AVAILABLE:
        raise RuntimeError("JAX not available for gradient check")

    from quantpricer.numerics.aad.core import compute_sensitivities

    if input_names is None:
        input_names = list(inputs.keys())

    # Compute AAD gradients
    aad_grads = compute_sensitivities(func, inputs, input_names)

    # Verify against finite differences
    return verify_gradients(func, inputs, aad_grads, eps, rtol, atol)


def _finite_difference(
    func: Callable,
    inputs: Dict[str, float],
    param_name: str,
    eps: float,
    method: FiniteDifferenceMethod,
) -> float:
    """
    Compute finite difference gradient for one parameter.

    Args:
        func: Function to differentiate
        inputs: Input values
        param_name: Parameter to differentiate with respect to
        eps: Step size
        method: Finite difference method

    Returns:
        Finite difference gradient
    """
    x0 = inputs[param_name]

    if method == FiniteDifferenceMethod.FORWARD:
        inputs_plus = inputs.copy()
        inputs_plus[param_name] = x0 + eps
        f_plus = func(**inputs_plus)
        f_base = func(**inputs)
        return (f_plus - f_base) / eps

    elif method == FiniteDifferenceMethod.CENTRAL:
        inputs_plus = inputs.copy()
        inputs_plus[param_name] = x0 + eps
        inputs_minus = inputs.copy()
        inputs_minus[param_name] = x0 - eps
        f_plus = func(**inputs_plus)
        f_minus = func(**inputs_minus)
        return (f_plus - f_minus) / (2 * eps)

    else:  # BACKWARD
        inputs_minus = inputs.copy()
        inputs_minus[param_name] = x0 - eps
        f_base = func(**inputs)
        f_minus = func(**inputs_minus)
        return (f_base - f_minus) / eps


def profile_memory(
    func: Callable,
    *args,
    **kwargs,
) -> Tuple[Any, float]:
    """
    Profile memory usage of a function call.

    Args:
        func: Function to profile
        *args: Function arguments
        **kwargs: Function keyword arguments

    Returns:
        Tuple of (result, memory_mb)

    Note:
        Memory profiling requires JAX with GPU backend
        for accurate measurements. CPU backend provides estimates.
    """
    if not JAX_AVAILABLE:
        result = func(*args, **kwargs)
        return result, 0.0

    # Force JIT compilation first
    try:
        # Warm-up run
        _ = func(*args, **kwargs)

        # Actual profiled run
        start_time = time.time()
        result = func(*args, **kwargs)

        # Block until complete
        if hasattr(result, 'block_until_ready'):
            result.block_until_ready()

        elapsed = time.time() - start_time

        # Estimate memory (rough heuristic based on output size)
        if hasattr(result, 'nbytes'):
            memory_mb = result.nbytes / (1024 * 1024)
        elif hasattr(result, 'shape'):
            memory_mb = np.prod(result.shape) * 8 / (1024 * 1024)
        else:
            memory_mb = 0.0

        return result, memory_mb

    except Exception as e:
        warnings.warn(f"Memory profiling failed: {e}")
        result = func(*args, **kwargs)
        return result, 0.0


def benchmark_aad_vs_bumping(
    pricing_func: Callable,
    inputs: Dict[str, float],
    input_names: Optional[List[str]] = None,
    n_iterations: int = 10,
    bump_size: float = 1e-4,
) -> BenchmarkResult:
    """
    Benchmark AAD against traditional bump-and-reprice.

    Compares the performance of computing all sensitivities
    using AAD vs sequential finite differences.

    Args:
        pricing_func: Pricing function
        inputs: Input values
        input_names: Names of inputs to differentiate
        n_iterations: Number of iterations for timing
        bump_size: Step size for bump-and-reprice

    Returns:
        BenchmarkResult with timing comparison

    Example:
        >>> result = benchmark_aad_vs_bumping(
        ...     black_scholes,
        ...     inputs={'S': 100, 'K': 100, 'r': 0.05, 'sigma': 0.2, 'T': 1.0},
        ... )
        >>> print(f"AAD is {result.speedup:.1f}x faster")
    """
    if not JAX_AVAILABLE:
        raise RuntimeError("JAX not available for benchmarking")

    from quantpricer.numerics.aad.core import compute_sensitivities

    if input_names is None:
        input_names = list(inputs.keys())

    n_sensitivities = len(input_names)

    # Warm-up
    _ = compute_sensitivities(pricing_func, inputs, input_names)
    _ = pricing_func(**inputs)

    # Benchmark AAD
    aad_times = []
    for _ in range(n_iterations):
        start = time.time()
        _ = compute_sensitivities(pricing_func, inputs, input_names)
        aad_times.append(time.time() - start)

    aad_time = np.median(aad_times)

    # Benchmark bump-and-reprice
    bump_times = []
    for _ in range(n_iterations):
        start = time.time()
        base_value = pricing_func(**inputs)
        for name in input_names:
            bumped_inputs = inputs.copy()
            bumped_inputs[name] = inputs[name] + bump_size
            _ = pricing_func(**bumped_inputs)
        bump_times.append(time.time() - start)

    bump_time = np.median(bump_times)

    # Calculate speedup
    speedup = bump_time / aad_time if aad_time > 0 else float('inf')

    return BenchmarkResult(
        aad_time=aad_time,
        bump_time=bump_time,
        speedup=speedup,
        n_sensitivities=n_sensitivities,
    )


def numerical_hessian(
    func: Callable,
    inputs: Dict[str, float],
    input_names: Optional[List[str]] = None,
    eps: float = 1e-5,
) -> np.ndarray:
    """
    Compute Hessian matrix using finite differences.

    Useful for verifying second-order AAD derivatives.

    Args:
        func: Function to differentiate
        inputs: Input values
        input_names: Names of inputs (default: all)
        eps: Step size

    Returns:
        Hessian matrix as numpy array
    """
    if input_names is None:
        input_names = list(inputs.keys())

    n = len(input_names)
    H = np.zeros((n, n))

    for i, name_i in enumerate(input_names):
        for j, name_j in enumerate(input_names):
            # Second-order central difference
            inputs_pp = inputs.copy()
            inputs_pp[name_i] += eps
            inputs_pp[name_j] += eps

            inputs_pm = inputs.copy()
            inputs_pm[name_i] += eps
            inputs_pm[name_j] -= eps

            inputs_mp = inputs.copy()
            inputs_mp[name_i] -= eps
            inputs_mp[name_j] += eps

            inputs_mm = inputs.copy()
            inputs_mm[name_i] -= eps
            inputs_mm[name_j] -= eps

            f_pp = func(**inputs_pp)
            f_pm = func(**inputs_pm)
            f_mp = func(**inputs_mp)
            f_mm = func(**inputs_mm)

            H[i, j] = (f_pp - f_pm - f_mp + f_mm) / (4 * eps * eps)

    return H


def trace_computation(
    func: Callable,
    inputs: Dict[str, float],
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Trace computation graph for debugging.

    Provides insight into the JAX computation structure.

    Args:
        func: Function to trace
        inputs: Input values
        verbose: Print trace information

    Returns:
        Dictionary with trace information
    """
    if not JAX_AVAILABLE:
        return {"error": "JAX not available"}

    try:
        # Convert inputs to JAX arrays
        jax_inputs = {k: jnp.array(v) for k, v in inputs.items()}

        # Create abstract trace
        def wrapped(**kwargs):
            return func(**kwargs)

        # Get jaxpr (JAX expression)
        jaxpr = jax.make_jaxpr(lambda: wrapped(**jax_inputs))()

        if verbose:
            print("JAX Computation Graph:")
            print(jaxpr)

        # Extract info
        n_equations = len(jaxpr.eqns)
        primitives = [eqn.primitive.name for eqn in jaxpr.eqns]
        unique_primitives = list(set(primitives))

        return {
            "n_equations": n_equations,
            "primitives": unique_primitives,
            "jaxpr": str(jaxpr),
        }

    except Exception as e:
        return {"error": str(e)}


def sensitivity_report(
    sensitivities: Dict[str, float],
    value: Optional[float] = None,
    normalize: bool = False,
) -> str:
    """
    Generate a formatted sensitivity report.

    Args:
        sensitivities: Dictionary of sensitivities
        value: Base value (optional, for relative sensitivities)
        normalize: If True and value provided, show as % of value

    Returns:
        Formatted string report

    Example:
        >>> report = sensitivity_report(
        ...     {'delta': 0.65, 'vega': 25.3, 'rho': -8.2},
        ...     value=10.5,
        ...     normalize=True
        ... )
        >>> print(report)
    """
    lines = ["=" * 50]
    lines.append("SENSITIVITY REPORT")
    lines.append("=" * 50)

    if value is not None:
        lines.append(f"Base Value: {value:.6f}")
        lines.append("-" * 50)

    # Sort by absolute magnitude
    sorted_sens = sorted(
        sensitivities.items(),
        key=lambda x: abs(x[1]),
        reverse=True
    )

    for name, sens in sorted_sens:
        if normalize and value and value != 0:
            rel = sens / value * 100
            lines.append(f"{name:15s}: {sens:12.6f} ({rel:+.2f}% of value)")
        else:
            lines.append(f"{name:15s}: {sens:12.6f}")

    lines.append("=" * 50)

    return "\n".join(lines)


def compare_sensitivities(
    sens1: Dict[str, float],
    sens2: Dict[str, float],
    labels: Tuple[str, str] = ("Method 1", "Method 2"),
) -> str:
    """
    Compare two sets of sensitivities.

    Useful for comparing different calculation methods.

    Args:
        sens1: First set of sensitivities
        sens2: Second set of sensitivities
        labels: Labels for the two methods

    Returns:
        Formatted comparison report
    """
    lines = ["=" * 70]
    lines.append("SENSITIVITY COMPARISON")
    lines.append("=" * 70)
    lines.append(f"{'Input':15s} | {labels[0]:12s} | {labels[1]:12s} | {'Diff':12s} | {'Rel Diff':10s}")
    lines.append("-" * 70)

    all_keys = set(sens1.keys()) | set(sens2.keys())

    for key in sorted(all_keys):
        v1 = sens1.get(key, float('nan'))
        v2 = sens2.get(key, float('nan'))

        diff = v2 - v1 if not (np.isnan(v1) or np.isnan(v2)) else float('nan')
        denom = max(abs(v1), abs(v2), 1e-10)
        rel_diff = diff / denom if not np.isnan(diff) else float('nan')

        lines.append(
            f"{key:15s} | {v1:12.6f} | {v2:12.6f} | {diff:12.6f} | {rel_diff:10.2e}"
        )

    lines.append("=" * 70)

    return "\n".join(lines)
