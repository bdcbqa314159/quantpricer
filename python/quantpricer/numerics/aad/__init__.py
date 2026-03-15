"""
Adjoint Algorithmic Differentiation (AAD) Module.

Provides automatic differentiation capabilities for efficient computation
of sensitivities (Greeks) in derivatives pricing and XVA calculations.

Key Features:
- JAX-based automatic differentiation
- O(1) complexity for computing all sensitivities (vs O(n) for bump-and-reprice)
- GPU-ready architecture (CPU-only by default)
- Checkpointing for memory management in large computations

Main Components:
- AADConfig: Configuration for AAD computation
- DifferentiableValue: Value wrapper with sensitivity tracking
- compute_sensitivities: Compute all Greeks in single backward pass
- make_differentiable: Decorator to AAD-enable any pricing function

Performance:
- 100-1000x speedup for portfolios with many risk factors
- Machine precision (no finite difference errors)
- ~3-5x cost of single forward pass for ALL sensitivities

References:
    - Giles & Glasserman (2006). "Smoking Adjoints"
    - Capriotti (2011). "Fast Greeks by Algorithmic Differentiation"
    - Huge & Savine (2020). "Differential Machine Learning"

Example:
    >>> from quantpricer.numerics.aad import compute_sensitivities, make_differentiable
    >>> import jax.numpy as jnp
    >>>
    >>> @make_differentiable
    ... def black_scholes_call(S, K, r, sigma, T):
    ...     d1 = (jnp.log(S/K) + (r + sigma**2/2)*T) / (sigma*jnp.sqrt(T))
    ...     d2 = d1 - sigma*jnp.sqrt(T)
    ...     from jax.scipy.stats import norm
    ...     return S * norm.cdf(d1) - K * jnp.exp(-r*T) * norm.cdf(d2)
    >>>
    >>> # Compute all Greeks in single pass
    >>> greeks = compute_sensitivities(
    ...     black_scholes_call,
    ...     inputs={'S': 100.0, 'K': 100.0, 'r': 0.05, 'sigma': 0.2, 'T': 1.0},
    ...     input_names=['S', 'K', 'r', 'sigma', 'T'],
    ... )
    >>> print(f"Delta: {greeks['S']:.4f}, Vega: {greeks['sigma']:.4f}")
"""

from quantpricer.numerics.aad.core import (
    AADConfig,
    AADMode,
    DifferentiableValue,
    SensitivityResult,
    compute_sensitivities,
    compute_second_order_sensitivities,
    make_differentiable,
    batch_compute_sensitivities,
    get_compute_device,
    is_gpu_available,
)

from quantpricer.numerics.aad.tape import (
    ComputationTape,
    CheckpointConfig,
    checkpoint,
    recompute_from_checkpoint,
)

from quantpricer.numerics.aad.utils import (
    verify_gradients,
    gradient_check,
    profile_memory,
    benchmark_aad_vs_bumping,
    FiniteDifferenceMethod,
)


__all__ = [
    # Core AAD
    "AADConfig",
    "AADMode",
    "DifferentiableValue",
    "SensitivityResult",
    "compute_sensitivities",
    "compute_second_order_sensitivities",
    "make_differentiable",
    "batch_compute_sensitivities",
    "get_compute_device",
    "is_gpu_available",
    # Tape/Checkpointing
    "ComputationTape",
    "CheckpointConfig",
    "checkpoint",
    "recompute_from_checkpoint",
    # Utilities
    "verify_gradients",
    "gradient_check",
    "profile_memory",
    "benchmark_aad_vs_bumping",
    "FiniteDifferenceMethod",
]
