"""
Public API for numerical integration.
"""

from typing import Callable

import numpy as np
from scipy.integrate import quad, fixed_quad

from quantpricer.numerics.registry import (
    get_integrator_class,
    get_available_integrators as registry_get_available_integrators,
)
from quantpricer.numerics.integration.types import IntegrationResult, BaseIntegrator
from quantpricer.numerics.integration.quadrature import simpson_rule


# Import implementations to ensure they are registered
# (This module is imported via __init__.py)
from quantpricer.numerics.integration import implementations as _impl  # noqa: F401


def integrate(
    func: Callable[[float], float],
    a: float,
    b: float,
    method: str = "adaptive",
    tol: float = 1e-10,
    max_evals: int = 1000,
) -> IntegrationResult:
    """
    Integrate a function over [a, b].

    Args:
        func: Function to integrate
        a: Lower limit
        b: Upper limit
        method: 'adaptive' (scipy quad), 'simpson', or 'gauss'
        tol: Tolerance for convergence
        max_evals: Maximum function evaluations

    Returns:
        IntegrationResult with value and error estimate

    Example:
        >>> result = integrate(lambda x: x**2, 0, 1)
        >>> result.value  # Should be ~0.333
    """
    if method == "adaptive":
        value, error = quad(func, a, b, epsabs=tol, epsrel=tol, limit=max_evals)
        return IntegrationResult(value=value, error=error)
    elif method == "simpson":
        value = simpson_rule(func, a, b, n=100)
        return IntegrationResult(value=value)
    elif method == "gauss":
        value, _ = fixed_quad(func, a, b, n=32)
        return IntegrationResult(value=value)
    else:
        raise ValueError(f"Unknown method: {method}")


def integrate_semi_infinite(
    func: Callable[[float], float],
    a: float,
    method: str = "adaptive",  # noqa: ARG001 - unused but part of public API
    tol: float = 1e-10,
) -> IntegrationResult:
    """
    Integrate from a to infinity.

    Useful for option pricing integrals.

    Args:
        func: Function to integrate
        a: Lower limit
        method: Integration method
        tol: Tolerance

    Returns:
        IntegrationResult
    """
    value, error = quad(func, a, np.inf, epsabs=tol, epsrel=tol)
    return IntegrationResult(value=value, error=error)


def get_integrator(
    method: str = "adaptive",
    **kwargs,
) -> BaseIntegrator:
    """
    Factory function to get an integrator by name.

    First checks the auto-discovery registry for the method, then falls
    back to built-in methods. New integrators registered via @register_integrator
    are automatically available here.

    Args:
        method: Integrator name (e.g., 'gauss_legendre', 'simpson', 'adaptive')
                or any registered method name/alias
        **kwargs: Additional arguments for the integrator

    Returns:
        Integrator instance

    Example:
        >>> integrator = get_integrator('gauss_legendre', n_points=64)
        >>> result = integrator.integrate(lambda x: x**2, 0, 1)
        >>>
        >>> # List available integrators
        >>> from quantpricer.numerics.registry import get_available_integrators
        >>> get_available_integrators()
    """
    # Import implementations to ensure registration
    from quantpricer.numerics.integration.implementations import (
        GaussLegendreIntegrator,
        SimpsonIntegrator,
        TrapezoidalIntegrator,
        MonteCarloIntegrator,
        AdaptiveIntegrator,
        RombergIntegrator,
        GaussKronrodIntegrator,
        CompositeIntegrator,
    )

    cls = get_integrator_class(method)
    if cls is not None:
        return cls(**kwargs)

    available = registry_get_available_integrators()
    raise ValueError(f"Unknown method: {method}. Available: {available}")


def numerical_integral(
    func: Callable[[float], float],
    a: float,
    b: float,
    method: str = "adaptive",
    **kwargs,
) -> float:
    """
    Convenience function to compute a definite integral.

    Args:
        func: Function to integrate
        a: Lower limit
        b: Upper limit
        method: Integration method
        **kwargs: Additional arguments for the integrator

    Returns:
        Integral value

    Example:
        >>> numerical_integral(lambda x: x**2, 0, 1)  # ~0.333
    """
    integrator = get_integrator(method, **kwargs)
    return integrator.integrate(func, a, b).value
