"""
Auto-Discovery Registry for Numerical Methods.

Provides decorator-based registration for integrators, differentiators,
solvers, optimizers, and Monte Carlo components, enabling automatic
discovery and registration of new methods.

When you implement a new method:
1. Decorate it with @register_integrator, @register_solver, etc.
2. Done - it's automatically available via get_integrator(), get_solver(), etc.

Example:
    >>> from quantpricer.numerics.registry import register_integrator
    >>>
    >>> @register_integrator("tanh_sinh")
    >>> class TanhSinhIntegrator(BaseIntegrator):
    ...     '''Double exponential quadrature.'''
    ...
    ...     @property
    ...     def name(self) -> str:
    ...         return "Tanh-Sinh Quadrature"
    ...
    ...     def integrate(self, func, a, b):
    ...         # Implementation
    ...         ...
    >>>
    >>> # Immediately available:
    >>> integrator = get_integrator("tanh_sinh")
    >>> get_available_integrators()  # includes "tanh_sinh"
"""

from quantpricer.numerics.registry.base import MethodInfo, NumericsRegistry
from quantpricer.numerics.registry.api import (
    # Integrators
    register_integrator,
    get_available_integrators,
    get_integrator_descriptions,
    get_integrator_info,
    get_integrator_class,
    # Differentiators
    register_differentiator,
    get_available_differentiators,
    get_differentiator_descriptions,
    get_differentiator_info,
    get_differentiator_class,
    # Solvers
    register_solver,
    get_available_solvers,
    get_solver_descriptions,
    get_solver_info,
    get_solver_class,
    # Multi-Dimensional Solvers
    register_multidim_solver,
    get_available_multidim_solvers,
    get_multidim_solver_descriptions,
    get_multidim_solver_info,
    get_multidim_solver_class,
    # Global Optimizers
    register_global_optimizer,
    get_available_global_optimizers,
    get_global_optimizer_descriptions,
    get_global_optimizer_info,
    get_global_optimizer_class,
    # Optimizers
    register_optimizer,
    get_available_optimizers,
    get_optimizer_descriptions,
    get_optimizer_info,
    get_optimizer_class,
    # Path Generators
    register_path_generator,
    get_available_path_generators,
    get_path_generator_descriptions,
    get_path_generator_info,
    get_path_generator_class,
    # MC Engines
    register_mc_engine,
    get_available_mc_engines,
    get_mc_engine_descriptions,
    get_mc_engine_info,
    get_mc_engine_class,
    # Variance Reduction
    register_variance_reduction,
    get_available_variance_reductions,
    get_variance_reduction_descriptions,
    get_variance_reduction_info,
    get_variance_reduction_class,
    # Copulas
    register_copula,
    get_available_copulas,
    get_copula_descriptions,
    get_copula_info,
    get_copula_class,
    # Linear Algebra Backends
    register_linalg_backend,
    get_available_linalg_backends,
    get_linalg_backend_descriptions,
    get_linalg_backend_info,
    get_linalg_backend_class,
    # Utility
    registry_summary,
)

__all__ = [
    # Core classes
    "MethodInfo",
    "NumericsRegistry",
    # Integrators
    "register_integrator",
    "get_available_integrators",
    "get_integrator_descriptions",
    "get_integrator_info",
    "get_integrator_class",
    # Differentiators
    "register_differentiator",
    "get_available_differentiators",
    "get_differentiator_descriptions",
    "get_differentiator_info",
    "get_differentiator_class",
    # Solvers
    "register_solver",
    "get_available_solvers",
    "get_solver_descriptions",
    "get_solver_info",
    "get_solver_class",
    # Multi-Dimensional Solvers
    "register_multidim_solver",
    "get_available_multidim_solvers",
    "get_multidim_solver_descriptions",
    "get_multidim_solver_info",
    "get_multidim_solver_class",
    # Global Optimizers
    "register_global_optimizer",
    "get_available_global_optimizers",
    "get_global_optimizer_descriptions",
    "get_global_optimizer_info",
    "get_global_optimizer_class",
    # Optimizers
    "register_optimizer",
    "get_available_optimizers",
    "get_optimizer_descriptions",
    "get_optimizer_info",
    "get_optimizer_class",
    # Path Generators
    "register_path_generator",
    "get_available_path_generators",
    "get_path_generator_descriptions",
    "get_path_generator_info",
    "get_path_generator_class",
    # MC Engines
    "register_mc_engine",
    "get_available_mc_engines",
    "get_mc_engine_descriptions",
    "get_mc_engine_info",
    "get_mc_engine_class",
    # Variance Reduction
    "register_variance_reduction",
    "get_available_variance_reductions",
    "get_variance_reduction_descriptions",
    "get_variance_reduction_info",
    "get_variance_reduction_class",
    # Copulas
    "register_copula",
    "get_available_copulas",
    "get_copula_descriptions",
    "get_copula_info",
    "get_copula_class",
    # Linear Algebra Backends
    "register_linalg_backend",
    "get_available_linalg_backends",
    "get_linalg_backend_descriptions",
    "get_linalg_backend_info",
    "get_linalg_backend_class",
    # Utility
    "registry_summary",
]
