"""
Public API for the numerics registry.

Provides decorator-based registration and discovery functions.
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Type, TypeVar

from quantpricer.numerics.registry.base import MethodInfo, NumericsRegistry

T = TypeVar("T")

# Global registry instance
_registry = NumericsRegistry()


# =============================================================================
# Integrator API
# =============================================================================


def register_integrator(
    name: str,
    description: str = "",
    aliases: Optional[List[str]] = None,
    category: str = "",
    **default_kwargs,
) -> Callable[[Type[T]], Type[T]]:
    """
    Decorator to register an integrator implementation.

    When applied to a class, registers it in the global registry,
    making it automatically available via get_integrator().

    Args:
        name: Primary identifier for the method
        description: Human-readable description (for UI/docs)
        aliases: Alternative names for the method
        category: Category for grouping (e.g., "quadrature")
        **default_kwargs: Default constructor arguments

    Example:
        >>> @register_integrator(
        ...     "tanh_sinh",
        ...     description="Double exponential quadrature",
        ...     aliases=["de_quadrature"],
        ... )
        ... class TanhSinhIntegrator(BaseIntegrator):
        ...     pass
    """
    return _registry.register_integrator(
        name, description, aliases, category, **default_kwargs
    )


def get_available_integrators() -> List[str]:
    """Return list of all registered integrator names."""
    return _registry.get_available_integrators()


def get_integrator_descriptions() -> Dict[str, str]:
    """Return descriptions for all registered integrators."""
    return _registry.get_integrator_descriptions()


def get_integrator_info(name: str) -> Optional[MethodInfo]:
    """Get full info about a registered integrator."""
    return _registry.get_integrator_info(name)


def get_integrator_class(name: str) -> Optional[Type]:
    """Get integrator class by name or alias."""
    return _registry.get_integrator_class(name)


# =============================================================================
# Differentiator API
# =============================================================================


def register_differentiator(
    name: str,
    description: str = "",
    aliases: Optional[List[str]] = None,
    category: str = "",
    **default_kwargs,
) -> Callable[[Type[T]], Type[T]]:
    """
    Decorator to register a differentiator implementation.

    Args:
        name: Primary identifier for the method
        description: Human-readable description
        aliases: Alternative names for the method
        category: Category for grouping
        **default_kwargs: Default constructor arguments
    """
    return _registry.register_differentiator(
        name, description, aliases, category, **default_kwargs
    )


def get_available_differentiators() -> List[str]:
    """Return list of all registered differentiator names."""
    return _registry.get_available_differentiators()


def get_differentiator_descriptions() -> Dict[str, str]:
    """Return descriptions for all registered differentiators."""
    return _registry.get_differentiator_descriptions()


def get_differentiator_info(name: str) -> Optional[MethodInfo]:
    """Get full info about a registered differentiator."""
    return _registry.get_differentiator_info(name)


def get_differentiator_class(name: str) -> Optional[Type]:
    """Get differentiator class by name or alias."""
    return _registry.get_differentiator_class(name)


# =============================================================================
# Solver API
# =============================================================================


def register_solver(
    name: str,
    description: str = "",
    aliases: Optional[List[str]] = None,
    category: str = "",
    **default_kwargs,
) -> Callable[[Type[T]], Type[T]]:
    """
    Decorator to register a solver implementation.

    Args:
        name: Primary identifier for the method
        description: Human-readable description
        aliases: Alternative names for the method
        category: Category for grouping
        **default_kwargs: Default constructor arguments
    """
    return _registry.register_solver(
        name, description, aliases, category, **default_kwargs
    )


def get_available_solvers() -> List[str]:
    """Return list of all registered solver names."""
    return _registry.get_available_solvers()


def get_solver_descriptions() -> Dict[str, str]:
    """Return descriptions for all registered solvers."""
    return _registry.get_solver_descriptions()


def get_solver_info(name: str) -> Optional[MethodInfo]:
    """Get full info about a registered solver."""
    return _registry.get_solver_info(name)


def get_solver_class(name: str) -> Optional[Type]:
    """Get solver class by name or alias."""
    return _registry.get_solver_class(name)


# =============================================================================
# Optimizer API
# =============================================================================


def register_optimizer(
    name: str,
    description: str = "",
    aliases: Optional[List[str]] = None,
    category: str = "",
    **default_kwargs,
) -> Callable[[Type[T]], Type[T]]:
    """
    Decorator to register an optimizer implementation.

    Args:
        name: Primary identifier for the method
        description: Human-readable description
        aliases: Alternative names for the method
        category: Category for grouping
        **default_kwargs: Default constructor arguments
    """
    return _registry.register_optimizer(
        name, description, aliases, category, **default_kwargs
    )


def get_available_optimizers() -> List[str]:
    """Return list of all registered optimizer names."""
    return _registry.get_available_optimizers()


def get_optimizer_descriptions() -> Dict[str, str]:
    """Return descriptions for all registered optimizers."""
    return _registry.get_optimizer_descriptions()


def get_optimizer_info(name: str) -> Optional[MethodInfo]:
    """Get full info about a registered optimizer."""
    return _registry.get_optimizer_info(name)


def get_optimizer_class(name: str) -> Optional[Type]:
    """Get optimizer class by name or alias."""
    return _registry.get_optimizer_class(name)


# =============================================================================
# Path Generator API
# =============================================================================


def register_path_generator(
    name: str,
    description: str = "",
    aliases: Optional[List[str]] = None,
    category: str = "",
    **default_kwargs,
) -> Callable[[Type[T]], Type[T]]:
    """
    Decorator to register a path generator implementation.

    Args:
        name: Primary identifier (e.g., "gbm", "heston")
        description: Human-readable description
        aliases: Alternative names for the method
        category: Category for grouping
        **default_kwargs: Default constructor arguments
    """
    return _registry.register_path_generator(
        name, description, aliases, category, **default_kwargs
    )


def get_available_path_generators() -> List[str]:
    """Return list of all registered path generator names."""
    return _registry.get_available_path_generators()


def get_path_generator_descriptions() -> Dict[str, str]:
    """Return descriptions for all registered path generators."""
    return _registry.get_path_generator_descriptions()


def get_path_generator_info(name: str) -> Optional[MethodInfo]:
    """Get full info about a registered path generator."""
    return _registry.get_path_generator_info(name)


def get_path_generator_class(name: str) -> Optional[Type]:
    """Get path generator class by name or alias."""
    return _registry.get_path_generator_class(name)


# =============================================================================
# MC Engine API
# =============================================================================


def register_mc_engine(
    name: str,
    description: str = "",
    aliases: Optional[List[str]] = None,
    category: str = "",
    **default_kwargs,
) -> Callable[[Type[T]], Type[T]]:
    """
    Decorator to register an MC engine implementation.

    Args:
        name: Primary identifier (e.g., "standard", "adaptive")
        description: Human-readable description
        aliases: Alternative names for the method
        category: Category for grouping
        **default_kwargs: Default constructor arguments
    """
    return _registry.register_mc_engine(
        name, description, aliases, category, **default_kwargs
    )


def get_available_mc_engines() -> List[str]:
    """Return list of all registered MC engine names."""
    return _registry.get_available_mc_engines()


def get_mc_engine_descriptions() -> Dict[str, str]:
    """Return descriptions for all registered MC engines."""
    return _registry.get_mc_engine_descriptions()


def get_mc_engine_info(name: str) -> Optional[MethodInfo]:
    """Get full info about a registered MC engine."""
    return _registry.get_mc_engine_info(name)


def get_mc_engine_class(name: str) -> Optional[Type]:
    """Get MC engine class by name or alias."""
    return _registry.get_mc_engine_class(name)


# =============================================================================
# Variance Reduction API
# =============================================================================


def register_variance_reduction(
    name: str,
    description: str = "",
    aliases: Optional[List[str]] = None,
    category: str = "",
    **default_kwargs,
) -> Callable[[Type[T]], Type[T]]:
    """
    Decorator to register a variance reduction implementation.

    Args:
        name: Primary identifier (e.g., "control_variate", "antithetic")
        description: Human-readable description
        aliases: Alternative names for the method
        category: Category for grouping
        **default_kwargs: Default constructor arguments
    """
    return _registry.register_variance_reduction(
        name, description, aliases, category, **default_kwargs
    )


def get_available_variance_reductions() -> List[str]:
    """Return list of all registered variance reduction techniques."""
    return _registry.get_available_variance_reductions()


def get_variance_reduction_descriptions() -> Dict[str, str]:
    """Return descriptions for all registered variance reduction techniques."""
    return _registry.get_variance_reduction_descriptions()


def get_variance_reduction_info(name: str) -> Optional[MethodInfo]:
    """Get full info about a registered variance reduction technique."""
    return _registry.get_variance_reduction_info(name)


def get_variance_reduction_class(name: str) -> Optional[Type]:
    """Get variance reduction class by name or alias."""
    return _registry.get_variance_reduction_class(name)


# =============================================================================
# Copula API
# =============================================================================


def register_copula(
    name: str,
    description: str = "",
    aliases: Optional[List[str]] = None,
    category: str = "",
    **default_kwargs,
) -> Callable[[Type[T]], Type[T]]:
    """
    Decorator to register a copula implementation.

    Args:
        name: Primary identifier (e.g., "gaussian", "t", "clayton")
        description: Human-readable description
        aliases: Alternative names for the method
        category: Category for grouping
        **default_kwargs: Default constructor arguments
    """
    return _registry.register_copula(
        name, description, aliases, category, **default_kwargs
    )


def get_available_copulas() -> List[str]:
    """Return list of all registered copula names."""
    return _registry.get_available_copulas()


def get_copula_descriptions() -> Dict[str, str]:
    """Return descriptions for all registered copulas."""
    return _registry.get_copula_descriptions()


def get_copula_info(name: str) -> Optional[MethodInfo]:
    """Get full info about a registered copula."""
    return _registry.get_copula_info(name)


def get_copula_class(name: str) -> Optional[Type]:
    """Get copula class by name or alias."""
    return _registry.get_copula_class(name)


# =============================================================================
# Linear Algebra Backend API
# =============================================================================


def register_linalg_backend(
    name: str,
    description: str = "",
    aliases: Optional[List[str]] = None,
    category: str = "",
    **default_kwargs,
) -> Callable[[Type[T]], Type[T]]:
    """
    Decorator to register a linear algebra backend implementation.

    Args:
        name: Primary identifier (e.g., "scipy", "numpy", "robust")
        description: Human-readable description
        aliases: Alternative names for the backend
        category: Category for grouping
        **default_kwargs: Default constructor arguments
    """
    return _registry.register_linalg_backend(
        name, description, aliases, category, **default_kwargs
    )


def get_available_linalg_backends() -> List[str]:
    """Return list of all registered linear algebra backend names."""
    return _registry.get_available_linalg_backends()


def get_linalg_backend_descriptions() -> Dict[str, str]:
    """Return descriptions for all registered linear algebra backends."""
    return _registry.get_linalg_backend_descriptions()


def get_linalg_backend_info(name: str) -> Optional[MethodInfo]:
    """Get full info about a registered linear algebra backend."""
    return _registry.get_linalg_backend_info(name)


def get_linalg_backend_class(name: str) -> Optional[Type]:
    """Get linear algebra backend class by name or alias."""
    return _registry.get_linalg_backend_class(name)


# =============================================================================
# Global Optimizer API
# =============================================================================


def register_global_optimizer(
    name: str,
    description: str = "",
    aliases: Optional[List[str]] = None,
    category: str = "",
    **default_kwargs,
) -> Callable[[Type[T]], Type[T]]:
    """
    Decorator to register a global optimizer implementation.

    Args:
        name: Primary identifier (e.g., "dual_annealing", "basin_hopping")
        description: Human-readable description
        aliases: Alternative names for the method
        category: Category for grouping
        **default_kwargs: Default constructor arguments
    """
    return _registry.register_global_optimizer(
        name, description, aliases, category, **default_kwargs
    )


def get_available_global_optimizers() -> List[str]:
    """Return list of all registered global optimizer names."""
    return _registry.get_available_global_optimizers()


def get_global_optimizer_descriptions() -> Dict[str, str]:
    """Return descriptions for all registered global optimizers."""
    return _registry.get_global_optimizer_descriptions()


def get_global_optimizer_info(name: str) -> Optional[MethodInfo]:
    """Get full info about a registered global optimizer."""
    return _registry.get_global_optimizer_info(name)


def get_global_optimizer_class(name: str) -> Optional[Type]:
    """Get global optimizer class by name or alias."""
    return _registry.get_global_optimizer_class(name)


# =============================================================================
# Multi-Dimensional Solver API
# =============================================================================


def register_multidim_solver(
    name: str,
    description: str = "",
    aliases: Optional[List[str]] = None,
    category: str = "",
    **default_kwargs,
) -> Callable[[Type[T]], Type[T]]:
    """
    Decorator to register a multi-dimensional solver implementation.

    Args:
        name: Primary identifier (e.g., "newton_krylov", "broyden1")
        description: Human-readable description
        aliases: Alternative names for the method
        category: Category for grouping
        **default_kwargs: Default constructor arguments
    """
    return _registry.register_multidim_solver(
        name, description, aliases, category, **default_kwargs
    )


def get_available_multidim_solvers() -> List[str]:
    """Return list of all registered multi-dimensional solver names."""
    return _registry.get_available_multidim_solvers()


def get_multidim_solver_descriptions() -> Dict[str, str]:
    """Return descriptions for all registered multi-dimensional solvers."""
    return _registry.get_multidim_solver_descriptions()


def get_multidim_solver_info(name: str) -> Optional[MethodInfo]:
    """Get full info about a registered multi-dimensional solver."""
    return _registry.get_multidim_solver_info(name)


def get_multidim_solver_class(name: str) -> Optional[Type]:
    """Get multi-dimensional solver class by name or alias."""
    return _registry.get_multidim_solver_class(name)


# =============================================================================
# Utility Functions
# =============================================================================


def registry_summary() -> str:
    """Return a summary of all registered methods."""
    return _registry.summary()
