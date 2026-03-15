"""
ODE solver factory and registry.

Provides factory functions for creating ODE solvers by name,
following the established numerics pattern.
"""

from typing import Optional, Type, Dict, List, Any

from quantpricer.numerics.ode.types import ODEConfig
from quantpricer.numerics.ode.protocols import ODESolver


# Registry for ODE solvers: name -> (class, description, aliases)
_ODE_SOLVER_REGISTRY: Dict[str, tuple[Type, str, List[str]]] = {}


def register_ode_solver(
    name: str,
    description: str,
    aliases: Optional[List[str]] = None,
):
    """
    Decorator to register an ODE solver class.

    Args:
        name: Primary name for the solver
        description: Human-readable description
        aliases: Alternative names for the solver

    Example:
        >>> @register_ode_solver("rk45", "Dormand-Prince RK45", aliases=["dopri5"])
        ... class RK45Solver:
        ...     pass
    """
    aliases = aliases or []

    def decorator(cls: Type) -> Type:
        _ODE_SOLVER_REGISTRY[name] = (cls, description, aliases)
        # Also register aliases
        for alias in aliases:
            _ODE_SOLVER_REGISTRY[alias] = (cls, description, [])
        return cls

    return decorator


def get_ode_solver(
    method: str = "rk45",
    config: Optional[ODEConfig] = None,
    **kwargs,
) -> ODESolver:
    """
    Factory function to create ODE solver by name.

    Args:
        method: Solver method name (rk45, bdf, radau, euler, etc.)
        config: Solver configuration (tolerances, step sizes)
        **kwargs: Additional solver-specific arguments

    Returns:
        ODESolver instance

    Raises:
        ValueError: If method is not recognized

    Example:
        >>> solver = get_ode_solver("rk45", config=ODEConfig(rtol=1e-8))
        >>> result = solver.solve(func, (0, 10), y0)

        >>> # With custom step count for fixed-step methods
        >>> solver = get_ode_solver("rk4", n_steps=1000)
    """
    method_lower = method.lower()

    if method_lower not in _ODE_SOLVER_REGISTRY:
        available = get_available_ode_solvers()
        raise ValueError(
            f"Unknown ODE solver '{method}'. "
            f"Available: {sorted(available.keys())}"
        )

    solver_class, _, _ = _ODE_SOLVER_REGISTRY[method_lower]

    # Pass config if provided
    if config is not None:
        kwargs["config"] = config

    return solver_class(**kwargs)


def get_available_ode_solvers() -> Dict[str, str]:
    """
    Return dictionary of available solvers with descriptions.

    Returns:
        Dict mapping solver name to description (excludes aliases)

    Example:
        >>> solvers = get_available_ode_solvers()
        >>> for name, desc in solvers.items():
        ...     print(f"{name}: {desc}")
    """
    result = {}
    seen_classes = set()

    for name, (cls, desc, aliases) in _ODE_SOLVER_REGISTRY.items():
        # Skip if this is an alias (class already added)
        if cls in seen_classes:
            continue
        seen_classes.add(cls)
        result[name] = desc

    return result


def get_ode_solver_class(method: str) -> Type:
    """
    Get the solver class for a given method name.

    Args:
        method: Solver method name

    Returns:
        Solver class (not instantiated)

    Raises:
        ValueError: If method is not recognized
    """
    method_lower = method.lower()

    if method_lower not in _ODE_SOLVER_REGISTRY:
        available = get_available_ode_solvers()
        raise ValueError(
            f"Unknown ODE solver '{method}'. "
            f"Available: {sorted(available.keys())}"
        )

    solver_class, _, _ = _ODE_SOLVER_REGISTRY[method_lower]
    return solver_class


def recommend_ode_solver(
    is_stiff: Optional[bool] = None,
    accuracy: str = "medium",
    jacobian_available: bool = False,
) -> str:
    """
    Recommend an ODE solver based on problem characteristics.

    Args:
        is_stiff: True for stiff problems, False for non-stiff, None if unknown
        accuracy: "low", "medium", or "high"
        jacobian_available: Whether analytical Jacobian is available

    Returns:
        Recommended solver name

    Example:
        >>> method = recommend_ode_solver(is_stiff=True, accuracy="high")
        >>> solver = get_ode_solver(method)
    """
    # Unknown stiffness -> use auto-switching
    if is_stiff is None:
        return "lsoda"

    # Stiff problems
    if is_stiff:
        if accuracy == "high" and jacobian_available:
            return "radau"
        return "bdf"

    # Non-stiff problems
    if accuracy == "high":
        return "dop853"
    elif accuracy == "low":
        return "rk23"
    return "rk45"


def list_ode_solver_aliases() -> Dict[str, List[str]]:
    """
    Return dictionary mapping primary solver names to their aliases.

    Returns:
        Dict mapping primary name to list of aliases
    """
    result = {}
    seen_classes = set()

    for name, (cls, _, aliases) in _ODE_SOLVER_REGISTRY.items():
        if cls in seen_classes:
            continue
        seen_classes.add(cls)
        if aliases:
            result[name] = aliases

    return result
