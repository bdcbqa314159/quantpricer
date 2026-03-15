"""
Tree Solver Registry and Factory
================================

Factory functions for obtaining tree solver instances.

This module provides the get_tree_solver() factory function that returns
TreeSolver instances based on name, following the same pattern as other
numerics modules (get_linalg_backend, get_differentiation_method, etc.).

Example:
    >>> from quantpricer.numerics.trees import get_tree_solver
    >>>
    >>> # Get default CRR solver
    >>> solver = get_tree_solver()
    >>> result = solver.price(spot=100, strike=100, maturity=1.0,
    ...                       volatility=0.2, rate=0.05)
    >>>
    >>> # Get specific solver
    >>> solver = get_tree_solver("trinomial-kr", stretch=2.0)
    >>> result = solver.price(spot=100, strike=100, maturity=1.0,
    ...                       volatility=0.2, rate=0.05, is_american=True)
"""

from __future__ import annotations

from typing import Dict, List, Type, Union

import numpy as np

from quantpricer.numerics.trees.protocols import (
    BinomialType,
    TrinomialType,
    TreeSolver,
)
from quantpricer.numerics.trees.binomial import BinomialTreeSolver
from quantpricer.numerics.trees.trinomial import TrinomialTreeSolver


# =============================================================================
# Registry
# =============================================================================

# Maps solver names to (SolverClass, tree_type)
_TREE_SOLVERS: Dict[str, tuple] = {}
_TREE_ALIASES: Dict[str, str] = {}


def _register_default_solvers() -> None:
    """Register default tree solvers."""
    # Binomial solvers
    for bt in BinomialType:
        _TREE_SOLVERS[bt.value] = (BinomialTreeSolver, bt)
        _TREE_ALIASES[f"binomial-{bt.value}"] = bt.value

    # Trinomial solvers
    for tt in TrinomialType:
        name = f"trinomial-{tt.value}"
        _TREE_SOLVERS[name] = (TrinomialTreeSolver, tt)
        # Also register short aliases
        _TREE_ALIASES[f"tri-{tt.value}"] = name

    # Common aliases
    _TREE_ALIASES["binomial"] = "crr"
    _TREE_ALIASES["trinomial"] = "trinomial-standard"
    _TREE_ALIASES["kr"] = "trinomial-kr"
    _TREE_ALIASES["boyle"] = "trinomial-boyle"


# Initialize registry
_register_default_solvers()


# =============================================================================
# Factory Functions
# =============================================================================


def get_tree_solver(
    name: str = "crr",
    **kwargs,
) -> Union[BinomialTreeSolver, TrinomialTreeSolver]:
    """
    Get tree solver by name.

    This factory function returns a TreeSolver instance configured
    with the specified tree type and parameters.

    Args:
        name: Solver name. Options:
            - Binomial: 'crr', 'jr', 'lr', 'tian'
            - Trinomial: 'trinomial-standard', 'trinomial-boyle', 'trinomial-kr'
            - Aliases: 'binomial' (=crr), 'trinomial' (=trinomial-standard)
        **kwargs: Additional parameters:
            - stretch: Stretch parameter for trinomial trees (default √3)

    Returns:
        TreeSolver instance (BinomialTreeSolver or TrinomialTreeSolver)

    Example:
        >>> solver = get_tree_solver("crr")
        >>> result = solver.price(spot=100, strike=100, maturity=1.0,
        ...                       volatility=0.2, rate=0.05)

        >>> solver = get_tree_solver("trinomial-kr", stretch=2.0)
        >>> result = solver.price(spot=100, strike=100, maturity=1.0,
        ...                       volatility=0.2, rate=0.05, is_american=True)
    """
    # Resolve aliases
    resolved_name = name.lower()
    if resolved_name in _TREE_ALIASES:
        resolved_name = _TREE_ALIASES[resolved_name]

    if resolved_name not in _TREE_SOLVERS:
        available = get_available_tree_solvers()
        raise ValueError(
            f"Unknown tree solver: {name}. Available: {available}"
        )

    solver_cls, tree_type = _TREE_SOLVERS[resolved_name]

    if solver_cls == BinomialTreeSolver:
        return BinomialTreeSolver(tree_type=tree_type)
    else:
        # Trinomial
        stretch = kwargs.get("stretch", np.sqrt(3.0))
        return TrinomialTreeSolver(tree_type=tree_type, stretch=stretch)


def get_available_tree_solvers() -> List[str]:
    """
    Return list of available tree solver names.

    Returns:
        Sorted list of solver names

    Example:
        >>> solvers = get_available_tree_solvers()
        >>> print(solvers)
        ['crr', 'jr', 'lr', 'tian', 'trinomial-boyle', 'trinomial-kr', 'trinomial-standard']
    """
    return sorted(_TREE_SOLVERS.keys())


def register_tree_solver(
    name: str,
    solver_class: Type[TreeSolver],
    tree_type: Union[BinomialType, TrinomialType],
) -> None:
    """
    Register a custom tree solver.

    This allows extending the tree framework with custom implementations.

    Args:
        name: Name for the solver (used with get_tree_solver)
        solver_class: Class implementing TreeSolver protocol
        tree_type: Type enum for the tree

    Example:
        >>> class CustomTreeSolver:
        ...     # Implement TreeSolver protocol
        ...     pass
        >>> register_tree_solver("custom", CustomTreeSolver, BinomialType.CRR)
    """
    _TREE_SOLVERS[name.lower()] = (solver_class, tree_type)
