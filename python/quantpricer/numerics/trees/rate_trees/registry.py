"""
Rate Tree Solver Registry and Factory
=====================================

Factory functions for obtaining rate tree solver instances.

Example:
    >>> from quantpricer.numerics.trees.rate_trees import get_rate_tree_solver
    >>>
    >>> # Get Hull-White solver
    >>> solver = get_rate_tree_solver("hull_white", a=0.1, sigma=0.01)
    >>> solver.calibrate(discount_curve)
    >>> result = solver.price_bond(maturity=5.0, coupon=0.05)
    >>>
    >>> # Get BDT solver
    >>> solver = get_rate_tree_solver("bdt")
"""

from __future__ import annotations

from typing import Dict, List, Type, Union

from quantpricer.numerics.trees.protocols import RateTreeSolver
from quantpricer.numerics.trees.rate_trees.hull_white import HullWhiteTreeSolver
from quantpricer.numerics.trees.rate_trees.bdt import BDTTreeSolver
from quantpricer.numerics.trees.rate_trees.black_karasinski import BKTreeSolver


# =============================================================================
# Registry
# =============================================================================

_RATE_TREE_SOLVERS: Dict[str, Type[RateTreeSolver]] = {
    "hull_white": HullWhiteTreeSolver,
    "hw": HullWhiteTreeSolver,
    "bdt": BDTTreeSolver,
    "black_derman_toy": BDTTreeSolver,
    "bk": BKTreeSolver,
    "black_karasinski": BKTreeSolver,
}


# =============================================================================
# Factory Functions
# =============================================================================


def get_rate_tree_solver(
    name: str = "hull_white",
    **kwargs,
) -> Union[HullWhiteTreeSolver, BDTTreeSolver, BKTreeSolver]:
    """
    Get rate tree solver by name.

    Args:
        name: Solver name. Options:
            - 'hull_white' or 'hw': Hull-White model
            - 'bdt' or 'black_derman_toy': Black-Derman-Toy model
            - 'bk' or 'black_karasinski': Black-Karasinski model
        **kwargs: Model parameters:
            - a: Mean reversion speed (for HW and BK)
            - sigma: Short rate volatility
            - n_steps_per_year: Tree steps per year

    Returns:
        RateTreeSolver instance

    Example:
        >>> solver = get_rate_tree_solver("hull_white", a=0.1, sigma=0.01)
        >>> solver.calibrate(discount_curve)
        >>> result = solver.price_callable_bond(...)
    """
    name_lower = name.lower().replace("-", "_")

    if name_lower not in _RATE_TREE_SOLVERS:
        available = get_available_rate_tree_solvers()
        raise ValueError(
            f"Unknown rate tree solver: {name}. Available: {available}"
        )

    solver_cls = _RATE_TREE_SOLVERS[name_lower]

    # Filter kwargs to only those accepted by the solver
    if solver_cls == HullWhiteTreeSolver:
        valid_kwargs = {
            k: v for k, v in kwargs.items()
            if k in ('a', 'sigma', 'n_steps_per_year')
        }
    elif solver_cls == BDTTreeSolver:
        valid_kwargs = {
            k: v for k, v in kwargs.items()
            if k in ('n_steps_per_year',)
        }
    else:  # BKTreeSolver
        valid_kwargs = {
            k: v for k, v in kwargs.items()
            if k in ('a', 'sigma', 'n_steps_per_year')
        }

    return solver_cls(**valid_kwargs)


def get_available_rate_tree_solvers() -> List[str]:
    """
    Return list of available rate tree solver names.

    Returns:
        List of solver names (excluding aliases)
    """
    # Return unique solvers (not aliases)
    return ["hull_white", "bdt", "black_karasinski"]
