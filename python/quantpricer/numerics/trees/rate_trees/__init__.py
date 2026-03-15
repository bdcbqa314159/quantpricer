"""
Rate Tree Solvers
=================

Interest rate tree models implementing RateTreeSolver protocol.

Available Models:
- HullWhiteTreeSolver: Hull-White one-factor model
- BDTTreeSolver: Black-Derman-Toy model
- BKTreeSolver: Black-Karasinski model

All models support:
- Calibration to initial term structure
- Callable/putable bond pricing
- Bermudan swaption pricing
- OAS calculation

Example:
    >>> from quantpricer.numerics.trees.rate_trees import get_rate_tree_solver
    >>> solver = get_rate_tree_solver("hull_white", a=0.1, sigma=0.01)
    >>> solver.calibrate(discount_curve)
    >>> result = solver.price_callable_bond(
    ...     maturity=10.0, coupon=0.05,
    ...     call_schedule=[(2.0, 100), (5.0, 100)],
    ... )
"""

from quantpricer.numerics.trees.rate_trees.hull_white import HullWhiteTreeSolver
from quantpricer.numerics.trees.rate_trees.bdt import BDTTreeSolver
from quantpricer.numerics.trees.rate_trees.black_karasinski import BKTreeSolver
from quantpricer.numerics.trees.rate_trees.registry import (
    get_rate_tree_solver,
    get_available_rate_tree_solvers,
)

__all__ = [
    "HullWhiteTreeSolver",
    "BDTTreeSolver",
    "BKTreeSolver",
    "get_rate_tree_solver",
    "get_available_rate_tree_solvers",
]
