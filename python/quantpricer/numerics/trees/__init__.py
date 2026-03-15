"""
Tree Methods for Option Pricing
===============================

Protocol-based tree methods for derivatives pricing.

This module provides:

**Protocols**:
- TreeSolver: Main interface for tree-based option pricing
- LatticeBuilder: Spot price lattice construction
- RateTreeSolver: Interest rate tree models

**Results**:
- TreeResult: Option pricing result with Greeks
- LatticeData: Lattice structure data
- RateTreeResult: Rate tree pricing result

**Lattice Builders**:
- BinomialLatticeBuilder: CRR, JR, LR, Tian
- TrinomialLatticeBuilder: Standard, Boyle, Kamrad-Ritchken
- get_lattice_builder(): Factory function
- create_lattice(): Convenience function

**Enums**:
- BinomialType: CRR, JR, LR, Tian
- TrinomialType: Standard, Boyle, Kamrad-Ritchken
- ExerciseStyle: European, American, Bermudan
- BarrierType: Up/Down, In/Out

**Payoff Helpers**:
- call_payoff, put_payoff, straddle_payoff
- american_exercise, bermudan_exercise
- barrier_knockout

**Backward Induction**:
- backward_induction(): Core pricing algorithm
- price_european_binomial(), price_american_binomial(), price_bermudan_binomial()
- compute_greeks_from_tree(): Greeks from stored tree values
- extract_early_exercise_boundary(): American option boundary

**Tree Solvers**:
- BinomialTreeSolver: Binomial tree implementing TreeSolver protocol
- TrinomialTreeSolver: Trinomial tree implementing TreeSolver protocol
- get_tree_solver(): Factory function for obtaining solvers

**Convergence Acceleration**:
- richardson_extrapolate(): Richardson extrapolation for error reduction
- control_variate_price(): Control variate using European price
- adaptive_tree_price(): Adaptive step selection for target accuracy
- estimate_convergence_order(): Estimate convergence order

**Rate Trees** (numerics.trees.rate_trees):
- HullWhiteTreeSolver: Hull-White one-factor model
- BDTTreeSolver: Black-Derman-Toy model
- BKTreeSolver: Black-Karasinski model
- get_rate_tree_solver(): Factory function

**Multi-Asset Trees**:
- MultiAssetTreeSolver: Correlated two-asset binomial tree
- get_multi_asset_solver(): Factory function
- Spread, basket, best-of, worst-of, exchange options

Example:
    >>> from quantpricer.numerics.trees import get_lattice_builder, create_lattice
    >>>
    >>> # Using factory
    >>> builder = get_lattice_builder("crr")
    >>> lattice = builder.build(spot=100, volatility=0.2, rate=0.05,
    ...                         dividend=0.0, maturity=1.0, n_steps=100)
    >>> print(f"Up factor: {lattice.u:.4f}")
    >>>
    >>> # Using convenience function
    >>> lattice = create_lattice(spot=100, volatility=0.2, rate=0.05,
    ...                          dividend=0.0, maturity=1.0, n_steps=100)
    >>>
    >>> # Using tree solver (recommended high-level API)
    >>> from quantpricer.numerics.trees import get_tree_solver
    >>> solver = get_tree_solver("crr")
    >>> result = solver.price(spot=100, strike=100, maturity=1.0,
    ...                       volatility=0.2, rate=0.05, is_american=True)
    >>> print(f"American option: {result.price:.4f}")
"""

# Protocols and types
from quantpricer.numerics.trees.protocols import (
    # Type aliases
    PayoffFunc,
    ExerciseFunc,
    BarrierFunc,
    # Enums
    BinomialType,
    TrinomialType,
    ExerciseStyle,
    OptionKind,
    BarrierType,
    # Result dataclasses
    TreeResult,
    LatticeData,
    RateTreeResult,
    # Protocols
    LatticeBuilder,
    TreeSolver,
    RateTreeSolver,
    # Payoff helpers
    call_payoff,
    put_payoff,
    straddle_payoff,
    american_exercise,
    bermudan_exercise,
    barrier_knockout,
)

# Lattice builders
from quantpricer.numerics.trees.lattice import (
    BinomialLatticeBuilder,
    TrinomialLatticeBuilder,
    get_lattice_builder,
    create_lattice,
    get_available_lattice_builders,
)

# Backward induction
from quantpricer.numerics.trees.backward_induction import (
    backward_induction,
    compute_greeks_from_tree,
    extract_early_exercise_boundary,
    price_european_binomial,
    price_american_binomial,
    price_bermudan_binomial,
)

# Tree solvers
from quantpricer.numerics.trees.binomial import BinomialTreeSolver
from quantpricer.numerics.trees.trinomial import TrinomialTreeSolver
from quantpricer.numerics.trees.registry import (
    get_tree_solver,
    get_available_tree_solvers,
    register_tree_solver,
)

# Convergence acceleration
from quantpricer.numerics.trees.convergence import (
    richardson_extrapolate,
    control_variate_price,
    adaptive_tree_price,
    estimate_convergence_order,
)

# Rate trees (re-exported for convenience)
from quantpricer.numerics.trees.rate_trees import (
    HullWhiteTreeSolver,
    BDTTreeSolver,
    BKTreeSolver,
    get_rate_tree_solver,
    get_available_rate_tree_solvers,
)

# Multi-asset trees
from quantpricer.numerics.trees.multi_asset import (
    MultiAssetTreeSolver,
    MultiAssetLattice,
    get_multi_asset_solver,
)

__all__ = [
    # Type aliases
    "PayoffFunc",
    "ExerciseFunc",
    "BarrierFunc",
    # Enums
    "BinomialType",
    "TrinomialType",
    "ExerciseStyle",
    "OptionKind",
    "BarrierType",
    # Result dataclasses
    "TreeResult",
    "LatticeData",
    "RateTreeResult",
    # Protocols
    "LatticeBuilder",
    "TreeSolver",
    "RateTreeSolver",
    # Payoff helpers
    "call_payoff",
    "put_payoff",
    "straddle_payoff",
    "american_exercise",
    "bermudan_exercise",
    "barrier_knockout",
    # Lattice builders
    "BinomialLatticeBuilder",
    "TrinomialLatticeBuilder",
    "get_lattice_builder",
    "create_lattice",
    "get_available_lattice_builders",
    # Backward induction
    "backward_induction",
    "compute_greeks_from_tree",
    "extract_early_exercise_boundary",
    "price_european_binomial",
    "price_american_binomial",
    "price_bermudan_binomial",
    # Tree solvers
    "BinomialTreeSolver",
    "TrinomialTreeSolver",
    "get_tree_solver",
    "get_available_tree_solvers",
    "register_tree_solver",
    # Convergence acceleration
    "richardson_extrapolate",
    "control_variate_price",
    "adaptive_tree_price",
    "estimate_convergence_order",
    # Rate trees
    "HullWhiteTreeSolver",
    "BDTTreeSolver",
    "BKTreeSolver",
    "get_rate_tree_solver",
    "get_available_rate_tree_solvers",
    # Multi-asset trees
    "MultiAssetTreeSolver",
    "MultiAssetLattice",
    "get_multi_asset_solver",
]
