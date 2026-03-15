"""
Lattice Construction for Tree Methods
=====================================

Implementations of LatticeBuilder protocol for binomial and trinomial trees.

Binomial Tree Types:
- CRR (Cox-Ross-Rubinstein): u = exp(σ√Δt), d = 1/u
- JR (Jarrow-Rudd): Equal risk-neutral probabilities (p=0.5)
- LR (Leisen-Reimer): Peizer-Pratt inversion for better ATM convergence
- Tian: Third-moment matching

Trinomial Tree Types:
- Standard: Symmetric with stretch parameter λ
- Boyle: Modified probabilities for stability
- Kamrad-Ritchken: Flexible stretch parameter

Example:
    >>> from quantpricer.numerics.trees import get_lattice_builder
    >>> builder = get_lattice_builder("crr")
    >>> lattice = builder.build(
    ...     spot=100, volatility=0.2, rate=0.05,
    ...     dividend=0.0, maturity=1.0, n_steps=100,
    ... )
    >>> print(f"Up factor: {lattice.u:.4f}, Down factor: {lattice.d:.4f}")

References:
    Cox, Ross, Rubinstein (1979). "Option Pricing: A Simplified Approach"
    Leisen, Reimer (1996). "Binomial Models for Option Valuation"
    Kamrad, Ritchken (1991). "Multinomial Approximating Models"
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Type, Union

import numpy as np
from scipy import stats

from quantpricer.numerics.trees.protocols import (
    BinomialType,
    TrinomialType,
    LatticeBuilder,
    LatticeData,
)


# =============================================================================
# Binomial Lattice Builders
# =============================================================================


@dataclass
class BinomialLatticeBuilder:
    """
    Binomial lattice builder with multiple tree type support.

    Builds recombining binomial trees where spot can move up or down
    at each time step. Different tree types use different formulas
    for calculating up/down factors and probabilities.

    Attributes:
        tree_type: Type of binomial tree (CRR, JR, LR, TIAN)

    Example:
        >>> builder = BinomialLatticeBuilder(BinomialType.CRR)
        >>> lattice = builder.build(spot=100, volatility=0.2, ...)
    """

    tree_type: BinomialType = BinomialType.CRR

    @property
    def name(self) -> str:
        """Builder name."""
        return f"Binomial-{self.tree_type.value.upper()}"

    def build(
        self,
        spot: float,
        volatility: float,
        rate: float,
        dividend: float,
        maturity: float,
        n_steps: int,
    ) -> LatticeData:
        """
        Build binomial price lattice.

        Args:
            spot: Current spot price
            volatility: Annualized volatility
            rate: Risk-free rate (continuous)
            dividend: Dividend yield (continuous)
            maturity: Time to maturity in years
            n_steps: Number of time steps

        Returns:
            LatticeData with spot tree and transition probabilities
        """
        dt = maturity / n_steps
        sigma = volatility
        r = rate
        q = dividend

        # Calculate tree parameters based on type
        if self.tree_type == BinomialType.CRR:
            u, d, p = self._crr_params(sigma, r, q, dt)
        elif self.tree_type == BinomialType.JR:
            u, d, p = self._jr_params(sigma, r, q, dt)
        elif self.tree_type == BinomialType.LR:
            u, d, p = self._lr_params(spot, sigma, r, q, maturity, n_steps)
        elif self.tree_type == BinomialType.TIAN:
            u, d, p = self._tian_params(sigma, r, q, dt)
        else:
            raise ValueError(f"Unknown tree type: {self.tree_type}")

        # Validate probability is in valid range
        if not (0 < p < 1):
            raise ValueError(
                f"Invalid risk-neutral probability p={p:.6f} for tree parameters. "
                f"This typically indicates extreme parameter values: "
                f"dt={dt:.6f}, sigma={sigma:.4f}, r={r:.4f}, q={q:.4f}. "
                f"Consider using more time steps or checking input parameters."
            )

        # Build spot tree (recombining)
        # spot_tree[i, j] = spot at time step i, state j (j up moves)
        spot_tree = np.zeros((n_steps + 1, n_steps + 1))
        for i in range(n_steps + 1):
            for j in range(i + 1):
                spot_tree[i, j] = spot * (u ** j) * (d ** (i - j))

        discount = np.exp(-r * dt)

        return LatticeData(
            spot_tree=spot_tree,
            up_prob=p,
            down_prob=1 - p,
            dt=dt,
            u=u,
            d=d,
            discount=discount,
        )

    def _crr_params(
        self,
        sigma: float,
        r: float,
        q: float,
        dt: float,
    ) -> tuple[float, float, float]:
        """
        Cox-Ross-Rubinstein parameters.

        u = exp(σ√Δt)
        d = 1/u
        p = (exp((r-q)Δt) - d) / (u - d)
        """
        u = np.exp(sigma * np.sqrt(dt))
        d = 1.0 / u
        p = (np.exp((r - q) * dt) - d) / (u - d)
        return u, d, p

    def _jr_params(
        self,
        sigma: float,
        r: float,
        q: float,
        dt: float,
    ) -> tuple[float, float, float]:
        """
        Jarrow-Rudd parameters (equal probabilities).

        u = exp((r-q-σ²/2)Δt + σ√Δt)
        d = exp((r-q-σ²/2)Δt - σ√Δt)
        p = 0.5
        """
        nu = r - q - 0.5 * sigma**2
        u = np.exp(nu * dt + sigma * np.sqrt(dt))
        d = np.exp(nu * dt - sigma * np.sqrt(dt))
        p = 0.5
        return u, d, p

    def _lr_params(
        self,
        spot: float,
        sigma: float,
        r: float,
        q: float,
        T: float,
        n: int,
    ) -> tuple[float, float, float]:
        """
        Leisen-Reimer parameters using Peizer-Pratt inversion.

        Better convergence for ATM options.
        """
        dt = T / n

        # d1 and d2 from Black-Scholes
        d1 = (np.log(spot / spot) + (r - q + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
        d2 = d1 - sigma * np.sqrt(T)

        # For ATM, d1 = (r-q+σ²/2)√T/σ, d2 = d1 - σ√T
        # Simplified for spot = strike (ATM case in parameter calculation)
        d1 = (r - q + 0.5 * sigma**2) * np.sqrt(T) / sigma
        d2 = d1 - sigma * np.sqrt(T)

        # Peizer-Pratt inversion
        def pp_inversion(z: float, n: int) -> float:
            """Peizer-Pratt inversion formula."""
            if abs(z) < 1e-10:
                return 0.5
            # Use odd n for better accuracy
            n_odd = n if n % 2 == 1 else n + 1
            term = z / np.sqrt(n_odd + 1.0 / 3.0 + 0.1 / (n_odd + 1))
            return 0.5 + 0.5 * np.sign(z) * np.sqrt(
                1 - np.exp(-term**2 * (n_odd + 1.0 / 6.0))
            )

        p_prime = pp_inversion(d1, n)
        p = pp_inversion(d2, n)

        # Calculate u and d from p and p'
        # u = exp((r-q)Δt) * p'/p
        # d = (exp((r-q)Δt) - p*u) / (1-p)
        growth = np.exp((r - q) * dt)

        # Guard against p near 0 or 1 to avoid division issues
        # Fall back to CRR if LR probabilities are degenerate
        if p < 1e-10 or p > 1 - 1e-10 or p_prime < 1e-10:
            # Degenerate case - fall back to CRR parameters
            return self._crr_params(sigma, r, q, dt)

        u = growth * p_prime / p
        d = (growth - p * u) / (1 - p)

        return u, d, p

    def _tian_params(
        self,
        sigma: float,
        r: float,
        q: float,
        dt: float,
    ) -> tuple[float, float, float]:
        """
        Tian parameters (third-moment matching).

        Matches first three moments of the lognormal distribution.
        """
        v = np.exp(sigma**2 * dt)
        growth = np.exp((r - q) * dt)

        u = 0.5 * growth * v * (v + 1 + np.sqrt(v**2 + 2 * v - 3))
        d = 0.5 * growth * v * (v + 1 - np.sqrt(v**2 + 2 * v - 3))
        p = (growth - d) / (u - d)

        return u, d, p


# =============================================================================
# Trinomial Lattice Builders
# =============================================================================


@dataclass
class TrinomialLatticeBuilder:
    """
    Trinomial lattice builder with multiple tree type support.

    Builds recombining trinomial trees where spot can move up, middle,
    or down at each time step. Trinomial trees generally converge faster
    than binomial trees.

    Attributes:
        tree_type: Type of trinomial tree (STANDARD, BOYLE, KR)
        stretch: Stretch parameter λ for node spacing (default √3)

    Example:
        >>> builder = TrinomialLatticeBuilder(TrinomialType.STANDARD)
        >>> lattice = builder.build(spot=100, volatility=0.2, ...)
    """

    tree_type: TrinomialType = TrinomialType.STANDARD
    stretch: float = np.sqrt(3.0)  # λ parameter

    @property
    def name(self) -> str:
        """Builder name."""
        return f"Trinomial-{self.tree_type.value.upper()}"

    def build(
        self,
        spot: float,
        volatility: float,
        rate: float,
        dividend: float,
        maturity: float,
        n_steps: int,
    ) -> LatticeData:
        """
        Build trinomial price lattice.

        Args:
            spot: Current spot price
            volatility: Annualized volatility
            rate: Risk-free rate (continuous)
            dividend: Dividend yield (continuous)
            maturity: Time to maturity in years
            n_steps: Number of time steps

        Returns:
            LatticeData with spot tree and transition probabilities
        """
        dt = maturity / n_steps
        sigma = volatility
        r = rate
        q = dividend

        # Calculate tree parameters based on type
        if self.tree_type == TrinomialType.STANDARD:
            u, m, d, pu, pm, pd = self._standard_params(sigma, r, q, dt)
        elif self.tree_type == TrinomialType.BOYLE:
            u, m, d, pu, pm, pd = self._boyle_params(sigma, r, q, dt)
        elif self.tree_type == TrinomialType.KR:
            u, m, d, pu, pm, pd = self._kr_params(sigma, r, q, dt)
        else:
            raise ValueError(f"Unknown tree type: {self.tree_type}")

        # Build spot tree (recombining)
        # For trinomial: at step i, we have 2i+1 nodes
        # spot_tree[i, j] where j ranges from -i to +i (shifted to 0 to 2i)
        n_nodes_max = 2 * n_steps + 1
        spot_tree = np.zeros((n_steps + 1, n_nodes_max))

        for i in range(n_steps + 1):
            for j in range(-i, i + 1):
                # j represents net up moves (can be negative)
                # Shift index: actual_j = j + i (so ranges 0 to 2i)
                idx = j + n_steps  # Center at n_steps
                spot_tree[i, idx] = spot * (u ** max(j, 0)) * (d ** max(-j, 0))

        discount = np.exp(-r * dt)

        return LatticeData(
            spot_tree=spot_tree,
            up_prob=pu,
            mid_prob=pm,
            down_prob=pd,
            dt=dt,
            u=u,
            d=d,
            m=m,
            discount=discount,
        )

    def _standard_params(
        self,
        sigma: float,
        r: float,
        q: float,
        dt: float,
    ) -> tuple[float, float, float, float, float, float]:
        """
        Standard trinomial tree parameters.

        u = exp(λσ√Δt)
        m = 1
        d = exp(-λσ√Δt) = 1/u

        Probabilities derived from moment matching.
        """
        lam = self.stretch
        u = np.exp(lam * sigma * np.sqrt(dt))
        m = 1.0
        d = 1.0 / u

        nu = r - q - 0.5 * sigma**2  # Risk-neutral drift

        # Moment matching for probabilities
        # E[S(t+dt)/S(t)] = exp((r-q)dt)
        # Var[ln(S(t+dt)/S(t))] = σ²dt
        dx = lam * sigma * np.sqrt(dt)  # Log step size

        # Guard against dx = 0 (when sigma = 0 or dt = 0)
        if dx < 1e-14:
            # Zero volatility or zero time step: degenerate to middle node only
            pu = 0.0
            pd = 0.0
            pm = 1.0
        else:
            pu = 0.5 * ((sigma**2 * dt + nu**2 * dt**2) / dx**2 + nu * dt / dx)
            pd = 0.5 * ((sigma**2 * dt + nu**2 * dt**2) / dx**2 - nu * dt / dx)
            pm = 1.0 - pu - pd

            # Ensure probabilities are valid
            pu = np.clip(pu, 0.0, 1.0)
            pd = np.clip(pd, 0.0, 1.0)
            pm = np.clip(pm, 0.0, 1.0)

            # Renormalize (with guard against total = 0)
            total = pu + pm + pd
            if total < 1e-14:
                pu, pm, pd = 0.0, 1.0, 0.0  # Fallback to middle node
            else:
                pu, pm, pd = pu / total, pm / total, pd / total

        return u, m, d, pu, pm, pd

    def _boyle_params(
        self,
        sigma: float,
        r: float,
        q: float,
        dt: float,
    ) -> tuple[float, float, float, float, float, float]:
        """
        Boyle trinomial tree parameters.

        Modified probabilities for better numerical stability.
        """
        lam = self.stretch
        u = np.exp(lam * sigma * np.sqrt(dt))
        m = 1.0
        d = 1.0 / u

        nu = r - q - 0.5 * sigma**2
        growth = np.exp((r - q) * dt)
        var = np.exp(2 * (r - q) * dt + sigma**2 * dt) - growth**2

        # Boyle's probability formulas
        pu = ((var + growth**2 - growth) - (u - 1) * (growth - 1)) / ((u - 1) * (u**2 - 1))
        pd = ((var + growth**2 - growth) - (u**2 - 1) * (growth - 1)) / ((u - 1) * (1 - d) * (u - d))

        # Simplified Boyle formulas (alternative)
        dx = np.log(u)
        pu = ((sigma**2 * dt + nu**2 * dt**2) / (2 * dx**2)) + (nu * dt / (2 * dx))
        pd = ((sigma**2 * dt + nu**2 * dt**2) / (2 * dx**2)) - (nu * dt / (2 * dx))
        pm = 1.0 - pu - pd

        # Ensure valid probabilities
        pu = np.clip(pu, 0.001, 0.998)
        pd = np.clip(pd, 0.001, 0.998)
        pm = 1.0 - pu - pd
        pm = np.clip(pm, 0.001, 0.998)

        # Renormalize
        total = pu + pm + pd
        pu, pm, pd = pu / total, pm / total, pd / total

        return u, m, d, pu, pm, pd

    def _kr_params(
        self,
        sigma: float,
        r: float,
        q: float,
        dt: float,
    ) -> tuple[float, float, float, float, float, float]:
        """
        Kamrad-Ritchken trinomial tree parameters.

        Flexible stretch parameter for improved convergence.
        """
        lam = self.stretch
        nu = r - q - 0.5 * sigma**2

        # Ensure stretch is large enough
        min_stretch = np.sqrt(sigma**2 * dt + nu**2 * dt**2) / (sigma * np.sqrt(dt))
        if lam < min_stretch:
            lam = min_stretch + 0.01

        u = np.exp(lam * sigma * np.sqrt(dt))
        m = 1.0
        d = 1.0 / u

        dx = lam * sigma * np.sqrt(dt)

        # KR probability formulas
        pu = 0.5 * ((sigma**2 * dt + nu**2 * dt**2) / dx**2 + nu * dt / dx)
        pd = 0.5 * ((sigma**2 * dt + nu**2 * dt**2) / dx**2 - nu * dt / dx)
        pm = 1.0 - pu - pd

        # Ensure valid probabilities
        pu = np.clip(pu, 0.0, 1.0)
        pd = np.clip(pd, 0.0, 1.0)
        pm = np.clip(pm, 0.0, 1.0)

        total = pu + pm + pd
        if total > 0:
            pu, pm, pd = pu / total, pm / total, pd / total

        return u, m, d, pu, pm, pd


# =============================================================================
# Registry and Factory
# =============================================================================

# Registry mapping names to builder classes
_LATTICE_BUILDERS: Dict[str, Type[Union[BinomialLatticeBuilder, TrinomialLatticeBuilder]]] = {}
_LATTICE_ALIASES: Dict[str, str] = {}


def _register_default_builders() -> None:
    """Register default lattice builders."""
    # Binomial builders
    for bt in BinomialType:
        _LATTICE_BUILDERS[bt.value] = BinomialLatticeBuilder
        _LATTICE_ALIASES[f"binomial-{bt.value}"] = bt.value

    # Trinomial builders
    for tt in TrinomialType:
        name = f"trinomial-{tt.value}"
        _LATTICE_BUILDERS[name] = TrinomialLatticeBuilder
        _LATTICE_ALIASES[tt.value] = name

    # Common aliases
    _LATTICE_ALIASES["binomial"] = "crr"  # Default binomial is CRR
    _LATTICE_ALIASES["trinomial"] = "trinomial-standard"  # Default trinomial


# Initialize registry
_register_default_builders()


def get_lattice_builder(
    name: str = "crr",
    **kwargs,
) -> Union[BinomialLatticeBuilder, TrinomialLatticeBuilder]:
    """
    Get lattice builder by name.

    Args:
        name: Builder name. Options:
            - Binomial: 'crr', 'jr', 'lr', 'tian'
            - Trinomial: 'trinomial-standard', 'trinomial-boyle', 'trinomial-kr'
            - Aliases: 'binomial' (=crr), 'trinomial' (=trinomial-standard)
        **kwargs: Additional parameters (e.g., stretch for trinomial)

    Returns:
        LatticeBuilder instance

    Example:
        >>> builder = get_lattice_builder("crr")
        >>> lattice = builder.build(spot=100, volatility=0.2, ...)

        >>> builder = get_lattice_builder("trinomial-kr", stretch=2.0)
    """
    # Resolve aliases
    resolved_name = name.lower()
    if resolved_name in _LATTICE_ALIASES:
        resolved_name = _LATTICE_ALIASES[resolved_name]

    if resolved_name not in _LATTICE_BUILDERS:
        available = list(_LATTICE_BUILDERS.keys())
        raise ValueError(
            f"Unknown lattice builder: {name}. Available: {available}"
        )

    builder_cls = _LATTICE_BUILDERS[resolved_name]

    # Determine tree type and create builder
    if builder_cls == BinomialLatticeBuilder:
        tree_type = BinomialType(resolved_name)
        return BinomialLatticeBuilder(tree_type=tree_type)
    else:
        # Trinomial - extract type from name
        type_name = resolved_name.replace("trinomial-", "")
        tree_type = TrinomialType(type_name)
        stretch = kwargs.get("stretch", np.sqrt(3.0))
        return TrinomialLatticeBuilder(tree_type=tree_type, stretch=stretch)


def create_lattice(
    spot: float,
    volatility: float,
    rate: float,
    dividend: float,
    maturity: float,
    n_steps: int,
    builder: str = "crr",
    **kwargs,
) -> LatticeData:
    """
    Convenience function to create a lattice directly.

    Args:
        spot: Current spot price
        volatility: Annualized volatility
        rate: Risk-free rate
        dividend: Dividend yield
        maturity: Time to maturity
        n_steps: Number of steps
        builder: Builder name (default 'crr')
        **kwargs: Additional builder parameters

    Returns:
        LatticeData

    Example:
        >>> lattice = create_lattice(
        ...     spot=100, volatility=0.2, rate=0.05, dividend=0.0,
        ...     maturity=1.0, n_steps=100, builder="crr",
        ... )
    """
    lattice_builder = get_lattice_builder(builder, **kwargs)
    return lattice_builder.build(
        spot=spot,
        volatility=volatility,
        rate=rate,
        dividend=dividend,
        maturity=maturity,
        n_steps=n_steps,
    )


def get_available_lattice_builders() -> List[str]:
    """Return list of available lattice builder names."""
    return sorted(_LATTICE_BUILDERS.keys())
