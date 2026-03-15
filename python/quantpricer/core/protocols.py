"""
Core protocols defining interfaces for quantpricer components.

These protocols establish consistent interfaces that instruments, pricers,
and other components should implement for interoperability.

Design Principles:
- Use Protocol for structural subtyping (duck typing with type checking)
- Keep protocols minimal - only essential methods
- Use runtime_checkable for isinstance() support where needed

Protocols Defined:
- Instrument protocols: Instrument, HasCashflows, HasMaturity, HasStartDate, Collateralizable
- Underlying protocols: Underlying, DefaultableUnderlying
- Composite: CompositeInstrument
- Pricing: Priceable, HasNPV, HasGreeks, HasDuration
- Curves: DiscountCurveProtocol, CreditCurveProtocol, VolatilitySurfaceProtocol
- Context: PricingContext
- Methodology: PricingMethodology, MonteCarloMethodology, TreeMethodology, PDEMethodology
- Models: StochasticModel, Calibratable
- Serialization: See quantpricer.core.serialization.Serializable
"""

from __future__ import annotations

from abc import abstractmethod
from datetime import date
from enum import Enum
from typing import TYPE_CHECKING, Any, Dict, Protocol, TypeVar, runtime_checkable

from quantpricer.core.enums import Currency, TradeState

# Import for type hints only - avoid circular imports
if TYPE_CHECKING:
    from quantpricer.core_engine.engine.pricing.methodology import NumericsConfig


# Type variable for generic instrument types
InstrumentT = TypeVar("InstrumentT", bound="Instrument")
ResultT = TypeVar("ResultT")


# =============================================================================
# Instrument Protocols
# =============================================================================


@runtime_checkable
class Instrument(Protocol):
    """
    Base protocol for all tradeable instruments.

    All instruments should implement these core properties and methods
    for consistent handling across the library.

    Example:
        >>> def process_instrument(inst: Instrument) -> float:
        ...     if inst.state(date.today()) == TradeState.EXPIRED:
        ...         return 0.0
        ...     return inst.notional
    """

    @property
    def notional(self) -> float:
        """Principal/notional amount of the instrument."""
        ...  # pragma: no cover

    @property
    def currency(self) -> str:
        """Currency code (e.g., 'USD', 'EUR')."""
        ...  # pragma: no cover

    def time_to_maturity(self, obs_date: date) -> float:
        """
        Time to maturity in years from observation date.

        Args:
            obs_date: Date from which to calculate time to maturity

        Returns:
            Time to maturity in years (can be negative if expired)
        """
        ...  # pragma: no cover

    def state(self, obs_date: date) -> TradeState:
        """
        Current state of the instrument.

        Args:
            obs_date: Date to check state

        Returns:
            TradeState: FORWARD, PENDING, LIVE, or EXPIRED
        """
        ...  # pragma: no cover


@runtime_checkable
class HasCashflows(Protocol):
    """Protocol for instruments with scheduled cashflows."""

    def cashflow_schedule(self, obs_date: date) -> list[dict[str, Any]]:
        """
        Generate schedule of future cashflows.

        Args:
            obs_date: Only return cashflows after this date

        Returns:
            List of dicts with keys: date, amount, type, currency
        """
        ...  # pragma: no cover


@runtime_checkable
class HasMaturity(Protocol):
    """Protocol for instruments with a defined maturity date."""

    @property
    def maturity_date(self) -> date:
        """Maturity/end date of the instrument."""
        ...  # pragma: no cover


@runtime_checkable
class HasStartDate(Protocol):
    """Protocol for instruments with a start date."""

    @property
    def start_date(self) -> date:
        """Start/effective date of the instrument."""
        ...  # pragma: no cover


@runtime_checkable
class Collateralizable(Protocol):
    """Protocol for instruments that can serve as collateral."""

    def collateral_value(self, obs_date: date) -> float:
        """
        Current collateral value.

        Args:
            obs_date: Valuation date

        Returns:
            Market value for collateral purposes
        """
        ...  # pragma: no cover

    @property
    def haircut(self) -> float:
        """Haircut percentage applied to collateral value."""
        ...  # pragma: no cover


# =============================================================================
# Underlying Asset Protocol
# =============================================================================


@runtime_checkable
class Underlying(Protocol):
    """
    Protocol for any asset that can serve as an underlying for derivatives.

    This is the key abstraction enabling polymorphic derivatives:
    - Forward(underlying=bond) or Forward(underlying=stock)
    - TRS(underlying=loan) or TRS(underlying=bond)
    - Option(underlying=forward) for swaptions, etc.

    Any instrument implementing this protocol can be wrapped by derivatives.

    Example:
        >>> def price_forward(underlying: Underlying, delivery: date, strike: float):
        ...     fwd_price = underlying.forward_price(obs_date, delivery, context)
        ...     return (fwd_price - strike) * context.discount_factor(delivery)
    """

    def spot_price(self, obs_date: date) -> float:
        """
        Current spot/market price of the asset.

        Args:
            obs_date: Observation date

        Returns:
            Current market price (clean price for bonds, spot for equities)
        """
        ...  # pragma: no cover

    def forward_price(
        self,
        obs_date: date,
        delivery_date: date,
        discount_curve: "DiscountCurveProtocol",
    ) -> float:
        """
        Forward price for delivery at future date.

        Implements cost-of-carry: F = S * exp(r*T) - PV(income)
        where income is coupons, dividends, etc.

        Args:
            obs_date: Observation date
            delivery_date: Forward delivery date
            discount_curve: Curve for discounting and carry calculation

        Returns:
            Forward price for delivery at delivery_date
        """
        ...  # pragma: no cover

    def income_between(
        self,
        start_date: date,
        end_date: date,
        discount_curve: DiscountCurveProtocol | None = None,
    ) -> float:
        """
        Present value of income (coupons, dividends) between dates.

        Args:
            start_date: Start of period
            end_date: End of period
            discount_curve: Optional curve for PV calculation

        Returns:
            PV of income payments in the period (0 if none)
        """
        ...  # pragma: no cover

    @property
    def asset_class(self) -> str:
        """
        Asset class identifier.

        Returns:
            One of: 'equity', 'fixed_income', 'fx', 'commodity', 'credit', 'rates'
        """
        ...  # pragma: no cover


@runtime_checkable
class DefaultableUnderlying(Underlying, Protocol):
    """
    Extension of Underlying for assets with credit risk.

    Used for credit derivatives (CDS, TRS on risky bonds, CLN, etc.)
    """

    @property
    def issuer(self) -> str:
        """Issuer/reference entity name."""
        ...  # pragma: no cover

    @property
    def recovery_rate(self) -> float:
        """Expected recovery rate (0 to 1) if default occurs."""
        ...  # pragma: no cover

    @property
    def seniority(self) -> str:
        """Seniority level (e.g., 'SENIOR', 'SUBORDINATED')."""
        ...  # pragma: no cover

    def survival_adjusted_value(
        self,
        obs_date: date,
        horizon: date,
        credit_curve: "CreditCurveProtocol",
        discount_curve: "DiscountCurveProtocol",
    ) -> float:
        """
        Expected value accounting for default probability.

        Args:
            obs_date: Observation date
            horizon: Valuation horizon
            credit_curve: Issuer credit curve
            discount_curve: Risk-free discount curve

        Returns:
            Survival-weighted expected value
        """
        ...  # pragma: no cover


# =============================================================================
# Composite Instrument Protocol
# =============================================================================


@runtime_checkable
class CompositeInstrument(Protocol):
    """
    Protocol for instruments composed of other instruments.

    Examples:
    - AssetSwap = Bond + IRS
    - Straddle = Call + Put
    - Calendar Spread = Near Future - Far Future
    - Structured Note = Bond + Embedded Option

    Enables systematic decomposition for pricing and risk.

    Example:
        >>> def price_composite(inst: CompositeInstrument, context: PricingContext):
        ...     total = 0.0
        ...     for name, component, weight in inst.components():
        ...         component_price = price(component, context)
        ...         total += weight * component_price
        ...     return total
    """

    def components(self) -> list[tuple[str, Any, float]]:
        """
        Return constituent instruments with weights.

        Returns:
            List of (name, instrument, weight) tuples.
            Weight is typically +1 (long) or -1 (short).

        Example:
            >>> asset_swap.components()
            [("bond", bond_instance, 1.0), ("swap", swap_instance, 1.0)]
        """
        ...  # pragma: no cover

    @property
    def is_decomposable(self) -> bool:
        """
        Whether this instrument can be priced by decomposition.

        Some composites have interaction effects (e.g., callable bonds)
        that prevent simple sum-of-parts pricing.
        """
        ...  # pragma: no cover


# =============================================================================
# Pricing Protocols
# =============================================================================


@runtime_checkable
class Priceable(Protocol):
    """Protocol for objects that can be priced."""

    def price(self, valuation_date: date, **kwargs) -> Any:
        """
        Calculate price/value.

        Args:
            valuation_date: Date for valuation
            **kwargs: Pricing parameters (curves, rates, etc.)

        Returns:
            Pricing result (type depends on implementation)
        """
        ...  # pragma: no cover


@runtime_checkable
class HasNPV(Protocol):
    """Protocol for pricing results with NPV."""

    @property
    def npv(self) -> float:
        """Net present value."""
        ...  # pragma: no cover


@runtime_checkable
class HasGreeks(Protocol):
    """Protocol for pricing results with Greek sensitivities."""

    @property
    def delta(self) -> float:
        """First-order sensitivity to underlying."""
        ...  # pragma: no cover

    @property
    def gamma(self) -> float:
        """Second-order sensitivity to underlying."""
        ...  # pragma: no cover

    @property
    def vega(self) -> float:
        """Sensitivity to volatility."""
        ...  # pragma: no cover

    @property
    def theta(self) -> float:
        """Time decay."""
        ...  # pragma: no cover

    @property
    def rho(self) -> float:
        """Sensitivity to interest rates."""
        ...  # pragma: no cover


@runtime_checkable
class HasDuration(Protocol):
    """Protocol for fixed income pricing results."""

    @property
    def duration(self) -> float:
        """Modified duration."""
        ...  # pragma: no cover

    @property
    def convexity(self) -> float:
        """Convexity."""
        ...  # pragma: no cover

    @property
    def dv01(self) -> float:
        """Dollar value of 1bp rate move."""
        ...  # pragma: no cover


# =============================================================================
# Curve Protocols
# =============================================================================


@runtime_checkable
class DiscountCurveProtocol(Protocol):
    """Protocol for discount curves."""

    def discount_factor(self, t: float) -> float:
        """
        Get discount factor for time t.

        Args:
            t: Time in years from reference date

        Returns:
            Discount factor
        """
        ...  # pragma: no cover

    def zero_rate(self, t: float) -> float:
        """
        Get zero rate for time t.

        Args:
            t: Time in years from reference date

        Returns:
            Continuously compounded zero rate
        """
        ...  # pragma: no cover

    def forward_rate(self, t1: float, t2: float) -> float:
        """
        Get forward rate between t1 and t2.

        Args:
            t1: Start time in years
            t2: End time in years

        Returns:
            Forward rate for period [t1, t2]
        """
        ...  # pragma: no cover


@runtime_checkable
class CreditCurveProtocol(Protocol):
    """Protocol for credit/hazard rate curves."""

    def survival_probability(self, t: float) -> float:
        """
        Probability of survival to time t.

        Args:
            t: Time in years

        Returns:
            Survival probability
        """
        ...  # pragma: no cover

    def hazard_rate(self, t: float) -> float:
        """
        Instantaneous hazard rate at time t.

        Args:
            t: Time in years

        Returns:
            Hazard rate
        """
        ...  # pragma: no cover

    def default_probability(self, t: float) -> float:
        """
        Cumulative probability of default by time t.

        Args:
            t: Time in years

        Returns:
            Default probability = 1 - survival_probability
        """
        ...  # pragma: no cover


@runtime_checkable
class VolatilitySurfaceProtocol(Protocol):
    """Protocol for volatility surfaces."""

    def get_vol(
        self,
        expiry: float,
        strike: float,
        forward: float | None = None,
    ) -> float:
        """
        Get volatility for given expiry and strike.

        Args:
            expiry: Time to expiry in years
            strike: Strike price/rate
            forward: Forward price/rate (for moneyness calculation)

        Returns:
            Volatility (interpretation depends on vol_type)
        """
        ...  # pragma: no cover

    def atm_vol(self, expiry: float) -> float:
        """
        Get ATM volatility for given expiry.

        Args:
            expiry: Time to expiry in years

        Returns:
            ATM volatility
        """
        ...  # pragma: no cover


# =============================================================================
# Pricing Context Protocol
# =============================================================================


@runtime_checkable
class PricingContext(Protocol):
    """
    Unified market data provider for pricing.

    This protocol standardizes how pricers access market data, eliminating
    the need for inconsistent parameter signatures across pricers.

    Instead of:
        pricer.price(date, discount_curve, credit_curve, vol_surface, fx_rate, ...)

    We use:
        pricer.price(context)  # Context provides all market data

    Example:
        >>> class MarketDataContext:
        ...     def __init__(self, val_date, curves, vols, fx):
        ...         self._val_date = val_date
        ...         self._curves = curves
        ...         self._vols = vols
        ...         self._fx = fx
        ...  # pragma: no cover
        ...     @property
        ...     def valuation_date(self) -> date:
        ...         return self._val_date
        ...  # pragma: no cover
        ...     def get_discount_curve(self, currency: Currency) -> DiscountCurveProtocol:
        ...         return self._curves[currency]
        ...  # pragma: no cover
        >>> # Now any pricer can use the same context
        >>> bond_price = bond_pricer.price(context)
        >>> swap_price = swap_pricer.price(context)
        >>> cds_price = cds_pricer.price(context)
    """

    @property
    def valuation_date(self) -> date:
        """Current valuation/observation date."""
        ...  # pragma: no cover

    def get_discount_curve(self, currency: Currency) -> DiscountCurveProtocol:
        """
        Get discount curve for a currency.

        Args:
            currency: Currency for the discount curve

        Returns:
            Discount curve for the specified currency

        Raises:
            KeyError: If no curve available for currency
        """
        ...  # pragma: no cover

    def get_projection_curve(
        self,
        index: str,
        currency: Currency | None = None,
    ) -> DiscountCurveProtocol:
        """
        Get projection/forecasting curve for a floating rate index.

        Args:
            index: Index name (e.g., 'SOFR', 'EURIBOR_3M', 'LIBOR_6M')
            currency: Optional currency (inferred from index if not provided)

        Returns:
            Projection curve for the index

        Raises:
            KeyError: If no curve available for index
        """
        ...  # pragma: no cover

    def get_credit_curve(self, entity: str) -> CreditCurveProtocol:
        """
        Get credit/hazard rate curve for an entity.

        Args:
            entity: Reference entity name or identifier

        Returns:
            Credit curve for the entity

        Raises:
            KeyError: If no curve available for entity
        """
        ...  # pragma: no cover

    def get_vol_surface(
        self,
        underlying: str,
        vol_type: str | None = None,
    ) -> VolatilitySurfaceProtocol:
        """
        Get volatility surface for an underlying.

        Args:
            underlying: Underlying identifier (e.g., 'SPX', 'EURUSD', 'USD_SWAPTION')
            vol_type: Optional vol type ('normal', 'lognormal', 'shifted')

        Returns:
            Volatility surface

        Raises:
            KeyError: If no surface available for underlying
        """
        ...  # pragma: no cover

    def get_fx_spot(self, base: Currency, quote: Currency) -> float:
        """
        Get FX spot rate.

        Args:
            base: Base currency
            quote: Quote currency

        Returns:
            Spot rate (units of quote per unit of base)
        """
        ...  # pragma: no cover

    def get_spot_price(self, underlying: str) -> float:
        """
        Get spot price for an underlying asset.

        Args:
            underlying: Asset identifier (ticker, ISIN, etc.)

        Returns:
            Current spot price
        """
        ...  # pragma: no cover

    @property
    def numerics(self) -> "NumericsConfig":
        """
        Numerical methods configuration.

        Returns:
            NumericsConfig with differentiator/integrator settings.
            Implementations may return a default config if not explicitly set.
        """
        ...  # pragma: no cover

    def get_dividend_yield(self, underlying: str) -> float:
        """
        Get continuous dividend yield for an equity underlying.

        Args:
            underlying: Equity identifier (ticker, ISIN, etc.)

        Returns:
            Continuous dividend yield (e.g., 0.02 for 2%)
        """
        ...  # pragma: no cover

    def get_repo_rate(self, underlying: str, currency: Currency | None = None) -> float:
        """
        Get repo/financing rate for an underlying.

        Args:
            underlying: Asset identifier
            currency: Optional currency (for cross-currency repos)

        Returns:
            Repo rate as decimal (e.g., 0.01 for 1%)
        """
        ...  # pragma: no cover

    def has_curve(self, curve_type: str, identifier: str) -> bool:
        """
        Check if a curve is available without raising an exception.

        Args:
            curve_type: Type of curve ('discount', 'projection', 'credit')
            identifier: Currency code, index name, or entity name

        Returns:
            True if curve is available, False otherwise

        Example:
            >>> if context.has_curve('credit', 'ACME_CORP'):
            ...     credit_curve = context.get_credit_curve('ACME_CORP')
        """
        ...  # pragma: no cover

    @property
    def settlement_date(self) -> date:
        """
        Standard settlement date (typically T+2 for most markets).

        Returns:
            Settlement date based on valuation_date and market conventions
        """
        ...  # pragma: no cover


# =============================================================================
# Pricing Methodology Protocol
# =============================================================================


class PricingMethodType(Enum):
    """Enumeration of pricing methodology types."""

    ANALYTICAL = "analytical"  # Closed-form solutions
    MONTE_CARLO = "monte_carlo"  # Monte Carlo simulation
    PDE = "pde"  # Finite difference PDE solver
    TREE = "tree"  # Binomial/trinomial trees
    QUADRATURE = "quadrature"  # Numerical integration
    FOURIER = "fourier"  # FFT-based methods (e.g., Carr-Madan)


@runtime_checkable
class PricingMethodology(Protocol):
    """
    Pluggable pricing methodology strategy.

    This enables the same instrument to be priced with different methods:
    - Analytical (closed-form) for speed
    - Monte Carlo for path-dependent/complex payoffs
    - PDE for early exercise features
    - Trees for American options

    Example:
        >>> # Price a European option analytically
        >>> result = pricer.price(option, context, methodology=Analytical())
        >>>
        >>> # Price the same option with Monte Carlo for validation
        >>> mc_result = pricer.price(option, context, methodology=MonteCarlo(n_paths=100000))
        >>>
        >>> # Price an American option with a tree
        >>> am_result = pricer.price(american_option, context, methodology=BinomialTree(steps=500))

    Implementations should be stateless - all parameters passed at construction.
    """

    @property
    def method_type(self) -> PricingMethodType:
        """Type of this pricing methodology."""
        ...  # pragma: no cover

    @property
    def name(self) -> str:
        """Human-readable name of this methodology."""
        ...  # pragma: no cover

    def supports_instrument(self, instrument: Any) -> bool:
        """
        Check if this methodology supports pricing the given instrument.

        Args:
            instrument: Instrument to check

        Returns:
            True if this methodology can price the instrument

        Example:
            >>> Analytical().supports_instrument(european_option)  # True
            >>> Analytical().supports_instrument(barrier_option)   # False (needs MC)
        """
        ...  # pragma: no cover

    def price(
        self,
        instrument: Any,
        context: PricingContext,
    ) -> "HasNPV":
        """
        Price an instrument using this methodology.

        Args:
            instrument: Instrument to price
            context: Market data context

        Returns:
            Pricing result with at least NPV

        Raises:
            ValueError: If instrument not supported by this methodology
        """
        ...  # pragma: no cover


@runtime_checkable
class MonteCarloMethodology(PricingMethodology, Protocol):
    """Extended protocol for Monte Carlo methodologies with simulation parameters."""

    @property
    def n_paths(self) -> int:
        """Number of simulation paths."""
        ...  # pragma: no cover

    @property
    def n_steps(self) -> int:
        """Number of time steps per path."""
        ...  # pragma: no cover

    @property
    def seed(self) -> int | None:
        """Random seed for reproducibility (None for random)."""
        ...  # pragma: no cover

    @property
    def antithetic(self) -> bool:
        """Whether to use antithetic variates for variance reduction."""
        ...  # pragma: no cover


@runtime_checkable
class TreeMethodology(PricingMethodology, Protocol):
    """Extended protocol for tree-based methodologies."""

    @property
    def n_steps(self) -> int:
        """Number of tree steps."""
        ...  # pragma: no cover

    @property
    def tree_type(self) -> str:
        """Tree type ('binomial', 'trinomial', 'adaptive')."""
        ...  # pragma: no cover


@runtime_checkable
class PDEMethodology(PricingMethodology, Protocol):
    """Extended protocol for PDE/finite difference methodologies."""

    @property
    def space_steps(self) -> int:
        """Number of spatial grid points."""
        ...  # pragma: no cover

    @property
    def time_steps(self) -> int:
        """Number of time steps."""
        ...  # pragma: no cover

    @property
    def scheme(self) -> str:
        """Finite difference scheme ('explicit', 'implicit', 'crank_nicolson')."""
        ...  # pragma: no cover


# =============================================================================
# Model Protocols
# =============================================================================


@runtime_checkable
class StochasticModel(Protocol):
    """Protocol for stochastic models that can simulate paths."""

    def simulate_paths(
        self,
        horizon: float,
        dt: float,
        n_paths: int,
        seed: int | None = None,
    ) -> Any:
        """
        Simulate paths of the underlying process.

        Args:
            horizon: Simulation horizon in years
            dt: Time step
            n_paths: Number of paths
            seed: Random seed for reproducibility

        Returns:
            Array of simulated paths
        """
        ...  # pragma: no cover


@runtime_checkable
class Calibratable(Protocol):
    """Protocol for models that can be calibrated to market data."""

    def calibrate(self, market_data: Any) -> None:
        """
        Calibrate model to market data.

        Args:
            market_data: Market quotes for calibration
        """
        ...  # pragma: no cover

    @property
    def is_calibrated(self) -> bool:
        """Whether the model has been calibrated."""
        ...  # pragma: no cover


# =============================================================================
# Numerical Methods Mixin
# =============================================================================


class NumericsAware:
    """
    Mixin for components that use configurable numerical methods.

    Provides convenient access to integrators and differentiators
    from the PricingContext's numerical configuration.

    Usage:
        >>> class MyPricer(NumericsAware):
        ...     def price(self, instrument, context):
        ...         integrator = self.get_integrator(context)
        ...         result = integrator.integrate(self._integrand, 0, 100)
        ...         return result

    This enables swapping numerical methods without changing pricer code.
    """

    def get_integrator(self, context: PricingContext):
        """
        Get integrator from context's numerical configuration.

        Args:
            context: PricingContext with numerics configuration

        Returns:
            Integrator instance based on context.numerics settings
        """
        return context.numerics.get_integrator()

    def get_differentiator(self, context: PricingContext):
        """
        Get differentiator from context's numerical configuration.

        Args:
            context: PricingContext with numerics configuration

        Returns:
            Differentiator instance based on context.numerics settings
        """
        return context.numerics.get_differentiator()



# =============================================================================
# Utility Functions
# =============================================================================


# =============================================================================
# Serialization Protocol (re-exported from serialization module)
# =============================================================================

# The Serializable protocol is defined in quantpricer.core.serialization
# Re-export here for convenience since it's commonly used with other protocols.
from quantpricer.core.serialization import Serializable
