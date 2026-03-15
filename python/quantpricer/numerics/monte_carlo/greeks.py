"""
Monte Carlo Greeks Computation.

Provides multiple methods for computing option sensitivities via Monte Carlo:
- Pathwise derivatives (smooth payoffs)
- Likelihood ratio / score function (discontinuous payoffs)
- Finite difference (general fallback)
- AAD via JAX (all Greeks efficiently)

References:
    Glasserman (2003), "Monte Carlo Methods in Financial Engineering", Ch. 7
    Broadie & Glasserman (1996), "Estimating Security Price Derivatives Using Simulation"
"""

from dataclasses import dataclass
from enum import Enum
from typing import Callable, Dict, Optional, Protocol, Tuple, Union, TYPE_CHECKING

import numpy as np

from quantpricer.numerics.monte_carlo.results import GreeksResult

if TYPE_CHECKING:
    from quantpricer.numerics.monte_carlo.protocols import PathGenerator
    from quantpricer.core.types import SimulationPaths


class GreeksMethod(Enum):
    """Available methods for Greeks computation."""
    PATHWISE = "pathwise"
    LIKELIHOOD_RATIO = "likelihood_ratio"
    FINITE_DIFFERENCE = "finite_difference"
    AAD = "aad"


@dataclass
class GreeksConfig:
    """Configuration for Greeks computation.

    Attributes:
        n_paths: Number of Monte Carlo paths
        seed: Random seed for reproducibility
        antithetic: Use antithetic variates
        bump_size: Relative bump for finite difference (e.g., 0.01 = 1%)
        bump_size_vol: Absolute bump for vega (e.g., 0.01 = 1 vol point)
    """
    n_paths: int = 100000
    seed: Optional[int] = None
    antithetic: bool = True
    bump_size: float = 0.01  # 1% relative bump for spot
    bump_size_vol: float = 0.01  # 1 vol point bump for vega
    bump_size_rate: float = 0.0001  # 1bp bump for rho


class MCGreeksEngine(Protocol):
    """Protocol for Monte Carlo Greeks computation."""

    @property
    def method(self) -> GreeksMethod:
        """The computation method used."""
        ...

    def delta(
        self,
        payoff: Callable[[np.ndarray], np.ndarray],
        spot: float,
        r: float,
        q: float,
        sigma: float,
        T: float,
        config: Optional[GreeksConfig] = None,
    ) -> Tuple[float, float]:
        """Compute delta and its standard error."""
        ...

    def gamma(
        self,
        payoff: Callable[[np.ndarray], np.ndarray],
        spot: float,
        r: float,
        q: float,
        sigma: float,
        T: float,
        config: Optional[GreeksConfig] = None,
    ) -> Tuple[float, float]:
        """Compute gamma and its standard error."""
        ...

    def vega(
        self,
        payoff: Callable[[np.ndarray], np.ndarray],
        spot: float,
        r: float,
        q: float,
        sigma: float,
        T: float,
        config: Optional[GreeksConfig] = None,
    ) -> Tuple[float, float]:
        """Compute vega and its standard error."""
        ...

    def all_greeks(
        self,
        payoff: Callable[[np.ndarray], np.ndarray],
        spot: float,
        r: float,
        q: float,
        sigma: float,
        T: float,
        config: Optional[GreeksConfig] = None,
    ) -> GreeksResult:
        """Compute all Greeks."""
        ...


class PathwiseGreeks:
    """
    Compute Greeks via pathwise derivatives (tangent method).

    For GBM dynamics, uses the chain rule:
        dS_T/dS_0 = S_T/S_0
        Delta = E[exp(-rT) * payoff'(S_T) * S_T/S_0]

    Requirements:
        - Payoff must be differentiable (or piecewise smooth)
        - Need payoff derivative function
        - Not suitable for digital/binary options

    Advantages:
        - Lower variance than likelihood ratio for smooth payoffs
        - Natural interpretation as hedge ratio

    Example:
        >>> greeks = PathwiseGreeks()
        >>> call_payoff = lambda S: np.maximum(S - K, 0)
        >>> call_deriv = lambda S: np.where(S > K, 1.0, 0.0)  # Indicator
        >>> delta, se = greeks.delta_with_derivative(
        ...     call_payoff, call_deriv, spot=100, r=0.05, q=0, sigma=0.2, T=1.0
        ... )
    """

    @property
    def method(self) -> GreeksMethod:
        return GreeksMethod.PATHWISE

    def _generate_terminal_gbm(
        self,
        spot: float,
        r: float,
        q: float,
        sigma: float,
        T: float,
        n_paths: int,
        rng: np.random.Generator,
        antithetic: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Generate terminal values and the driving Brownian increments."""
        if antithetic:
            half = n_paths // 2
            z = rng.standard_normal(half)
            z = np.concatenate([z, -z])
            if n_paths % 2 == 1:
                z = np.concatenate([z, rng.standard_normal(1)])
        else:
            z = rng.standard_normal(n_paths)

        drift = (r - q - 0.5 * sigma**2) * T
        vol = sigma * np.sqrt(T)
        S_T = spot * np.exp(drift + vol * z)

        return S_T, z

    def delta_with_derivative(
        self,
        payoff: Callable[[np.ndarray], np.ndarray],
        payoff_derivative: Callable[[np.ndarray], np.ndarray],
        spot: float,
        r: float,
        q: float,
        sigma: float,
        T: float,
        config: Optional[GreeksConfig] = None,
    ) -> Tuple[float, float]:
        """
        Compute delta using pathwise derivative with explicit payoff derivative.

        Delta = E[exp(-rT) * payoff'(S_T) * dS_T/dS_0]
              = E[exp(-rT) * payoff'(S_T) * S_T/S_0]

        Args:
            payoff: Payoff function
            payoff_derivative: Derivative of payoff w.r.t. S_T
            spot: Initial spot price
            r: Risk-free rate
            q: Dividend yield
            sigma: Volatility
            T: Time to maturity
            config: Greeks configuration

        Returns:
            Tuple of (delta, standard_error)
        """
        config = config or GreeksConfig()
        rng = np.random.default_rng(config.seed)

        S_T, _ = self._generate_terminal_gbm(
            spot, r, q, sigma, T, config.n_paths, rng, config.antithetic
        )

        # dS_T/dS_0 = S_T/S_0 for GBM
        dST_dS0 = S_T / spot

        # Pathwise delta: exp(-rT) * payoff'(S_T) * dS_T/dS_0
        payoff_deriv = payoff_derivative(S_T)
        df = np.exp(-r * T)
        delta_samples = df * payoff_deriv * dST_dS0

        delta = np.mean(delta_samples)
        std_error = np.std(delta_samples) / np.sqrt(len(delta_samples))

        return delta, std_error

    def vega_with_derivative(
        self,
        payoff: Callable[[np.ndarray], np.ndarray],
        payoff_derivative: Callable[[np.ndarray], np.ndarray],
        spot: float,
        r: float,
        q: float,
        sigma: float,
        T: float,
        config: Optional[GreeksConfig] = None,
    ) -> Tuple[float, float]:
        """
        Compute vega using pathwise derivative.

        Vega = E[exp(-rT) * payoff'(S_T) * dS_T/dsigma]

        For GBM: dS_T/dsigma = S_T * (sqrt(T)*Z - sigma*T)
                             = S_T * (log(S_T/S_0) - (r-q-0.5*sig^2)*T) / sigma - S_T*sigma*T

        Args:
            payoff: Payoff function
            payoff_derivative: Derivative of payoff
            spot, r, q, sigma, T: Model parameters
            config: Greeks configuration

        Returns:
            Tuple of (vega, standard_error)
        """
        config = config or GreeksConfig()
        rng = np.random.default_rng(config.seed)

        S_T, z = self._generate_terminal_gbm(
            spot, r, q, sigma, T, config.n_paths, rng, config.antithetic
        )

        # dS_T/dsigma = S_T * (sqrt(T)*Z - sigma*T)
        dST_dsigma = S_T * (np.sqrt(T) * z - sigma * T)

        payoff_deriv = payoff_derivative(S_T)
        df = np.exp(-r * T)
        vega_samples = df * payoff_deriv * dST_dsigma

        vega = np.mean(vega_samples)
        std_error = np.std(vega_samples) / np.sqrt(len(vega_samples))

        return vega, std_error

    def rho_with_derivative(
        self,
        payoff: Callable[[np.ndarray], np.ndarray],
        payoff_derivative: Callable[[np.ndarray], np.ndarray],
        spot: float,
        r: float,
        q: float,
        sigma: float,
        T: float,
        config: Optional[GreeksConfig] = None,
    ) -> Tuple[float, float]:
        """
        Compute rho using pathwise derivative.

        Rho = d/dr [exp(-rT) * E[payoff(S_T)]]
            = -T * exp(-rT) * E[payoff] + exp(-rT) * E[payoff' * dS_T/dr]

        For GBM: dS_T/dr = S_T * T
        """
        config = config or GreeksConfig()
        rng = np.random.default_rng(config.seed)

        S_T, _ = self._generate_terminal_gbm(
            spot, r, q, sigma, T, config.n_paths, rng, config.antithetic
        )

        payoffs = payoff(S_T)
        payoff_deriv = payoff_derivative(S_T)

        df = np.exp(-r * T)

        # Two terms: discount factor sensitivity + payoff sensitivity
        # dS_T/dr = S_T * T
        rho_samples = df * (-T * payoffs + payoff_deriv * S_T * T)

        rho = np.mean(rho_samples)
        std_error = np.std(rho_samples) / np.sqrt(len(rho_samples))

        return rho, std_error


class LikelihoodRatioGreeks:
    """
    Compute Greeks via likelihood ratio (score function) method.

    Uses the identity: d/dθ E[f(X)] = E[f(X) * d/dθ log p(X; θ)]

    For GBM with S_T = S_0 * exp((r-q-0.5σ²)T + σ√T Z):
        d(log p)/dS_0 = (log(S_T/S_0) - (r-q-0.5σ²)T) / (S_0 * σ² * T)

    Advantages:
        - Works for discontinuous payoffs (digitals, barriers)
        - Single simulation gives all Greeks

    Disadvantages:
        - Higher variance than pathwise for smooth payoffs
        - Requires knowledge of likelihood function

    Example:
        >>> greeks = LikelihoodRatioGreeks()
        >>> digital = lambda S: np.where(S > K, 1.0, 0.0)
        >>> delta, se = greeks.delta(digital, spot=100, r=0.05, q=0, sigma=0.2, T=1.0)
    """

    @property
    def method(self) -> GreeksMethod:
        return GreeksMethod.LIKELIHOOD_RATIO

    def _generate_terminal_gbm(
        self,
        spot: float,
        r: float,
        q: float,
        sigma: float,
        T: float,
        n_paths: int,
        rng: np.random.Generator,
        antithetic: bool = True,
    ) -> np.ndarray:
        """Generate terminal values under GBM."""
        if antithetic:
            half = n_paths // 2
            z = rng.standard_normal(half)
            z = np.concatenate([z, -z])
            if n_paths % 2 == 1:
                z = np.concatenate([z, rng.standard_normal(1)])
        else:
            z = rng.standard_normal(n_paths)

        drift = (r - q - 0.5 * sigma**2) * T
        vol = sigma * np.sqrt(T)
        return spot * np.exp(drift + vol * z)

    def delta(
        self,
        payoff: Callable[[np.ndarray], np.ndarray],
        spot: float,
        r: float,
        q: float,
        sigma: float,
        T: float,
        config: Optional[GreeksConfig] = None,
    ) -> Tuple[float, float]:
        """
        Compute delta via likelihood ratio.

        Delta = E[exp(-rT) * payoff(S_T) * d(log p)/dS_0]

        For GBM: d(log p)/dS_0 = (log(S_T/S_0) - (r-q-0.5σ²)T) / (S_0 * σ² * T)
        """
        config = config or GreeksConfig()
        rng = np.random.default_rng(config.seed)

        S_T = self._generate_terminal_gbm(
            spot, r, q, sigma, T, config.n_paths, rng, config.antithetic
        )

        payoffs = payoff(S_T)

        # Score function for spot
        # Guard: sigma and T must be positive to avoid division by zero
        if sigma <= 0:
            raise ValueError(f"sigma must be positive for delta calculation, got {sigma}")
        if T <= 0:
            raise ValueError(f"T must be positive for delta calculation, got {T}")

        log_returns = np.log(S_T / spot)
        drift = (r - q - 0.5 * sigma**2) * T
        score = (log_returns - drift) / (spot * sigma**2 * T)

        df = np.exp(-r * T)
        delta_samples = df * payoffs * score

        delta = np.mean(delta_samples)
        std_error = np.std(delta_samples) / np.sqrt(len(delta_samples))

        return delta, std_error

    def vega(
        self,
        payoff: Callable[[np.ndarray], np.ndarray],
        spot: float,
        r: float,
        q: float,
        sigma: float,
        T: float,
        config: Optional[GreeksConfig] = None,
    ) -> Tuple[float, float]:
        """
        Compute vega via likelihood ratio.

        For GBM: d(log p)/dsigma = (Z² - 1)/sigma - Z*sqrt(T)
                 where Z = (log(S_T/S_0) - (r-q-0.5σ²)T) / (σ√T)
        """
        if sigma <= 0:
            raise ValueError(f"sigma must be positive for vega calculation, got {sigma}")
        if T <= 0:
            raise ValueError(f"T must be positive for vega calculation, got {T}")

        config = config or GreeksConfig()
        rng = np.random.default_rng(config.seed)

        S_T = self._generate_terminal_gbm(
            spot, r, q, sigma, T, config.n_paths, rng, config.antithetic
        )

        payoffs = payoff(S_T)

        # Extract Z from terminal values
        log_returns = np.log(S_T / spot)
        drift = (r - q - 0.5 * sigma**2) * T
        vol_sqrt_T = sigma * np.sqrt(T)
        Z = (log_returns - drift) / vol_sqrt_T

        # Score function for sigma
        score = (Z**2 - 1) / sigma - Z * np.sqrt(T)

        df = np.exp(-r * T)
        vega_samples = df * payoffs * score

        vega = np.mean(vega_samples)
        std_error = np.std(vega_samples) / np.sqrt(len(vega_samples))

        return vega, std_error

    def rho(
        self,
        payoff: Callable[[np.ndarray], np.ndarray],
        spot: float,
        r: float,
        q: float,
        sigma: float,
        T: float,
        config: Optional[GreeksConfig] = None,
    ) -> Tuple[float, float]:
        """
        Compute rho via likelihood ratio.

        Rho has two components:
        1. Discount factor sensitivity: -T * exp(-rT) * payoff
        2. Drift sensitivity: exp(-rT) * payoff * Z * sqrt(T) / sigma
        """
        if sigma <= 0:
            raise ValueError(f"sigma must be positive for rho calculation, got {sigma}")
        if T <= 0:
            raise ValueError(f"T must be positive for rho calculation, got {T}")

        config = config or GreeksConfig()
        rng = np.random.default_rng(config.seed)

        S_T = self._generate_terminal_gbm(
            spot, r, q, sigma, T, config.n_paths, rng, config.antithetic
        )

        payoffs = payoff(S_T)

        # Extract Z
        log_returns = np.log(S_T / spot)
        drift = (r - q - 0.5 * sigma**2) * T
        vol_sqrt_T = sigma * np.sqrt(T)
        Z = (log_returns - drift) / vol_sqrt_T

        df = np.exp(-r * T)

        # Combined score for rho
        # d(log p)/dr = Z * sqrt(T) / sigma (from drift)
        # Plus discount factor: -T
        rho_samples = df * payoffs * (Z * np.sqrt(T) / sigma - T)

        rho = np.mean(rho_samples)
        std_error = np.std(rho_samples) / np.sqrt(len(rho_samples))

        return rho, std_error

    def gamma(
        self,
        payoff: Callable[[np.ndarray], np.ndarray],
        spot: float,
        r: float,
        q: float,
        sigma: float,
        T: float,
        config: Optional[GreeksConfig] = None,
    ) -> Tuple[float, float]:
        """
        Compute gamma via likelihood ratio (second derivative).

        This requires second-order score function and has higher variance.
        Consider using finite difference on delta for gamma.
        """
        if sigma <= 0:
            raise ValueError(f"sigma must be positive for gamma calculation, got {sigma}")
        if T <= 0:
            raise ValueError(f"T must be positive for gamma calculation, got {T}")

        config = config or GreeksConfig()
        rng = np.random.default_rng(config.seed)

        S_T = self._generate_terminal_gbm(
            spot, r, q, sigma, T, config.n_paths, rng, config.antithetic
        )

        payoffs = payoff(S_T)

        log_returns = np.log(S_T / spot)
        drift = (r - q - 0.5 * sigma**2) * T
        vol_sqrt_T = sigma * np.sqrt(T)
        Z = (log_returns - drift) / vol_sqrt_T

        # Second-order score for gamma
        # d²(log p)/dS₀² = (Z² - 1 - Z*σ√T) / (S₀² * σ² * T)
        score2 = (Z**2 - 1 - Z * vol_sqrt_T) / (spot**2 * sigma**2 * T)

        df = np.exp(-r * T)
        gamma_samples = df * payoffs * score2

        gamma = np.mean(gamma_samples)
        std_error = np.std(gamma_samples) / np.sqrt(len(gamma_samples))

        return gamma, std_error


class FiniteDifferenceGreeks:
    """
    Compute Greeks via finite difference bumping.

    The most general method - works for any payoff and dynamics.
    Simply reprices with bumped parameters.

    Delta = (V(S+h) - V(S-h)) / (2h)  [central difference]
    Gamma = (V(S+h) - 2V(S) + V(S-h)) / h²

    Advantages:
        - Works for any payoff (smooth, discontinuous, path-dependent)
        - Easy to implement

    Disadvantages:
        - Requires multiple pricings (2 for delta, 3 for gamma)
        - Variance increases for small bumps
        - Need to choose bump size carefully

    Example:
        >>> greeks = FiniteDifferenceGreeks()
        >>> delta, se = greeks.delta(asian_payoff, spot=100, r=0.05, q=0, sigma=0.2, T=1.0)
    """

    @property
    def method(self) -> GreeksMethod:
        return GreeksMethod.FINITE_DIFFERENCE

    def _price_gbm(
        self,
        payoff: Callable[[np.ndarray], np.ndarray],
        spot: float,
        r: float,
        q: float,
        sigma: float,
        T: float,
        n_paths: int,
        rng: np.random.Generator,
        antithetic: bool = True,
    ) -> Tuple[float, float]:
        """Price using GBM terminal simulation."""
        if antithetic:
            half = n_paths // 2
            z = rng.standard_normal(half)
            z = np.concatenate([z, -z])
            if n_paths % 2 == 1:
                z = np.concatenate([z, rng.standard_normal(1)])
        else:
            z = rng.standard_normal(n_paths)

        drift = (r - q - 0.5 * sigma**2) * T
        vol = sigma * np.sqrt(T)
        S_T = spot * np.exp(drift + vol * z)

        payoffs = payoff(S_T)
        df = np.exp(-r * T)
        discounted = df * payoffs

        price = np.mean(discounted)
        std_error = np.std(discounted) / np.sqrt(len(discounted))

        return price, std_error

    def delta(
        self,
        payoff: Callable[[np.ndarray], np.ndarray],
        spot: float,
        r: float,
        q: float,
        sigma: float,
        T: float,
        config: Optional[GreeksConfig] = None,
    ) -> Tuple[float, float]:
        """Compute delta via central finite difference."""
        config = config or GreeksConfig()
        rng = np.random.default_rng(config.seed)

        h = spot * config.bump_size  # Absolute bump

        # Use same random numbers for variance reduction
        state = rng.bit_generator.state

        price_up, _ = self._price_gbm(
            payoff, spot + h, r, q, sigma, T, config.n_paths, rng, config.antithetic
        )

        rng.bit_generator.state = state
        price_down, _ = self._price_gbm(
            payoff, spot - h, r, q, sigma, T, config.n_paths, rng, config.antithetic
        )

        delta = (price_up - price_down) / (2 * h)

        # Standard error estimate (approximate)
        rng.bit_generator.state = state
        _, se_base = self._price_gbm(
            payoff, spot, r, q, sigma, T, config.n_paths, rng, config.antithetic
        )
        std_error = se_base / h * np.sqrt(2)  # Rough approximation

        return delta, std_error

    def gamma(
        self,
        payoff: Callable[[np.ndarray], np.ndarray],
        spot: float,
        r: float,
        q: float,
        sigma: float,
        T: float,
        config: Optional[GreeksConfig] = None,
    ) -> Tuple[float, float]:
        """Compute gamma via central finite difference."""
        config = config or GreeksConfig()
        rng = np.random.default_rng(config.seed)

        h = spot * config.bump_size

        state = rng.bit_generator.state

        price_up, _ = self._price_gbm(
            payoff, spot + h, r, q, sigma, T, config.n_paths, rng, config.antithetic
        )

        rng.bit_generator.state = state
        price_mid, se_mid = self._price_gbm(
            payoff, spot, r, q, sigma, T, config.n_paths, rng, config.antithetic
        )

        rng.bit_generator.state = state
        price_down, _ = self._price_gbm(
            payoff, spot - h, r, q, sigma, T, config.n_paths, rng, config.antithetic
        )

        gamma = (price_up - 2 * price_mid + price_down) / (h**2)
        std_error = se_mid / h**2 * np.sqrt(6)  # Rough approximation

        return gamma, std_error

    def vega(
        self,
        payoff: Callable[[np.ndarray], np.ndarray],
        spot: float,
        r: float,
        q: float,
        sigma: float,
        T: float,
        config: Optional[GreeksConfig] = None,
    ) -> Tuple[float, float]:
        """Compute vega via central finite difference."""
        config = config or GreeksConfig()
        rng = np.random.default_rng(config.seed)

        h = config.bump_size_vol  # Absolute vol bump

        state = rng.bit_generator.state

        price_up, _ = self._price_gbm(
            payoff, spot, r, q, sigma + h, T, config.n_paths, rng, config.antithetic
        )

        rng.bit_generator.state = state
        price_down, _ = self._price_gbm(
            payoff, spot, r, q, sigma - h, T, config.n_paths, rng, config.antithetic
        )

        vega = (price_up - price_down) / (2 * h)

        rng.bit_generator.state = state
        _, se_base = self._price_gbm(
            payoff, spot, r, q, sigma, T, config.n_paths, rng, config.antithetic
        )
        std_error = se_base / h * np.sqrt(2)

        return vega, std_error

    def rho(
        self,
        payoff: Callable[[np.ndarray], np.ndarray],
        spot: float,
        r: float,
        q: float,
        sigma: float,
        T: float,
        config: Optional[GreeksConfig] = None,
    ) -> Tuple[float, float]:
        """Compute rho via central finite difference."""
        config = config or GreeksConfig()
        rng = np.random.default_rng(config.seed)

        h = config.bump_size_rate  # 1bp bump

        state = rng.bit_generator.state

        price_up, _ = self._price_gbm(
            payoff, spot, r + h, q, sigma, T, config.n_paths, rng, config.antithetic
        )

        rng.bit_generator.state = state
        price_down, _ = self._price_gbm(
            payoff, spot, r - h, q, sigma, T, config.n_paths, rng, config.antithetic
        )

        rho = (price_up - price_down) / (2 * h)

        rng.bit_generator.state = state
        _, se_base = self._price_gbm(
            payoff, spot, r, q, sigma, T, config.n_paths, rng, config.antithetic
        )
        std_error = se_base / h * np.sqrt(2)

        return rho, std_error

    def theta(
        self,
        payoff: Callable[[np.ndarray], np.ndarray],
        spot: float,
        r: float,
        q: float,
        sigma: float,
        T: float,
        config: Optional[GreeksConfig] = None,
    ) -> Tuple[float, float]:
        """
        Compute theta via forward finite difference.

        Theta = (V(T-h) - V(T)) / h
        Note: This is dV/dT, the negative of calendar theta.
        """
        config = config or GreeksConfig()
        rng = np.random.default_rng(config.seed)

        h = 1/252  # One day

        if T <= h:
            return 0.0, 0.0  # Too close to expiry

        state = rng.bit_generator.state

        price_now, se_now = self._price_gbm(
            payoff, spot, r, q, sigma, T, config.n_paths, rng, config.antithetic
        )

        rng.bit_generator.state = state
        price_later, _ = self._price_gbm(
            payoff, spot, r, q, sigma, T - h, config.n_paths, rng, config.antithetic
        )

        # Calendar theta (time decay) = -(dV/dT)
        theta = -(price_now - price_later) / h
        std_error = se_now / h * np.sqrt(2)

        return theta, std_error

    def all_greeks(
        self,
        payoff: Callable[[np.ndarray], np.ndarray],
        spot: float,
        r: float,
        q: float,
        sigma: float,
        T: float,
        config: Optional[GreeksConfig] = None,
    ) -> GreeksResult:
        """Compute all Greeks via finite difference."""
        delta, delta_se = self.delta(payoff, spot, r, q, sigma, T, config)
        gamma, gamma_se = self.gamma(payoff, spot, r, q, sigma, T, config)
        vega, vega_se = self.vega(payoff, spot, r, q, sigma, T, config)
        theta, theta_se = self.theta(payoff, spot, r, q, sigma, T, config)
        rho, rho_se = self.rho(payoff, spot, r, q, sigma, T, config)

        return GreeksResult(
            delta=delta,
            gamma=gamma,
            vega=vega,
            theta=theta,
            rho=rho,
            std_errors={
                "delta": delta_se,
                "gamma": gamma_se,
                "vega": vega_se,
                "theta": theta_se,
                "rho": rho_se,
            },
        )


class UnifiedMCGreeks:
    """
    Unified interface for Monte Carlo Greeks computation.

    Automatically selects the best method based on payoff characteristics,
    or allows explicit method selection.

    Example:
        >>> greeks_engine = UnifiedMCGreeks()
        >>>
        >>> # Smooth payoff - uses pathwise
        >>> call_greeks = greeks_engine.compute_greeks(
        ...     call_payoff, call_deriv, spot=100, r=0.05, q=0, sigma=0.2, T=1.0
        ... )
        >>>
        >>> # Discontinuous payoff - uses likelihood ratio
        >>> digital_greeks = greeks_engine.compute_greeks(
        ...     digital_payoff, spot=100, r=0.05, q=0, sigma=0.2, T=1.0,
        ...     method=GreeksMethod.LIKELIHOOD_RATIO
        ... )
    """

    def __init__(self):
        self._pathwise = PathwiseGreeks()
        self._likelihood_ratio = LikelihoodRatioGreeks()
        self._finite_diff = FiniteDifferenceGreeks()

    def compute_greeks(
        self,
        payoff: Callable[[np.ndarray], np.ndarray],
        spot: float,
        r: float,
        q: float,
        sigma: float,
        T: float,
        payoff_derivative: Optional[Callable[[np.ndarray], np.ndarray]] = None,
        method: Optional[GreeksMethod] = None,
        config: Optional[GreeksConfig] = None,
    ) -> GreeksResult:
        """
        Compute all Greeks using the specified or automatically selected method.

        Args:
            payoff: Payoff function
            spot, r, q, sigma, T: Model parameters
            payoff_derivative: Derivative of payoff (enables pathwise method)
            method: Explicit method selection (auto-selects if None)
            config: Greeks configuration

        Returns:
            GreeksResult with all Greeks and standard errors
        """
        config = config or GreeksConfig()

        # Auto-select method if not specified
        if method is None:
            if payoff_derivative is not None:
                method = GreeksMethod.PATHWISE
            else:
                method = GreeksMethod.FINITE_DIFFERENCE

        if method == GreeksMethod.PATHWISE:
            if payoff_derivative is None:
                raise ValueError("Pathwise method requires payoff_derivative")
            return self._compute_pathwise(
                payoff, payoff_derivative, spot, r, q, sigma, T, config
            )
        elif method == GreeksMethod.LIKELIHOOD_RATIO:
            return self._compute_likelihood_ratio(
                payoff, spot, r, q, sigma, T, config
            )
        elif method == GreeksMethod.FINITE_DIFFERENCE:
            return self._finite_diff.all_greeks(
                payoff, spot, r, q, sigma, T, config
            )
        else:
            raise ValueError(f"Unknown method: {method}")

    def _compute_pathwise(
        self,
        payoff: Callable[[np.ndarray], np.ndarray],
        payoff_derivative: Callable[[np.ndarray], np.ndarray],
        spot: float,
        r: float,
        q: float,
        sigma: float,
        T: float,
        config: GreeksConfig,
    ) -> GreeksResult:
        """Compute Greeks using pathwise method."""
        delta, delta_se = self._pathwise.delta_with_derivative(
            payoff, payoff_derivative, spot, r, q, sigma, T, config
        )
        vega, vega_se = self._pathwise.vega_with_derivative(
            payoff, payoff_derivative, spot, r, q, sigma, T, config
        )
        rho, rho_se = self._pathwise.rho_with_derivative(
            payoff, payoff_derivative, spot, r, q, sigma, T, config
        )

        # Use finite difference for gamma (more stable)
        gamma, gamma_se = self._finite_diff.gamma(
            payoff, spot, r, q, sigma, T, config
        )
        theta, theta_se = self._finite_diff.theta(
            payoff, spot, r, q, sigma, T, config
        )

        return GreeksResult(
            delta=delta,
            gamma=gamma,
            vega=vega,
            theta=theta,
            rho=rho,
            std_errors={
                "delta": delta_se,
                "gamma": gamma_se,
                "vega": vega_se,
                "theta": theta_se,
                "rho": rho_se,
            },
        )

    def _compute_likelihood_ratio(
        self,
        payoff: Callable[[np.ndarray], np.ndarray],
        spot: float,
        r: float,
        q: float,
        sigma: float,
        T: float,
        config: GreeksConfig,
    ) -> GreeksResult:
        """Compute Greeks using likelihood ratio method."""
        delta, delta_se = self._likelihood_ratio.delta(
            payoff, spot, r, q, sigma, T, config
        )
        gamma, gamma_se = self._likelihood_ratio.gamma(
            payoff, spot, r, q, sigma, T, config
        )
        vega, vega_se = self._likelihood_ratio.vega(
            payoff, spot, r, q, sigma, T, config
        )
        rho, rho_se = self._likelihood_ratio.rho(
            payoff, spot, r, q, sigma, T, config
        )

        # Use finite difference for theta
        theta, theta_se = self._finite_diff.theta(
            payoff, spot, r, q, sigma, T, config
        )

        return GreeksResult(
            delta=delta,
            gamma=gamma,
            vega=vega,
            theta=theta,
            rho=rho,
            std_errors={
                "delta": delta_se,
                "gamma": gamma_se,
                "vega": vega_se,
                "theta": theta_se,
                "rho": rho_se,
            },
        )


# Factory function
def get_greeks_engine(method: str = "auto") -> Union[PathwiseGreeks, LikelihoodRatioGreeks, FiniteDifferenceGreeks, UnifiedMCGreeks]:
    """
    Factory function for Greeks computation engines.

    Args:
        method: One of "pathwise", "likelihood_ratio", "finite_difference", "auto"

    Returns:
        Greeks computation engine

    Example:
        >>> engine = get_greeks_engine("likelihood_ratio")
        >>> delta, se = engine.delta(digital_payoff, spot=100, r=0.05, q=0, sigma=0.2, T=1.0)
    """
    method = method.lower()

    if method == "pathwise":
        return PathwiseGreeks()
    elif method in ("likelihood_ratio", "lr", "score"):
        return LikelihoodRatioGreeks()
    elif method in ("finite_difference", "fd", "bump"):
        return FiniteDifferenceGreeks()
    elif method in ("auto", "unified"):
        return UnifiedMCGreeks()
    else:
        raise ValueError(
            f"Unknown method: {method}. "
            f"Available: pathwise, likelihood_ratio, finite_difference, auto"
        )
