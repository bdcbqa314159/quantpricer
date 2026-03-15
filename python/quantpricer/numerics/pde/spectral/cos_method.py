"""
COS Method for Option Pricing
=============================

The Fourier-Cosine (COS) method for pricing European options.

Reference:
    Fang, F. and Oosterlee, C.W. (2008)
    "A Novel Pricing Method for European Options Based on
    Fourier-Cosine Series Expansions"
    SIAM Journal on Scientific Computing, 31(2), 826-848.

Key advantages:
- Exponential convergence for smooth distributions
- O(N) computational complexity
- Works with any model where characteristic function is known
- Very fast for calibration (many strikes, same maturity)

The method expands the density function in a Fourier-cosine series
and uses the characteristic function to compute the series coefficients.
"""

from dataclasses import dataclass, field
from typing import Optional, Union, Sequence
import numpy as np
from numpy.typing import NDArray

from quantpricer.numerics.pde.spectral.characteristic_functions import (
    CharacteristicFunction,
    BlackScholesCharFunc,
    HestonCharFunc,
    create_characteristic_function,
)


@dataclass
class COSResult:
    """
    Result from COS method pricing.

    Attributes:
        price: Option price
        prices: Array of prices (if multiple strikes)
        delta: Delta (if computed)
        gamma: Gamma (if computed)
        n_terms: Number of cosine terms used
        truncation_range: (a, b) integration range
    """

    price: float
    prices: Optional[NDArray[np.float64]] = None
    delta: Optional[float] = None
    gamma: Optional[float] = None
    n_terms: int = 0
    truncation_range: tuple[float, float] = (0.0, 0.0)

    @property
    def npv(self) -> float:
        return self.price


@dataclass
class COSPricer:
    """
    COS method pricer for European options.

    The COS method approximates option prices using:

    V(S, T) ≈ e^{-rT} Σ_{k=0}^{N-1} Re[φ(kπ/(b-a)) e^{-ikπa/(b-a)}] V_k

    where:
    - φ is the characteristic function of log(S_T/K)
    - V_k are the cosine series coefficients of the payoff
    - [a, b] is the truncation range for the density

    Example:
        >>> from quantpricer.numerics.pde.spectral import COSPricer
        >>> pricer = COSPricer(n_terms=64)
        >>> price = pricer.price_call(
        ...     spot=100, strike=100, maturity=1.0,
        ...     rate=0.05, dividend=0.0, volatility=0.2,
        ... )
        >>> print(f"Price: {price:.4f}")

    For Heston model:
        >>> price = pricer.price_call_heston(
        ...     spot=100, strike=100, maturity=1.0,
        ...     v0=0.04, kappa=2.0, theta=0.04,
        ...     sigma=0.3, rho=-0.7, rate=0.05,
        ... )
    """

    n_terms: int = 64  # Number of cosine terms
    L: float = 10.0  # Truncation parameter (number of std devs)

    def _compute_truncation_range(
        self,
        char_func: CharacteristicFunction,
        T: float,
    ) -> tuple[float, float]:
        """
        Compute truncation range [a, b] for the density.

        Uses cumulants to estimate the range that captures
        most of the probability mass.

        The range is: [c1 - L*sqrt(c2 + sqrt(c4)), c1 + L*sqrt(c2 + sqrt(c4))]
        """
        c1, c2, c3, c4 = char_func.cumulants(T)

        # Add safety margin for heavy tails
        c2 = max(c2, 1e-8)
        c4_term = np.sqrt(abs(c4)) if c4 != 0 else 0

        width = self.L * np.sqrt(c2 + c4_term)
        a = c1 - width
        b = c1 + width

        return a, b

    def _chi_coefficients(
        self,
        k: NDArray[np.int64],
        a: float,
        b: float,
        c: float,
        d: float,
    ) -> NDArray[np.float64]:
        """
        Compute χ coefficients for call/put payoff.

        χ_k = ∫_c^d e^x cos(kπ(x-a)/(b-a)) dx

        Used for the payoff series coefficients.
        """
        bma = b - a
        k_pi_bma = k * np.pi / bma

        # Handle k=0 case separately
        chi = np.zeros_like(k, dtype=np.float64)

        # k = 0
        chi[k == 0] = np.exp(d) - np.exp(c)

        # k != 0
        k_nz = k[k != 0]
        k_pi_bma_nz = k_nz * np.pi / bma

        cos_c = np.cos(k_pi_bma_nz * (c - a))
        cos_d = np.cos(k_pi_bma_nz * (d - a))
        sin_c = np.sin(k_pi_bma_nz * (c - a))
        sin_d = np.sin(k_pi_bma_nz * (d - a))

        denom = 1 + k_pi_bma_nz**2
        chi[k != 0] = (
            (np.exp(d) * (cos_d + k_pi_bma_nz * sin_d) -
             np.exp(c) * (cos_c + k_pi_bma_nz * sin_c)) / denom
        )

        return chi

    def _psi_coefficients(
        self,
        k: NDArray[np.int64],
        a: float,
        b: float,
        c: float,
        d: float,
    ) -> NDArray[np.float64]:
        """
        Compute ψ coefficients for call/put payoff.

        ψ_k = ∫_c^d cos(kπ(x-a)/(b-a)) dx

        Used for the payoff series coefficients.
        """
        bma = b - a
        k_pi_bma = k * np.pi / bma

        psi = np.zeros_like(k, dtype=np.float64)

        # k = 0
        psi[k == 0] = d - c

        # k != 0
        k_nz = k[k != 0]
        k_pi_bma_nz = k_nz * np.pi / bma

        sin_c = np.sin(k_pi_bma_nz * (c - a))
        sin_d = np.sin(k_pi_bma_nz * (d - a))

        psi[k != 0] = (sin_d - sin_c) * bma / (k_nz * np.pi)

        return psi

    def _call_coefficients(
        self,
        k: NDArray[np.int64],
        a: float,
        b: float,
    ) -> NDArray[np.float64]:
        """
        Compute V_k coefficients for call payoff.

        Call payoff: max(S_T - K, 0) = K * max(e^x - 1, 0)
        where x = ln(S_T/K)

        V_k = 2/(b-a) * [χ_k(0, b) - ψ_k(0, b)]
        """
        chi = self._chi_coefficients(k, a, b, 0, b)
        psi = self._psi_coefficients(k, a, b, 0, b)
        return 2 / (b - a) * (chi - psi)

    def _put_coefficients(
        self,
        k: NDArray[np.int64],
        a: float,
        b: float,
    ) -> NDArray[np.float64]:
        """
        Compute V_k coefficients for put payoff.

        Put payoff: max(K - S_T, 0) = K * max(1 - e^x, 0)
        where x = ln(S_T/K)

        V_k = 2/(b-a) * [ψ_k(a, 0) - χ_k(a, 0)]
        """
        chi = self._chi_coefficients(k, a, b, a, 0)
        psi = self._psi_coefficients(k, a, b, a, 0)
        return 2 / (b - a) * (psi - chi)

    def price(
        self,
        char_func: CharacteristicFunction,
        spot: float,
        strike: float,
        maturity: float,
        rate: float,
        is_call: bool = True,
    ) -> COSResult:
        """
        Price European option using COS method.

        Args:
            char_func: Characteristic function of log(S_T/S_0)
            spot: Current spot price
            strike: Strike price
            maturity: Time to maturity
            rate: Risk-free rate
            is_call: True for call, False for put

        Returns:
            COSResult with price
        """
        if spot <= 0:
            raise ValueError(f"spot must be positive, got {spot}")
        if strike <= 0:
            raise ValueError(f"strike must be positive, got {strike}")
        if maturity < 0:
            raise ValueError(f"maturity must be non-negative, got {maturity}")

        # Truncation range
        a, b = self._compute_truncation_range(char_func, maturity)

        # Wavenumbers
        k = np.arange(self.n_terms)

        # Payoff coefficients
        if is_call:
            V_k = self._call_coefficients(k, a, b)
        else:
            V_k = self._put_coefficients(k, a, b)

        # Halve the first term (trapezoid rule)
        V_k[0] *= 0.5

        # Characteristic function values
        # We need φ(kπ/(b-a)) for the log-price X = ln(S_T/K)
        # Since char_func is for ln(S_T/S_0), we need to adjust:
        # X = ln(S_T/K) = ln(S_T/S_0) + ln(S_0/K)
        # So we multiply by exp(i*u*ln(S/K))

        omega = k * np.pi / (b - a)
        x = np.log(spot / strike)

        phi = char_func(omega, maturity)
        exp_term = np.exp(1j * omega * x)

        # COS formula
        # V = K * e^{-rT} * Re[Σ φ_k * e^{-i*k*π*a/(b-a)} * V_k]
        phase = np.exp(-1j * omega * a)

        summand = np.real(phi * exp_term * phase) * V_k
        price = strike * np.exp(-rate * maturity) * np.sum(summand)

        return COSResult(
            price=max(price, 0.0),
            n_terms=self.n_terms,
            truncation_range=(a, b),
        )

    def price_multiple_strikes(
        self,
        char_func: CharacteristicFunction,
        spot: float,
        strikes: Sequence[float],
        maturity: float,
        rate: float,
        is_call: bool = True,
    ) -> COSResult:
        """
        Price European options for multiple strikes efficiently.

        The characteristic function evaluation is shared across strikes,
        making this much faster than pricing each strike separately.

        Args:
            char_func: Characteristic function
            spot: Current spot price
            strikes: Array of strike prices
            maturity: Time to maturity
            rate: Risk-free rate
            is_call: True for call, False for put

        Returns:
            COSResult with prices array
        """
        strikes_arr = np.asarray(strikes, dtype=np.float64)
        n_strikes = len(strikes_arr)

        # Truncation range (use average moneyness for estimation)
        a, b = self._compute_truncation_range(char_func, maturity)

        # Wavenumbers
        k = np.arange(self.n_terms)
        omega = k * np.pi / (b - a)

        # Payoff coefficients (same for all strikes in normalized form)
        if is_call:
            V_k = self._call_coefficients(k, a, b)
        else:
            V_k = self._put_coefficients(k, a, b)
        V_k[0] *= 0.5

        # Characteristic function (computed once)
        phi = char_func(omega, maturity)
        phase = np.exp(-1j * omega * a)

        # Price for each strike
        prices = np.zeros(n_strikes)
        discount = np.exp(-rate * maturity)

        for i, K in enumerate(strikes_arr):
            x = np.log(spot / K)
            exp_term = np.exp(1j * omega * x)
            summand = np.real(phi * exp_term * phase) * V_k
            prices[i] = K * discount * np.sum(summand)

        prices = np.maximum(prices, 0.0)

        return COSResult(
            price=float(prices[0]) if n_strikes == 1 else float(prices[n_strikes // 2]),
            prices=prices,
            n_terms=self.n_terms,
            truncation_range=(a, b),
        )

    # Convenience methods for common models

    def price_call(
        self,
        spot: float,
        strike: float,
        maturity: float,
        rate: float,
        dividend: float = 0.0,
        volatility: float = 0.2,
    ) -> float:
        """Price European call under Black-Scholes."""
        char_func = BlackScholesCharFunc(
            rate=rate, dividend=dividend, volatility=volatility
        )
        result = self.price(char_func, spot, strike, maturity, rate, is_call=True)
        return result.price

    def price_put(
        self,
        spot: float,
        strike: float,
        maturity: float,
        rate: float,
        dividend: float = 0.0,
        volatility: float = 0.2,
    ) -> float:
        """Price European put under Black-Scholes."""
        char_func = BlackScholesCharFunc(
            rate=rate, dividend=dividend, volatility=volatility
        )
        result = self.price(char_func, spot, strike, maturity, rate, is_call=False)
        return result.price

    def price_call_heston(
        self,
        spot: float,
        strike: float,
        maturity: float,
        v0: float,
        kappa: float,
        theta: float,
        sigma: float,
        rho: float,
        rate: float,
        dividend: float = 0.0,
    ) -> float:
        """Price European call under Heston model."""
        char_func = HestonCharFunc(
            rate=rate, dividend=dividend,
            v0=v0, kappa=kappa, theta=theta, sigma=sigma, rho=rho,
        )
        result = self.price(char_func, spot, strike, maturity, rate, is_call=True)
        return result.price

    def price_put_heston(
        self,
        spot: float,
        strike: float,
        maturity: float,
        v0: float,
        kappa: float,
        theta: float,
        sigma: float,
        rho: float,
        rate: float,
        dividend: float = 0.0,
    ) -> float:
        """Price European put under Heston model."""
        char_func = HestonCharFunc(
            rate=rate, dividend=dividend,
            v0=v0, kappa=kappa, theta=theta, sigma=sigma, rho=rho,
        )
        result = self.price(char_func, spot, strike, maturity, rate, is_call=False)
        return result.price


def get_default_cos_pricer(n_terms: int = 64) -> COSPricer:
    """Get default COS pricer."""
    return COSPricer(n_terms=n_terms)
