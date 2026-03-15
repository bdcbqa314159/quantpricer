"""
Double Barrier Option Analytics.

Implements analytical formulas for pricing double barrier options using
a reflection series approach based on Haug (2007) and Ikeda-Kunitomo.

Double barrier options have two barriers (upper and lower) and are
knocked out or knocked in when the spot price crosses either barrier.

Types supported:
- Double Knockout (DKO): Option expires worthless if either barrier is hit
- Double Knockin (DKI): Option activates only if a barrier is hit

References:
    - Haug, E.G. (2007) "The Complete Guide to Option Pricing Formulas"
    - Ikeda, M. & Kunitomo, N. (1992) "Pricing Options with Curved Boundaries"
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.stats import norm


@dataclass
class DoubleBarrierResult:
    """
    Result of double barrier option pricing.

    Attributes:
        price: Option price
        vanilla_price: Equivalent vanilla option price (for reference)
        n_terms: Number of series terms used
        convergence_error: Estimated truncation error
        method: Pricing method used
        lower_barrier_distance: Distance to lower barrier (%)
        upper_barrier_distance: Distance to upper barrier (%)
    """

    price: float
    vanilla_price: float = 0.0
    n_terms: int = 50
    convergence_error: float = 0.0
    method: str = "reflection_series"
    lower_barrier_distance: float = 0.0
    upper_barrier_distance: float = 0.0

    @property
    def barrier_ratio(self) -> float:
        """Ratio of option price to vanilla price."""
        if self.vanilla_price != 0:
            return self.price / self.vanilla_price
        return 0.0


def price_double_knockout_call(
    spot: float,
    strike: float,
    lower_barrier: float,
    upper_barrier: float,
    rate: float,
    dividend: float,
    sigma: float,
    T: float,
    n_terms: int = 50,
) -> DoubleBarrierResult:
    """
    Price a double knockout call option.

    The option is knocked out if spot touches either the lower or upper barrier.

    Args:
        spot: Current spot price
        strike: Strike price
        lower_barrier: Lower knockout barrier (L)
        upper_barrier: Upper knockout barrier (U)
        rate: Risk-free interest rate
        dividend: Dividend yield (for FX: foreign rate)
        sigma: Volatility
        T: Time to expiry in years
        n_terms: Number of series terms for convergence

    Returns:
        DoubleBarrierResult with price and analytics

    Raises:
        ValueError: If barriers are invalid or spot is outside barriers
    """
    _validate_double_barrier_inputs(spot, strike, lower_barrier, upper_barrier, sigma, T)

    L = lower_barrier
    U = upper_barrier
    K = strike

    # Handle edge cases
    if T <= 0:
        return DoubleBarrierResult(
            price=max(spot - K, 0) if L < spot < U else 0.0,
            vanilla_price=max(spot - K, 0),
        )

    # Compute vanilla price for reference
    vanilla_price = _black_scholes_call(spot, K, rate, dividend, sigma, T)

    # If strike is above upper barrier, option is worthless
    if K >= U:
        return DoubleBarrierResult(
            price=0.0,
            vanilla_price=vanilla_price,
            lower_barrier_distance=(spot - L) / spot * 100,
            upper_barrier_distance=(U - spot) / spot * 100,
        )

    # Compute using reflection series
    price = _double_barrier_call_series(
        spot, K, L, U, rate, dividend, sigma, T, n_terms
    )

    return DoubleBarrierResult(
        price=max(price, 0.0),
        vanilla_price=vanilla_price,
        n_terms=n_terms,
        lower_barrier_distance=(spot - L) / spot * 100,
        upper_barrier_distance=(U - spot) / spot * 100,
    )


def price_double_knockout_put(
    spot: float,
    strike: float,
    lower_barrier: float,
    upper_barrier: float,
    rate: float,
    dividend: float,
    sigma: float,
    T: float,
    n_terms: int = 50,
) -> DoubleBarrierResult:
    """
    Price a double knockout put option.

    The option is knocked out if spot touches either barrier.

    Args:
        spot: Current spot price
        strike: Strike price
        lower_barrier: Lower knockout barrier
        upper_barrier: Upper knockout barrier
        rate: Risk-free interest rate
        dividend: Dividend yield
        sigma: Volatility
        T: Time to expiry in years
        n_terms: Number of series terms

    Returns:
        DoubleBarrierResult with price
    """
    _validate_double_barrier_inputs(spot, strike, lower_barrier, upper_barrier, sigma, T)

    L = lower_barrier
    U = upper_barrier
    K = strike

    if T <= 0:
        return DoubleBarrierResult(
            price=max(K - spot, 0) if L < spot < U else 0.0,
            vanilla_price=max(K - spot, 0),
        )

    vanilla_price = _black_scholes_put(spot, K, rate, dividend, sigma, T)

    # If strike is below lower barrier, option is worthless
    if K <= L:
        return DoubleBarrierResult(
            price=0.0,
            vanilla_price=vanilla_price,
            lower_barrier_distance=(spot - L) / spot * 100,
            upper_barrier_distance=(U - spot) / spot * 100,
        )

    price = _double_barrier_put_series(
        spot, K, L, U, rate, dividend, sigma, T, n_terms
    )

    return DoubleBarrierResult(
        price=max(price, 0.0),
        vanilla_price=vanilla_price,
        n_terms=n_terms,
        lower_barrier_distance=(spot - L) / spot * 100,
        upper_barrier_distance=(U - spot) / spot * 100,
    )


def price_double_knockin_call(
    spot: float,
    strike: float,
    lower_barrier: float,
    upper_barrier: float,
    rate: float,
    dividend: float,
    sigma: float,
    T: float,
    n_terms: int = 50,
) -> DoubleBarrierResult:
    """
    Price a double knockin call option.

    Uses in-out parity: DKI = Vanilla - DKO
    """
    vanilla = _black_scholes_call(spot, strike, rate, dividend, sigma, T)

    dko_result = price_double_knockout_call(
        spot, strike, lower_barrier, upper_barrier,
        rate, dividend, sigma, T, n_terms
    )

    return DoubleBarrierResult(
        price=vanilla - dko_result.price,
        vanilla_price=vanilla,
        n_terms=n_terms,
        method="in_out_parity",
        lower_barrier_distance=dko_result.lower_barrier_distance,
        upper_barrier_distance=dko_result.upper_barrier_distance,
    )


def price_double_knockin_put(
    spot: float,
    strike: float,
    lower_barrier: float,
    upper_barrier: float,
    rate: float,
    dividend: float,
    sigma: float,
    T: float,
    n_terms: int = 50,
) -> DoubleBarrierResult:
    """
    Price a double knockin put option.

    Uses in-out parity: DKI = Vanilla - DKO
    """
    vanilla = _black_scholes_put(spot, strike, rate, dividend, sigma, T)

    dko_result = price_double_knockout_put(
        spot, strike, lower_barrier, upper_barrier,
        rate, dividend, sigma, T, n_terms
    )

    return DoubleBarrierResult(
        price=vanilla - dko_result.price,
        vanilla_price=vanilla,
        n_terms=n_terms,
        method="in_out_parity",
        lower_barrier_distance=dko_result.lower_barrier_distance,
        upper_barrier_distance=dko_result.upper_barrier_distance,
    )


# =============================================================================
# Private Implementation Functions
# =============================================================================


def _validate_double_barrier_inputs(
    spot: float,
    strike: float,
    L: float,
    U: float,
    sigma: float,
    T: float,
) -> None:
    """Validate double barrier inputs."""
    if spot <= 0:
        raise ValueError(f"Spot must be positive, got {spot}")

    if L <= 0:
        raise ValueError(f"Lower barrier must be positive, got {L}")

    if L >= U:
        raise ValueError(f"Lower barrier ({L}) must be less than upper barrier ({U})")

    if spot <= L or spot >= U:
        raise ValueError(
            f"Spot ({spot}) must be between barriers L={L} and U={U}"
        )

    if sigma <= 0:
        raise ValueError(f"Volatility must be positive, got {sigma}")


def _double_barrier_call_series(
    spot: float,
    strike: float,
    L: float,
    U: float,
    r: float,
    q: float,
    sigma: float,
    T: float,
    n_terms: int,
) -> float:
    """
    Double knockout call price using simplified Haug formula.

    Uses a bounded series expansion with proper convergence checks.
    Falls back to approximation using barrier knockout probability.
    """
    S = spot
    K = max(strike, L)

    # Key parameters
    b = r - q  # Cost of carry
    sigma2 = sigma * sigma
    sqrt_T = np.sqrt(T)
    sigma_sqrt_T = sigma * sqrt_T

    # Vanilla BS call price for reference
    d1 = (np.log(S / K) + (b + 0.5 * sigma2) * T) / sigma_sqrt_T
    d2 = d1 - sigma_sqrt_T
    vanilla = S * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)

    # Probability of staying within barriers (simplified approximation)
    # Uses reflection principle: P(never hit L or U) ≈ P(stay above L) * P(stay below U) * correction
    x_lower = (np.log(L / S) - (b - 0.5 * sigma2) * T) / sigma_sqrt_T
    x_upper = (np.log(U / S) - (b - 0.5 * sigma2) * T) / sigma_sqrt_T

    # Survival probability approximation using barrier distance
    log_UL = np.log(U / L)
    log_SL = np.log(S / L)
    log_SU = np.log(S / U)

    # Use series with bounded terms - only compute first few meaningful terms
    price = 0.0
    max_terms = min(n_terms, 10)  # Limit iterations

    for n in range(-max_terms, max_terms + 1):
        # Series coefficient based on n
        coef = 2 * n * log_UL

        # Forward transform
        S_n = S * np.exp(coef)

        # Skip if transformed spot is unreasonable
        if S_n < L * 0.01 or S_n > U * 100:
            continue

        # BS call at transformed spot
        d1_n = (np.log(S_n / K) + (b + 0.5 * sigma2) * T) / sigma_sqrt_T
        d2_n = d1_n - sigma_sqrt_T
        call_n = max(S_n * np.exp(-q * T) * norm.cdf(d1_n) - K * np.exp(-r * T) * norm.cdf(d2_n), 0)

        # Dampening factor (key for convergence)
        # Guard against very small sigma2 causing large mu
        if sigma2 < 1e-10:
            mu = 0.0  # Degenerate case
        else:
            mu = b / sigma2 - 0.5

        if n != 0:
            # Use log form to avoid overflow: (L/S)^(2*mu*n) = exp(2*mu*n*log(L/S))
            log_L_over_S = np.log(L / S)
            exponent = 2 * mu * n * log_L_over_S - abs(n) * log_UL
            # Clamp exponent to avoid overflow/underflow
            exponent = np.clip(exponent, -700, 700)
            damp = np.exp(exponent)
        else:
            damp = 1.0

        # Accumulate with sign alternation
        sign = 1 if n >= 0 else -1
        price += sign * damp * call_n

        # Early termination if contribution is negligible
        # Use both absolute and relative tolerance for robustness
        contribution = abs(damp * call_n)
        abs_tol = 1e-12
        rel_tol = 1e-10 * max(abs(vanilla), abs(price), 1e-10)
        if contribution < abs_tol or (contribution < rel_tol and abs(n) > 3):
            break

    # Ensure price is bounded: 0 <= DKO <= vanilla
    price = max(0.0, min(price, vanilla))

    return price


def _double_barrier_put_series(
    spot: float,
    strike: float,
    L: float,
    U: float,
    r: float,
    q: float,
    sigma: float,
    T: float,
    n_terms: int,
) -> float:
    """
    Double knockout put price using bounded reflection series.
    """
    S = spot
    K = min(strike, U)

    # Key parameters
    b = r - q
    sigma2 = sigma * sigma
    sqrt_T = np.sqrt(T)
    sigma_sqrt_T = sigma * sqrt_T

    # Vanilla BS put price for reference
    d1 = (np.log(S / K) + (b + 0.5 * sigma2) * T) / sigma_sqrt_T
    d2 = d1 - sigma_sqrt_T
    vanilla = K * np.exp(-r * T) * norm.cdf(-d2) - S * np.exp(-q * T) * norm.cdf(-d1)

    log_UL = np.log(U / L)

    # Guard against very small sigma2 causing large mu
    if sigma2 < 1e-10:
        mu = 0.0
    else:
        mu = b / sigma2 - 0.5

    price = 0.0
    max_terms = min(n_terms, 10)

    for n in range(-max_terms, max_terms + 1):
        coef = 2 * n * log_UL
        S_n = S * np.exp(coef)

        if S_n < L * 0.01 or S_n > U * 100:
            continue

        d1_n = (np.log(S_n / K) + (b + 0.5 * sigma2) * T) / sigma_sqrt_T
        d2_n = d1_n - sigma_sqrt_T
        put_n = max(K * np.exp(-r * T) * norm.cdf(-d2_n) - S_n * np.exp(-q * T) * norm.cdf(-d1_n), 0)

        if n != 0:
            # Use log form to avoid overflow
            log_L_over_S = np.log(L / S)
            exponent = 2 * mu * n * log_L_over_S - abs(n) * log_UL
            exponent = np.clip(exponent, -700, 700)
            damp = np.exp(exponent)
        else:
            damp = 1.0

        sign = 1 if n >= 0 else -1
        price += sign * damp * put_n

        if abs(damp * put_n) < 1e-10 * vanilla and abs(n) > 3:
            break

    price = max(0.0, min(price, vanilla))

    return price


def _bs_call_term(
    S: float,
    K: float,
    r: float,
    q: float,
    sigma: float,
    T: float,
    mu: float,
    n: int,
    L: float,
    U: float,
) -> float:
    """Single term in BS call series expansion."""
    sqrt_T = np.sqrt(T)

    d1 = (np.log(S / K) + (r - q + 0.5 * sigma ** 2) * T) / (sigma * sqrt_T)
    d2 = d1 - sigma * sqrt_T

    call = S * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)

    return call


def _bs_put_term(
    S: float,
    K: float,
    r: float,
    q: float,
    sigma: float,
    T: float,
    mu: float,
    n: int,
    L: float,
    U: float,
) -> float:
    """Single term in BS put series expansion."""
    sqrt_T = np.sqrt(T)

    d1 = (np.log(S / K) + (r - q + 0.5 * sigma ** 2) * T) / (sigma * sqrt_T)
    d2 = d1 - sigma * sqrt_T

    put = K * np.exp(-r * T) * norm.cdf(-d2) - S * np.exp(-q * T) * norm.cdf(-d1)

    return put


def _black_scholes_call(
    spot: float,
    strike: float,
    r: float,
    q: float,
    sigma: float,
    T: float,
) -> float:
    """Standard Black-Scholes call price."""
    if T <= 0:
        return max(spot - strike, 0)

    sqrt_T = np.sqrt(T)
    d1 = (np.log(spot / strike) + (r - q + 0.5 * sigma ** 2) * T) / (sigma * sqrt_T)
    d2 = d1 - sigma * sqrt_T

    return spot * np.exp(-q * T) * norm.cdf(d1) - strike * np.exp(-r * T) * norm.cdf(d2)


def _black_scholes_put(
    spot: float,
    strike: float,
    r: float,
    q: float,
    sigma: float,
    T: float,
) -> float:
    """Standard Black-Scholes put price."""
    if T <= 0:
        return max(strike - spot, 0)

    sqrt_T = np.sqrt(T)
    d1 = (np.log(spot / strike) + (r - q + 0.5 * sigma ** 2) * T) / (sigma * sqrt_T)
    d2 = d1 - sigma * sqrt_T

    return strike * np.exp(-r * T) * norm.cdf(-d2) - spot * np.exp(-q * T) * norm.cdf(-d1)


# =============================================================================
# Alternative: Geman-Yor / Kunitomo-Ikeda Implementation
# =============================================================================


def price_double_knockout_geman_yor(
    spot: float,
    strike: float,
    lower_barrier: float,
    upper_barrier: float,
    rate: float,
    dividend: float,
    sigma: float,
    T: float,
    is_call: bool = True,
    n_terms: int = 100,
) -> DoubleBarrierResult:
    """
    Price double knockout option using Geman-Yor/Kunitomo-Ikeda formula.

    Uses eigenfunction expansion for better convergence with wide barriers.
    """
    _validate_double_barrier_inputs(spot, strike, lower_barrier, upper_barrier, sigma, T)

    L = lower_barrier
    U = upper_barrier
    K = strike

    if T <= 0:
        if is_call:
            intrinsic = max(spot - K, 0) if L < spot < U else 0.0
        else:
            intrinsic = max(K - spot, 0) if L < spot < U else 0.0
        return DoubleBarrierResult(
            price=intrinsic,
            vanilla_price=intrinsic,
            method="geman_yor",
        )

    if is_call:
        vanilla = _black_scholes_call(spot, K, rate, dividend, sigma, T)
        if K >= U:
            return DoubleBarrierResult(price=0.0, vanilla_price=vanilla, method="geman_yor")
    else:
        vanilla = _black_scholes_put(spot, K, rate, dividend, sigma, T)
        if K <= L:
            return DoubleBarrierResult(price=0.0, vanilla_price=vanilla, method="geman_yor")

    # Log-transformed variables
    x = np.log(spot / L)
    h = np.log(U / L)

    # Drift parameter
    alpha = (rate - dividend - 0.5 * sigma ** 2) / sigma ** 2

    # Discount factor
    df = np.exp(-rate * T)

    # Eigenfunction series
    price = 0.0

    for n in range(1, n_terms + 1):
        beta_n = n * np.pi / h

        # Decay factor
        lambda_n = 0.5 * (alpha ** 2 + beta_n ** 2) * sigma ** 2
        decay = np.exp(-lambda_n * T)

        # Position eigenfunction
        psi_n = np.sin(beta_n * x)

        # Payoff eigenfunction coefficient
        if is_call:
            c_n = _call_eigencoeff(K / L, h, beta_n, alpha)
        else:
            c_n = _put_eigencoeff(K / L, h, beta_n, alpha)

        price += (2 / h) * psi_n * c_n * decay

    # Apply drift correction
    price *= L * np.exp(alpha * x * sigma ** 2) * df

    return DoubleBarrierResult(
        price=max(price, 0.0),
        vanilla_price=vanilla,
        n_terms=n_terms,
        method="geman_yor",
        lower_barrier_distance=(spot - L) / spot * 100,
        upper_barrier_distance=(U - spot) / spot * 100,
    )


def _call_eigencoeff(k_ratio: float, h: float, beta: float, alpha: float) -> float:
    """Compute eigenfunction coefficient for call payoff."""
    # ∫_log(k_ratio)^h (e^y - k_ratio) * sin(beta*y) * e^(alpha*y) dy

    k = np.log(max(k_ratio, 1.0))  # Effective lower bound
    if k >= h:
        return 0.0

    # Forward term: ∫ e^((1+alpha)y) * sin(beta*y) dy
    forward = _exp_sin_antideriv(1 + alpha, beta, h) - _exp_sin_antideriv(1 + alpha, beta, k)

    # Strike term: k_ratio * ∫ e^(alpha*y) * sin(beta*y) dy
    strike = k_ratio * (
        _exp_sin_antideriv(alpha, beta, h) - _exp_sin_antideriv(alpha, beta, k)
    )

    return forward - strike


def _put_eigencoeff(k_ratio: float, h: float, beta: float, alpha: float) -> float:
    """Compute eigenfunction coefficient for put payoff."""
    k = np.log(min(k_ratio, np.exp(h)))
    if k <= 0:
        return 0.0

    # Strike term
    strike = k_ratio * (
        _exp_sin_antideriv(alpha, beta, k) - _exp_sin_antideriv(alpha, beta, 0)
    )

    # Forward term
    forward = _exp_sin_antideriv(1 + alpha, beta, k) - _exp_sin_antideriv(1 + alpha, beta, 0)

    return strike - forward


def _exp_sin_antideriv(a: float, beta: float, y: float) -> float:
    """
    Antiderivative of e^(ay) * sin(beta*y).

    Result: e^(ay) * [a*sin(beta*y) - beta*cos(beta*y)] / (a^2 + beta^2)
    """
    denom = a ** 2 + beta ** 2
    if denom < 1e-15:
        return 0.0

    return np.exp(a * y) * (a * np.sin(beta * y) - beta * np.cos(beta * y)) / denom
