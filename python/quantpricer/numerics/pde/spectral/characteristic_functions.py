"""
Characteristic Functions for Option Pricing
============================================

Characteristic functions φ(u) = E[exp(i*u*X)] for various stochastic processes.

The characteristic function is the Fourier transform of the probability density.
It's the key ingredient for Fourier-based pricing methods like COS.

Implemented models:
- Black-Scholes (GBM)
- Heston stochastic volatility
- Variance Gamma (VG)
- CGMY
"""

from dataclasses import dataclass
from typing import Protocol, runtime_checkable, Callable
import numpy as np
from numpy.typing import NDArray


@runtime_checkable
class CharacteristicFunction(Protocol):
    """Protocol for characteristic functions."""

    def __call__(self, u: NDArray[np.complex128], T: float) -> NDArray[np.complex128]:
        """
        Evaluate characteristic function at complex points u.

        Args:
            u: Complex frequency values
            T: Time to maturity

        Returns:
            φ(u; T) = E[exp(i*u*X_T)]
        """
        ...

    @property
    def model_name(self) -> str:
        """Name of the underlying model."""
        ...


@dataclass(frozen=True)
class BlackScholesCharFunc:
    """
    Characteristic function for Black-Scholes (GBM) model.

    Under risk-neutral measure:
    dS/S = (r - q) dt + σ dW

    Log-price X = ln(S_T/S_0) has characteristic function:
    φ(u) = exp(i*u*μ*T - 0.5*σ²*T*u²)

    where μ = r - q - 0.5*σ²
    """

    rate: float  # Risk-free rate
    dividend: float  # Dividend yield
    volatility: float  # Volatility

    @property
    def model_name(self) -> str:
        return "black_scholes"

    def __call__(self, u: NDArray[np.complex128], T: float) -> NDArray[np.complex128]:
        """Evaluate characteristic function."""
        sigma = self.volatility
        mu = self.rate - self.dividend - 0.5 * sigma**2

        # φ(u) = exp(i*u*μ*T - 0.5*σ²*T*u²)
        return np.exp(1j * u * mu * T - 0.5 * sigma**2 * T * u**2)

    def cumulants(self, T: float) -> tuple[float, float, float, float]:
        """
        Return first four cumulants of log-price distribution.

        Used for truncation range estimation in COS method.

        Returns:
            (c1, c2, c3, c4): mean, variance, skewness*var^1.5, kurtosis*var^2
        """
        sigma = self.volatility
        mu = self.rate - self.dividend - 0.5 * sigma**2

        c1 = mu * T  # Mean
        c2 = sigma**2 * T  # Variance
        c3 = 0.0  # Skewness (normal distribution)
        c4 = 0.0  # Excess kurtosis (normal distribution)

        return c1, c2, c3, c4


@dataclass(frozen=True)
class HestonCharFunc:
    """
    Characteristic function for Heston stochastic volatility model.

    Model dynamics:
    dS/S = (r - q) dt + √v dW_S
    dv = κ(θ - v) dt + σ√v dW_v
    dW_S dW_v = ρ dt

    The characteristic function has closed-form (Heston 1993):
    φ(u) = exp(C(u,T) + D(u,T)*v0 + i*u*ln(S0))

    We compute φ for log-price X = ln(S_T/S_0), so the spot term drops.
    """

    rate: float  # Risk-free rate
    dividend: float  # Dividend yield
    v0: float  # Initial variance
    kappa: float  # Mean reversion speed
    theta: float  # Long-term variance
    sigma: float  # Vol of vol
    rho: float  # Correlation

    @property
    def model_name(self) -> str:
        return "heston"

    def __call__(self, u: NDArray[np.complex128], T: float) -> NDArray[np.complex128]:
        """
        Evaluate Heston characteristic function.

        Uses the formulation from Albrecher et al. (2007) for numerical stability.
        """
        kappa = self.kappa
        theta = self.theta
        sigma = self.sigma
        rho = self.rho
        v0 = self.v0
        r = self.rate
        q = self.dividend

        # Adjust for risk-neutral drift
        # Under risk-neutral measure: drift of log-price is (r - q - v/2)
        # The characteristic function is for X = ln(S_T/S_0)

        # Complex intermediate values
        xi = kappa - 1j * rho * sigma * u
        d = np.sqrt(xi**2 + sigma**2 * (u**2 + 1j * u))

        # Use formulation that avoids numerical issues
        # g = (xi - d) / (xi + d)
        g1 = xi + d
        g2 = xi - d

        # Guard against division by zero when g1 ≈ 0 (array-safe)
        # Use np.where for element-wise conditional
        g1_safe = np.where(np.abs(g1) < 1e-14, 1e-14 + 0j, g1)
        g = g2 / g1_safe

        # Exponential terms
        exp_dT = np.exp(-d * T)

        # C and D functions
        # Guard against near-zero denominator (array-safe)
        denom_D = 1 - g * exp_dT
        denom_D_safe = np.where(np.abs(denom_D) < 1e-14, 1e-14 + 0j, denom_D)

        D = (g2 / sigma**2) * (1 - exp_dT) / denom_D_safe

        # For C, guard against log of zero/negative (array-safe)
        log_numer = 1 - g * exp_dT
        log_denom = 1 - g

        # Use np.where for safe log computation
        # When log_denom ≈ 0 (g ≈ 1), use L'Hopital limit: -d*T
        # Otherwise compute log normally
        log_denom_safe = np.where(np.abs(log_denom) < 1e-14, 1.0, log_denom)
        log_numer_safe = np.where(np.abs(log_numer) < 1e-14, 1e-14, log_numer)

        log_term_normal = np.log(log_numer_safe / log_denom_safe)
        log_term = np.where(np.abs(log_denom) < 1e-14, -d * T, log_term_normal)

        C = (r - q) * 1j * u * T + (kappa * theta / sigma**2) * (
            g2 * T - 2 * log_term
        )

        return np.exp(C + D * v0)

    def cumulants(self, T: float) -> tuple[float, float, float, float]:
        """
        Approximate cumulants of log-price distribution.

        For truncation range estimation in COS method.
        Uses formulas from Fang & Oosterlee (2008) appendix.

        Returns:
            (c1, c2, c3, c4): First four cumulants
            - c1: Mean of log(S_T/S_0)
            - c2: Variance
            - c3: Third cumulant (not skewness)
            - c4: Fourth cumulant (not kurtosis)
        """
        kappa = self.kappa
        theta = self.theta
        sigma = self.sigma
        rho = self.rho
        v0 = self.v0
        r = self.rate
        q = self.dividend

        # For numerical stability
        if abs(kappa) < 1e-10:
            # Degenerate case: no mean reversion
            c1 = (r - q - 0.5 * v0) * T
            c2 = v0 * T
            c3 = 0.0
            c4 = 0.0
            return c1, c2, c3, c4

        # Helper functions for cumulant calculation
        exp_kT = np.exp(-kappa * T)

        # c1: Mean of log(S_T/S_0)
        # E[∫v_s ds] = θT + (v0 - θ)(1 - e^{-κT})/κ
        int_v = theta * T + (v0 - theta) * (1 - exp_kT) / kappa
        c1 = (r - q) * T - 0.5 * int_v

        # c2: Variance (integrated variance)
        # Var[log(S_T/S_0)] ≈ E[∫v_s ds]
        # More accurate formula from Gatheral
        c2 = (
            (v0 * sigma**2 / kappa) * (1 - exp_kT)**2 / (4 * kappa)
            + (theta * sigma**2 / (2 * kappa**2))
            * (T - 2 * (1 - exp_kT) / kappa + (1 - exp_kT**2) / (2 * kappa))
            + theta * T
            + (v0 - theta) * (1 - exp_kT) / kappa
        )
        # Simplified: use the main variance term
        c2 = theta * T + (v0 - theta) * (1 - exp_kT) / kappa

        # c3: Third cumulant (skewness contribution)
        # Approximation for small sigma
        c3 = (sigma * rho / kappa) * (
            (v0 - theta) * (1 - exp_kT) + theta * kappa * T
        )

        # c4: Fourth cumulant (kurtosis contribution)
        # Small correction - keep it bounded to avoid over-widening truncation
        # The fourth cumulant grows as O(sigma^2 * T)
        c4 = (sigma**2 / (8 * kappa**3)) * (
            (v0 - theta) * (1 - exp_kT) * (1 + exp_kT)
            + 2 * theta * kappa * T
        )

        return c1, c2, c3, c4


@dataclass(frozen=True)
class VarianceGammaCharFunc:
    """
    Characteristic function for Variance Gamma (VG) model.

    The VG process is a Brownian motion with drift, time-changed by a Gamma process.
    X_t = θ*G_t + σ*W_{G_t}

    where G_t is a Gamma process with unit mean rate and variance rate ν.

    Characteristic function:
    φ(u) = exp(i*u*ω*T) * (1 - i*u*θ*ν + 0.5*σ²*ν*u²)^{-T/ν}

    where ω is the convexity correction.
    """

    rate: float  # Risk-free rate
    dividend: float  # Dividend yield
    sigma: float  # Volatility of BM component
    theta_vg: float  # Drift of BM component (renamed to avoid confusion)
    nu: float  # Variance rate of Gamma time change

    @property
    def model_name(self) -> str:
        return "variance_gamma"

    def __call__(self, u: NDArray[np.complex128], T: float) -> NDArray[np.complex128]:
        """Evaluate VG characteristic function."""
        sigma = self.sigma
        theta = self.theta_vg
        nu = self.nu
        r = self.rate
        q = self.dividend

        # Convexity correction for risk-neutral pricing
        # Guard against nu = 0 and invalid log argument
        if abs(nu) < 1e-14:
            omega = 0.0  # Degenerate to GBM case
        else:
            log_arg = 1 - theta * nu - 0.5 * sigma**2 * nu
            if log_arg <= 0:
                log_arg = 1e-14  # Clamp to prevent log of non-positive
            omega = (1 / nu) * np.log(log_arg)

        # Characteristic function
        phi = np.exp(1j * u * (r - q + omega) * T)
        phi *= (1 - 1j * u * theta * nu + 0.5 * sigma**2 * nu * u**2) ** (-T / nu)

        return phi

    def cumulants(self, T: float) -> tuple[float, float, float, float]:
        """Cumulants of VG log-price distribution."""
        sigma = self.sigma
        theta = self.theta_vg
        nu = self.nu
        r = self.rate
        q = self.dividend

        # Guard against nu = 0 and invalid log argument
        if abs(nu) < 1e-14:
            omega = 0.0  # Degenerate to GBM case
        else:
            log_arg = 1 - theta * nu - 0.5 * sigma**2 * nu
            if log_arg <= 0:
                log_arg = 1e-14  # Clamp to prevent log of non-positive
            omega = (1 / nu) * np.log(log_arg)

        c1 = (r - q + omega + theta) * T
        c2 = (sigma**2 + nu * theta**2) * T
        c3 = 2 * theta**3 * nu**2 + 3 * sigma**2 * theta * nu
        c4 = 3 * sigma**4 * nu + 12 * sigma**2 * theta**2 * nu**2 + 6 * theta**4 * nu**3

        return c1, c2 * T, c3 * T, c4 * T


# Factory function
def create_characteristic_function(
    model: str,
    **params,
) -> CharacteristicFunction:
    """
    Factory function to create characteristic function.

    Args:
        model: Model name ('black_scholes', 'heston', 'vg')
        **params: Model-specific parameters

    Returns:
        CharacteristicFunction instance
    """
    model_lower = model.lower().replace("-", "_").replace(" ", "_")

    if model_lower in ("black_scholes", "bs", "gbm"):
        return BlackScholesCharFunc(
            rate=params.get("rate", 0.0),
            dividend=params.get("dividend", 0.0),
            volatility=params.get("volatility", 0.2),
        )
    elif model_lower == "heston":
        return HestonCharFunc(
            rate=params.get("rate", 0.0),
            dividend=params.get("dividend", 0.0),
            v0=params.get("v0", 0.04),
            kappa=params.get("kappa", 2.0),
            theta=params.get("theta", 0.04),
            sigma=params.get("sigma", 0.3),
            rho=params.get("rho", -0.7),
        )
    elif model_lower in ("variance_gamma", "vg"):
        return VarianceGammaCharFunc(
            rate=params.get("rate", 0.0),
            dividend=params.get("dividend", 0.0),
            sigma=params.get("sigma", 0.2),
            theta_vg=params.get("theta_vg", -0.1),
            nu=params.get("nu", 0.2),
        )
    else:
        raise ValueError(f"Unknown model: {model}")
