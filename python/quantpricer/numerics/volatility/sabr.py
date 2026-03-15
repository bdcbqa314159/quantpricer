"""
SABR Stochastic Alpha Beta Rho volatility model - Numerical Implementation.

Pure numerical algorithms for SABR volatility calculations (Hagan's approximation).
These are low-level routines used by both curves and models modules.

Model Dynamics:
    dF = σ F^β dW_1
    dσ = α σ dW_2
    dW_1·dW_2 = ρ dt

Parameters:
    α (alpha): Vol of vol
    β (beta): CEV exponent (0 = normal, 1 = lognormal)
    ρ (rho): Correlation (-1 < ρ < 1)
    ν (nu/sigma_0): Initial volatility

References:
    - Hagan et al. (2002). "Managing Smile Risk"
    - Obloj (2008). "Fine-tune Your Smile"
    - West, G. (2005). "Calibration of the SABR Model"
"""

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
from scipy import optimize


@dataclass
class SABRParams:
    """
    SABR model parameters.

    Attributes:
        alpha: Vol of vol.
        beta: CEV exponent (0 = normal, 1 = lognormal).
        rho: Correlation (-1 < ρ < 1).
        nu: Initial volatility (also called sigma_0).
    """

    alpha: float = 0.3
    beta: float = 0.5
    rho: float = -0.2
    nu: float = 0.2  # sigma_0

    def validate(self) -> Tuple[bool, str]:
        """Check parameter constraints."""
        if self.alpha <= 0:
            return False, f"alpha must be positive, got {self.alpha}"
        if self.beta < 0 or self.beta > 1:
            return False, f"beta must be in [0, 1], got {self.beta}"
        if abs(self.rho) >= 1:
            return False, f"rho must be in (-1, 1), got {self.rho}"
        if self.nu <= 0:
            return False, f"nu must be positive, got {self.nu}"
        return True, ""

    def to_dict(self) -> Dict[str, float]:
        """Convert to dictionary."""
        return {"alpha": self.alpha, "beta": self.beta, "rho": self.rho, "nu": self.nu}


@dataclass
class ShiftedSABRParams:
    """
    Shifted SABR model parameters for negative rates.

    The shifted SABR model applies a shift to handle negative forwards/strikes:
        F_shifted = F + shift
        K_shifted = K + shift

    Attributes:
        alpha: Vol of vol.
        beta: CEV exponent (0 = normal, 1 = lognormal).
        rho: Correlation (-1 < ρ < 1).
        nu: Initial volatility (also called sigma_0).
        shift: Displacement for negative rates (typically 0.01-0.05).
    """

    alpha: float = 0.3
    beta: float = 0.5
    rho: float = -0.2
    nu: float = 0.2
    shift: float = 0.03  # 3% shift for negative rates

    def validate(self) -> Tuple[bool, str]:
        """Check parameter constraints."""
        if self.alpha <= 0:
            return False, f"alpha must be positive, got {self.alpha}"
        if self.beta < 0 or self.beta > 1:
            return False, f"beta must be in [0, 1], got {self.beta}"
        if abs(self.rho) >= 1:
            return False, f"rho must be in (-1, 1), got {self.rho}"
        if self.nu <= 0:
            return False, f"nu must be positive, got {self.nu}"
        if self.shift < 0:
            return False, f"shift must be non-negative, got {self.shift}"
        return True, ""

    def to_dict(self) -> Dict[str, float]:
        """Convert to dictionary."""
        return {
            "alpha": self.alpha,
            "beta": self.beta,
            "rho": self.rho,
            "nu": self.nu,
            "shift": self.shift,
        }

    def to_sabr_params(self) -> SABRParams:
        """Convert to standard SABR params (without shift)."""
        return SABRParams(
            alpha=self.alpha,
            beta=self.beta,
            rho=self.rho,
            nu=self.nu,
        )


# =============================================================================
# Core SABR Functions
# =============================================================================


def sabr_implied_vol(
    F: float,
    K: float,
    T: float,
    alpha: float,
    beta: float,
    rho: float,
    nu: float,
    model_type: str = "lognormal",
) -> float:
    """
    Hagan's SABR implied volatility approximation.

    Args:
        F: Forward price.
        K: Strike.
        T: Time to expiry.
        alpha: Vol of vol.
        beta: CEV exponent.
        rho: Correlation.
        nu: Initial vol (sigma_0).
        model_type: "lognormal" (Black) or "normal" (Bachelier).

    Returns:
        Implied volatility.
    """
    if F <= 0 or K <= 0 or T <= 0:
        if model_type == "normal":
            return alpha
        return alpha / max(F, 0.001) ** (1 - beta) if F > 0 else alpha

    # Guard against invalid nu (vol of vol)
    if nu <= 0:
        raise ValueError(f"SABR nu (vol of vol) must be positive, got {nu}")

    # Handle ATM case
    if abs(F - K) < 1e-10:
        return sabr_atm_vol(F, T, alpha, beta, rho, nu, model_type)

    FK = F * K
    logFK = np.log(F / K)

    # (FK)^{(1-β)/2}
    FK_pow = FK ** ((1 - beta) / 2)

    # z = α/ν * (FK)^{(1-β)/2} * log(F/K)
    z = (alpha / nu) * FK_pow * logFK

    # x(z) = log[(√(1-2ρz+z²) + z - ρ) / (1-ρ)]
    # Check discriminant before sqrt to avoid NaN
    discriminant = 1 - 2 * rho * z + z**2
    if discriminant < 0:
        # For extreme parameters where discriminant is negative,
        # fall back to ATM approximation
        import warnings
        warnings.warn(
            f"SABR discriminant negative ({discriminant:.2e}) for z={z:.4f}, rho={rho:.4f}. "
            "Using ATM approximation.",
            RuntimeWarning,
            stacklevel=2,
        )
        return sabr_atm_vol(F, T, alpha, beta, rho, nu, model_type)

    sqrt_term = np.sqrt(discriminant)

    # Avoid log of non-positive values
    log_arg = (sqrt_term + z - rho) / (1 - rho)
    if log_arg <= 0:
        return sabr_atm_vol(F, T, alpha, beta, rho, nu, model_type)

    x_z = np.log(log_arg)

    # z / x(z) term
    if abs(x_z) < 1e-10:
        z_over_x = 1.0
    else:
        z_over_x = z / x_z

    # Numerator term
    term1 = nu / FK_pow

    # Denominator expansion
    one_minus_beta = 1 - beta
    denom_expansion = (
        1
        + (one_minus_beta**2 / 24) * logFK**2
        + (one_minus_beta**4 / 1920) * logFK**4
    )

    # Higher order terms
    term2_a = (one_minus_beta**2 / 24) * nu**2 / FK_pow**2
    term2_b = (rho * beta * alpha * nu) / (4 * FK_pow)
    term2_c = (2 - 3 * rho**2) * alpha**2 / 24
    term2 = 1 + (term2_a + term2_b + term2_c) * T

    vol = term1 * z_over_x * term2 / denom_expansion

    if model_type == "normal":
        # Convert to normal vol: σ_N ≈ σ_LN * F (for ATM)
        vol = vol * FK_pow

    return max(vol, 1e-8)


def sabr_atm_vol(
    F: float,
    T: float,
    alpha: float,
    beta: float,
    rho: float,
    nu: float,
    model_type: str = "lognormal",
) -> float:
    """
    SABR ATM implied volatility.

    Args:
        F: Forward.
        T: Time to expiry.
        alpha, beta, rho, nu: SABR parameters.
        model_type: "lognormal" or "normal".

    Returns:
        ATM implied volatility.
    """
    if model_type == "normal" or beta == 0:
        # Normal ATM vol
        term2 = ((2 - 3 * rho**2) / 24) * alpha**2 * T
        return nu * (1 + term2)

    # Lognormal ATM vol
    F_pow = F ** (beta - 1)
    term1 = nu * F_pow

    one_minus_beta = 1 - beta
    term2_a = (one_minus_beta**2 / 24) * nu**2 * F ** (2 * beta - 2)
    term2_b = (rho * beta * alpha * nu * F_pow) / 4
    term2_c = (2 - 3 * rho**2) * alpha**2 / 24
    term2 = 1 + (term2_a + term2_b + term2_c) * T

    return term1 * term2


def sabr_smile(
    F: float,
    T: float,
    strikes: np.ndarray,
    alpha: float,
    beta: float,
    rho: float,
    nu: float,
    model_type: str = "lognormal",
) -> np.ndarray:
    """
    Generate SABR volatility smile.

    Args:
        F: Forward.
        T: Time to expiry.
        strikes: Array of strikes.
        alpha, beta, rho, nu: SABR params.
        model_type: "lognormal" or "normal".

    Returns:
        Array of implied vols.
    """
    return np.array(
        [sabr_implied_vol(F, K, T, alpha, beta, rho, nu, model_type) for K in strikes]
    )


def sabr_normal_vol(
    forward: float,
    strike: float,
    time_to_expiry: float,
    alpha: float,
    beta: float,
    rho: float,
    nu: float,
) -> float:
    """
    Calculate SABR implied normal (Bachelier) volatility.

    Args:
        forward: Forward price
        strike: Strike price
        time_to_expiry: Time to expiry in years
        alpha: Initial volatility level
        beta: CEV exponent
        rho: Correlation
        nu: Vol of vol

    Returns:
        Implied normal (Bachelier) volatility
    """
    if time_to_expiry <= 0:
        return 0.0

    # ATM case
    if abs(forward - strike) < 1e-12:
        return _sabr_normal_atm_vol(forward, time_to_expiry, alpha, beta, rho, nu)

    f_mid = (forward + strike) / 2

    # Guard against very small f_mid to avoid division issues
    f_mid = max(f_mid, 1e-10)

    log_fk = np.log(forward / strike)

    if abs(nu) < 1e-10:
        zeta = 0
        i_h = 1
    else:
        # Guard against small alpha
        if abs(alpha) < 1e-10:
            return float(max(nu * f_mid**beta, 1e-10))

        zeta = (nu / alpha) * (forward - strike) / f_mid**beta

        # Check discriminant before sqrt
        discriminant = 1 - 2 * rho * zeta + zeta**2
        if discriminant < 0:
            # Fall back to ATM approximation
            return _sabr_normal_atm_vol(forward, time_to_expiry, alpha, beta, rho, nu)

        sqrt_term = np.sqrt(discriminant)

        # Avoid log of non-positive values
        log_arg = (sqrt_term + zeta - rho) / (1 - rho)
        if log_arg <= 0:
            return _sabr_normal_atm_vol(forward, time_to_expiry, alpha, beta, rho, nu)

        i_h = np.log(log_arg)
        if abs(i_h) < 1e-10:
            i_h = 1
        else:
            i_h = zeta / i_h

    # Leading order
    sigma_n = alpha * f_mid**beta * i_h

    # Correction terms
    if abs(forward - strike) > 1e-10:
        # Guard against f_mid being very small in power terms
        f_mid_pow = max(f_mid**(2 - 2 * beta), 1e-20)
        c1 = (beta * (beta - 2) / 24) * alpha**2 / f_mid_pow
        c2 = rho * nu * alpha * beta / (4 * max(f_mid**(1 - beta), 1e-10))
        c3 = (2 - 3 * rho**2) * nu**2 / 24

        sigma_n *= (1 + (c1 + c2 + c3) * time_to_expiry)

    return float(max(float(sigma_n), 1e-10))


def _sabr_normal_atm_vol(
    forward: float,
    time_to_expiry: float,
    alpha: float,
    beta: float,
    rho: float,
    nu: float,
) -> float:
    """SABR normal ATM vol."""
    # Guard against very small forward values causing division issues
    forward = max(forward, 1e-10)

    # Guard against beta=1 causing forward**(2-2*beta) = forward**0 = 1 but
    # beta=1 with forward near 0 can still cause issues in other terms
    exp_2beta_minus_2 = 2 - 2 * beta
    exp_1_minus_beta = 1 - beta

    if abs(exp_2beta_minus_2) > 1e-10:
        f_pow_2beta_minus_2 = forward ** exp_2beta_minus_2
    else:
        f_pow_2beta_minus_2 = 1.0

    if abs(exp_1_minus_beta) > 1e-10:
        f_pow_1_minus_beta = forward ** exp_1_minus_beta
    else:
        f_pow_1_minus_beta = 1.0

    c1 = beta * (beta - 2) * alpha**2 / (24 * max(f_pow_2beta_minus_2, 1e-20))
    c2 = rho * nu * alpha * beta / (4 * max(f_pow_1_minus_beta, 1e-20))
    c3 = (2 - 3 * rho**2) * nu**2 / 24

    sigma_n = alpha * forward**beta * (1 + (c1 + c2 + c3) * time_to_expiry)

    return float(max(float(sigma_n), 1e-10))


# =============================================================================
# Shifted SABR for Negative Rates
# =============================================================================


def shifted_sabr_implied_vol(
    F: float,
    K: float,
    T: float,
    alpha: float,
    beta: float,
    rho: float,
    nu: float,
    shift: float,
    model_type: str = "lognormal",
) -> float:
    """
    Shifted SABR implied volatility for negative rates.

    Applies Hagan's approximation to shifted forward and strike:
        F_shifted = F + shift
        K_shifted = K + shift

    Args:
        F: Forward rate (can be negative).
        K: Strike (can be negative).
        T: Time to expiry.
        alpha: Vol of vol.
        beta: CEV exponent.
        rho: Correlation.
        nu: Initial vol (sigma_0).
        shift: Displacement (must ensure F + shift > 0 and K + shift > 0).
        model_type: "lognormal" (Black) or "normal" (Bachelier).

    Returns:
        Implied volatility (shifted lognormal or shifted normal).

    Raises:
        ValueError: If shifted forward or strike is non-positive.
    """
    F_shifted = F + shift
    K_shifted = K + shift

    if F_shifted <= 0:
        raise ValueError(
            f"Shifted forward must be positive: F={F}, shift={shift}, "
            f"F_shifted={F_shifted}"
        )
    if K_shifted <= 0:
        raise ValueError(
            f"Shifted strike must be positive: K={K}, shift={shift}, "
            f"K_shifted={K_shifted}"
        )

    # Apply standard SABR to shifted values
    return sabr_implied_vol(
        F_shifted, K_shifted, T, alpha, beta, rho, nu, model_type
    )


def shifted_sabr_atm_vol(
    F: float,
    T: float,
    alpha: float,
    beta: float,
    rho: float,
    nu: float,
    shift: float,
    model_type: str = "lognormal",
) -> float:
    """
    Shifted SABR ATM implied volatility.

    Args:
        F: Forward rate (can be negative).
        T: Time to expiry.
        alpha, beta, rho, nu: SABR parameters.
        shift: Displacement.
        model_type: "lognormal" or "normal".

    Returns:
        ATM implied volatility.
    """
    F_shifted = F + shift
    if F_shifted <= 0:
        raise ValueError(f"Shifted forward must be positive: F={F}, shift={shift}")

    return sabr_atm_vol(F_shifted, T, alpha, beta, rho, nu, model_type)


def shifted_sabr_smile(
    F: float,
    T: float,
    strikes: np.ndarray,
    alpha: float,
    beta: float,
    rho: float,
    nu: float,
    shift: float,
    model_type: str = "lognormal",
) -> np.ndarray:
    """
    Generate shifted SABR volatility smile.

    Args:
        F: Forward rate (can be negative).
        T: Time to expiry.
        strikes: Array of strikes (can be negative).
        alpha, beta, rho, nu: SABR parameters.
        shift: Displacement.
        model_type: "lognormal" or "normal".

    Returns:
        Array of implied vols.
    """
    return np.array([
        shifted_sabr_implied_vol(F, K, T, alpha, beta, rho, nu, shift, model_type)
        for K in strikes
    ])


def compute_minimum_shift(
    F: float,
    strikes: np.ndarray,
    buffer: float = 0.001,
) -> float:
    """
    Compute minimum shift required for shifted SABR.

    The shift must ensure both F + shift > 0 and K + shift > 0
    for all strikes.

    Args:
        F: Forward rate.
        strikes: Array of strikes.
        buffer: Safety buffer above minimum (default 10 bps).

    Returns:
        Minimum required shift.
    """
    min_value = min(F, np.min(strikes))
    if min_value >= 0:
        return 0.0
    return -min_value + buffer


# =============================================================================
# Conversion Utilities
# =============================================================================


def shifted_to_normal_vol(
    shifted_lognormal_vol: float,
    F: float,
    K: float,
    T: float,
    shift: float,
) -> float:
    """
    Convert shifted lognormal vol to normal (Bachelier) vol.

    Args:
        shifted_lognormal_vol: Shifted lognormal implied vol.
        F: Forward rate.
        K: Strike.
        T: Time to expiry.
        shift: Displacement.

    Returns:
        Normal (Bachelier) implied volatility.
    """
    F_shifted = F + shift
    K_shifted = K + shift

    if F_shifted <= 0 or K_shifted <= 0:
        raise ValueError("Shifted values must be positive for conversion")

    # Geometric mean of shifted values
    FK_shifted = np.sqrt(F_shifted * K_shifted)

    # Approximate conversion (exact for ATM, approximate otherwise)
    return shifted_lognormal_vol * FK_shifted


def normal_to_shifted_vol(
    normal_vol: float,
    F: float,
    K: float,
    T: float,
    shift: float,
) -> float:
    """
    Convert normal (Bachelier) vol to shifted lognormal vol.

    Args:
        normal_vol: Normal implied vol.
        F: Forward rate.
        K: Strike.
        T: Time to expiry.
        shift: Displacement.

    Returns:
        Shifted lognormal implied volatility.
    """
    F_shifted = F + shift
    K_shifted = K + shift

    if F_shifted <= 0 or K_shifted <= 0:
        raise ValueError("Shifted values must be positive for conversion")

    FK_shifted = np.sqrt(F_shifted * K_shifted)

    if FK_shifted < 1e-10:
        return normal_vol

    return normal_vol / FK_shifted


# =============================================================================
# Calibration
# =============================================================================


def calibrate_sabr(
    forward: float,
    strikes: np.ndarray,
    market_vols: np.ndarray,
    time_to_expiry: float,
    beta: float = 0.5,
    initial_guess: Optional[Tuple[float, float, float]] = None,
    vol_type: str = "lognormal",
) -> SABRParams:
    """
    Calibrate SABR parameters to market smile.

    Args:
        forward: Forward price
        strikes: Array of strike prices
        market_vols: Array of market implied volatilities
        time_to_expiry: Time to expiry in years
        beta: Fixed CEV exponent (default 0.5)
        initial_guess: Optional (alpha, rho, nu) starting point
        vol_type: "lognormal" or "normal"

    Returns:
        Calibrated SABRParams
    """
    if initial_guess is None:
        # ATM vol as alpha guess, zero rho, 0.3 nu
        atm_idx = np.argmin(np.abs(strikes - forward))
        alpha_guess = market_vols[atm_idx]
        if vol_type == "normal":
            alpha_guess = alpha_guess * forward**beta
        initial_guess = (alpha_guess, 0.0, 0.3)

    def objective(params):
        alpha, rho, nu = params
        # Bounds enforcement
        alpha = max(alpha, 1e-8)
        rho = np.clip(rho, -0.9999, 0.9999)
        nu = max(nu, 1e-8)

        errors = []
        for k, mv in zip(strikes, market_vols):
            if vol_type == "lognormal":
                model_vol = sabr_implied_vol(forward, k, time_to_expiry, alpha, beta, rho, nu)
            else:
                model_vol = sabr_normal_vol(forward, k, time_to_expiry, alpha, beta, rho, nu)
            errors.append((model_vol - mv)**2)

        return sum(errors)

    result = optimize.minimize(
        objective,
        initial_guess,
        method='L-BFGS-B',
        bounds=[(1e-8, None), (-0.9999, 0.9999), (1e-8, None)],
    )

    alpha, rho, nu = result.x
    return SABRParams(alpha=alpha, beta=beta, rho=rho, nu=nu)


__all__ = [
    # Parameters
    "SABRParams",
    "ShiftedSABRParams",
    # Core SABR
    "sabr_implied_vol",
    "sabr_atm_vol",
    "sabr_smile",
    "sabr_normal_vol",
    # Shifted SABR
    "shifted_sabr_implied_vol",
    "shifted_sabr_atm_vol",
    "shifted_sabr_smile",
    "compute_minimum_shift",
    # Conversion
    "shifted_to_normal_vol",
    "normal_to_shifted_vol",
    # Calibration
    "calibrate_sabr",
]
