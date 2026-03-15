"""
Commodity Curve Models Module.

Provides stochastic models for commodity forward curve dynamics:
- Schwartz one-factor model (mean-reverting spot)
- Schwartz two-factor model (spot + convenience yield)
- Gibson-Schwartz model
- Gabillon model

Key features:
- Forward curve generation
- Model calibration from market prices
- Simulation of curve evolution
- Option pricing with curve models

Example:
    >>> from quantpricer.curves.commodity import (
    ...     SchwartzOneFactorModel,
    ...     SchwartzTwoFactorModel,
    ... )
    >>>
    >>> # One-factor model
    >>> model = SchwartzOneFactorModel(
    ...     kappa=1.5,          # Mean reversion speed
    ...     sigma=0.35,         # Volatility
    ...     long_term_mean=70,  # Long-term price level
    ... )
    >>> forward_curve = model.forward_curve(spot=72, maturities=[0.25, 0.5, 1.0])

References:
    - Schwartz (1997) "The Stochastic Behavior of Commodity Prices"
    - Gibson & Schwartz (1990) "Stochastic Convenience Yield"
    - Schwartz & Smith (2000) "Short-Term Variations and Long-Term Dynamics"
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import date
from enum import Enum
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import optimize

from quantpricer.core.repr import ReprMixin
from quantpricer.curves.commodity.forward_curve import (
    CommodityForwardCurve,
    CurvePoint,
)


class CurveModelType(Enum):
    """Types of commodity curve models."""
    SCHWARTZ_ONE_FACTOR = "schwartz_1f"
    SCHWARTZ_TWO_FACTOR = "schwartz_2f"
    GIBSON_SCHWARTZ = "gibson_schwartz"
    GABILLON = "gabillon"
    BLACK = "black"                 # Geometric Brownian Motion


@dataclass(frozen=True, repr=False)
class ModelCalibrationResult(ReprMixin):
    """Result of model calibration."""
    _repr_fields_compact = ('model_type', 'rmse', 'converged')

    model_type: CurveModelType
    converged: bool = True

    # Fit quality
    rmse: float = 0.0               # Root mean squared error
    mae: float = 0.0                # Mean absolute error
    max_error: float = 0.0          # Maximum error

    # Calibrated parameters
    parameters: Dict[str, float] = field(default_factory=dict)

    # Model vs market comparison
    model_prices: Dict[float, float] = field(default_factory=dict)
    market_prices: Dict[float, float] = field(default_factory=dict)


class CommodityCurveModel(ABC):
    """
    Abstract base class for commodity curve models.

    All curve models must implement forward_curve() and forward_price().
    """

    @property
    @abstractmethod
    def model_type(self) -> CurveModelType:
        """Return the model type."""
        pass

    @abstractmethod
    def forward_price(self, spot: float, maturity: float) -> float:
        """
        Calculate forward price for a given maturity.

        Args:
            spot: Current spot price
            maturity: Time to maturity in years

        Returns:
            Forward price
        """
        pass

    @abstractmethod
    def forward_curve(
        self,
        spot: float,
        maturities: Sequence[float],
    ) -> Dict[float, float]:
        """
        Generate forward curve.

        Args:
            spot: Current spot price
            maturities: List of maturities in years

        Returns:
            Dict of maturity to forward price
        """
        pass

    def to_forward_curve(
        self,
        commodity: str,
        reference_date: date,
        spot: float,
        max_years: float = 5.0,
        num_points: int = 60,
    ) -> CommodityForwardCurve:
        """
        Convert model to CommodityForwardCurve.

        Args:
            commodity: Commodity symbol
            reference_date: Reference date
            spot: Current spot price
            max_years: Maximum curve length
            num_points: Number of curve points

        Returns:
            CommodityForwardCurve
        """
        from datetime import timedelta

        maturities = np.linspace(0.0, max_years, num_points)
        forward_prices = self.forward_curve(spot, maturities)

        points = []
        for t, price in forward_prices.items():
            expiry = reference_date + timedelta(days=int(t * 365))
            points.append(CurvePoint(
                time=t,
                price=price,
                expiry=expiry,
                is_interpolated=True,
            ))

        return CommodityForwardCurve(
            commodity=commodity,
            reference_date=reference_date,
            spot_price=spot,
            points=points,
        )


@dataclass(repr=False)
class SchwartzOneFactorModel(CommodityCurveModel, ReprMixin):
    """
    Schwartz (1997) One-Factor Model.

    Spot price follows mean-reverting process:
    dS = κ(μ - ln S)S dt + σS dW

    Forward price: F(t,T) = exp(e^(-κT) ln S + (1 - e^(-κT))μ* + A(T))

    where μ* = μ - λσ/κ - σ²/(4κ)
    and A(T) accounts for the convexity adjustment.

    Example:
        >>> model = SchwartzOneFactorModel(
        ...     kappa=1.5,
        ...     sigma=0.35,
        ...     long_term_mean=70,
        ... )
        >>> f = model.forward_price(spot=72, maturity=1.0)
    """
    _repr_fields_compact = ('kappa', 'sigma', 'long_term_mean')

    kappa: float = 1.0              # Mean reversion speed
    sigma: float = 0.30             # Volatility
    long_term_mean: float = 70.0    # Long-term equilibrium (log-space)
    risk_premium: float = 0.0       # Market price of risk λ
    interest_rate: float = 0.05    # Risk-free rate

    @property
    def model_type(self) -> CurveModelType:
        return CurveModelType.SCHWARTZ_ONE_FACTOR

    def forward_price(self, spot: float, maturity: float) -> float:
        """Calculate forward price using one-factor model."""
        if maturity <= 0:
            return spot

        # Validate spot is positive before taking log
        if spot <= 0:
            return 0.0

        # Validate kappa > 0 for mean reversion calculations
        if self.kappa <= 0:
            raise ValueError(f"kappa must be positive, got {self.kappa}")

        # Validate long_term_mean > 0 before taking log
        if self.long_term_mean <= 0:
            raise ValueError(f"long_term_mean must be positive, got {self.long_term_mean}")

        ln_S = np.log(spot)
        kappa = self.kappa
        sigma = self.sigma
        mu = np.log(self.long_term_mean)
        r = self.interest_rate

        # Risk-neutral long-term mean
        mu_star = mu - self.risk_premium * sigma / kappa - sigma**2 / (4 * kappa)

        # Mean reversion factor
        e_kT = np.exp(-kappa * maturity)

        # Expected log-price under risk-neutral measure
        E_ln_S = e_kT * ln_S + (1 - e_kT) * mu_star

        # Variance of log-price
        var_ln_S = (sigma**2 / (2 * kappa)) * (1 - np.exp(-2 * kappa * maturity))

        # Forward price (includes convexity adjustment)
        ln_F = E_ln_S + 0.5 * var_ln_S

        return np.exp(ln_F)

    def forward_curve(
        self,
        spot: float,
        maturities: Sequence[float],
    ) -> Dict[float, float]:
        """Generate forward curve."""
        return {t: self.forward_price(spot, t) for t in maturities}

    def implied_volatility(self, maturity: float) -> float:
        """
        Calculate implied (Black) volatility for a maturity.

        The time-varying volatility in the model maps to a
        term structure of implied vols.
        """
        if maturity <= 0:
            return self.sigma

        kappa = self.kappa
        sigma = self.sigma

        # Integrated variance
        var = (sigma**2 / (2 * kappa)) * (1 - np.exp(-2 * kappa * maturity))

        # Implied vol
        return np.sqrt(var / maturity)

    def simulate_spot(
        self,
        spot: float,
        dt: float,
        num_steps: int,
        num_paths: int = 1000,
        seed: Optional[int] = None,
    ) -> np.ndarray:
        """
        Simulate spot price paths.

        Args:
            spot: Initial spot price
            dt: Time step
            num_steps: Number of time steps
            num_paths: Number of simulation paths
            seed: Random seed

        Returns:
            Array of shape (num_paths, num_steps + 1)
        """
        if seed is not None:
            np.random.seed(seed)

        kappa = self.kappa
        sigma = self.sigma
        mu = np.log(self.long_term_mean)

        paths = np.zeros((num_paths, num_steps + 1))
        paths[:, 0] = np.log(spot)

        sqrt_dt = np.sqrt(dt)
        dW = np.random.standard_normal((num_paths, num_steps))

        for t in range(num_steps):
            ln_S = paths[:, t]
            d_ln_S = kappa * (mu - ln_S) * dt + sigma * sqrt_dt * dW[:, t]
            paths[:, t + 1] = ln_S + d_ln_S

        return np.exp(paths)


@dataclass(repr=False)
class SchwartzTwoFactorModel(CommodityCurveModel, ReprMixin):
    """
    Schwartz (1997) Two-Factor Model.

    Spot price and convenience yield follow joint process:
    d ln S = (μ - δ - σ_s²/2) dt + σ_s dW_s
    dδ = κ(α - δ) dt + σ_δ dW_δ

    where Corr(dW_s, dW_δ) = ρ

    Example:
        >>> model = SchwartzTwoFactorModel(
        ...     kappa=1.5,
        ...     sigma_spot=0.35,
        ...     sigma_cy=0.20,
        ...     correlation=-0.3,
        ...     long_term_cy=0.05,
        ... )
        >>> f = model.forward_price(spot=72, cy=0.08, maturity=1.0)
    """
    _repr_fields_compact = ('kappa', 'sigma_spot', 'sigma_cy', 'correlation')

    # Convenience yield dynamics
    kappa: float = 1.5              # Mean reversion speed of CY
    sigma_cy: float = 0.20          # Volatility of convenience yield
    long_term_cy: float = 0.05      # Long-term convenience yield α

    # Spot dynamics
    sigma_spot: float = 0.35        # Spot price volatility
    mu: float = 0.10                # Drift of log-spot

    # Correlation
    correlation: float = -0.3       # Correlation between spot and CY

    # Risk-free rate
    interest_rate: float = 0.05

    # Risk premia
    lambda_s: float = 0.0           # Spot risk premium
    lambda_cy: float = 0.0          # CY risk premium

    @property
    def model_type(self) -> CurveModelType:
        return CurveModelType.SCHWARTZ_TWO_FACTOR

    def forward_price(
        self,
        spot: float,
        maturity: float,
        convenience_yield: Optional[float] = None,
    ) -> float:
        """
        Calculate forward price.

        Args:
            spot: Current spot price
            maturity: Time to maturity
            convenience_yield: Current convenience yield (defaults to long-term)

        Returns:
            Forward price
        """
        if maturity <= 0:
            return spot

        cy = convenience_yield if convenience_yield is not None else self.long_term_cy

        kappa = self.kappa
        sigma_s = self.sigma_spot
        sigma_cy = self.sigma_cy
        rho = self.correlation
        alpha = self.long_term_cy
        r = self.interest_rate

        # Adjusted long-term CY (risk-neutral)
        alpha_star = alpha - self.lambda_cy * sigma_cy / kappa

        # Time factors
        e_kT = np.exp(-kappa * maturity)

        # A(T) coefficient from Schwartz (1997)
        A = (
            (r - alpha_star + 0.5 * sigma_cy**2 / kappa**2
             - sigma_s * sigma_cy * rho / kappa) * maturity
            + (1 - e_kT) * (alpha_star - cy) / kappa
            - sigma_cy**2 / (4 * kappa**3) * (1 - np.exp(-2 * kappa * maturity))
            + sigma_s * sigma_cy * rho / kappa**2 * (1 - e_kT)
            - sigma_cy**2 / (2 * kappa**2) * (1 - e_kT)
        )

        # B(T) coefficient
        B = (1 - e_kT) / kappa

        # Forward price
        ln_F = np.log(spot) + A - B * cy

        return np.exp(ln_F)

    def forward_curve(
        self,
        spot: float,
        maturities: Sequence[float],
        convenience_yield: Optional[float] = None,
    ) -> Dict[float, float]:
        """Generate forward curve."""
        return {
            t: self.forward_price(spot, t, convenience_yield)
            for t in maturities
        }


@dataclass(repr=False)
class GibsonSchwartzModel(CommodityCurveModel, ReprMixin):
    """
    Gibson & Schwartz (1990) Model.

    Similar to Schwartz two-factor but with specific parameterization.
    Often used for crude oil.

    dS/S = (r - δ) dt + σ_s dW_s
    dδ = κ(α - δ) dt + σ_δ dW_δ

    Example:
        >>> model = GibsonSchwartzModel(
        ...     kappa=2.0,
        ...     sigma_spot=0.30,
        ...     sigma_cy=0.25,
        ...     correlation=0.0,
        ... )
    """
    _repr_fields_compact = ('kappa', 'sigma_spot', 'sigma_cy')

    kappa: float = 2.0
    sigma_spot: float = 0.30
    sigma_cy: float = 0.25
    correlation: float = 0.0
    long_term_cy: float = 0.0
    interest_rate: float = 0.05

    @property
    def model_type(self) -> CurveModelType:
        return CurveModelType.GIBSON_SCHWARTZ

    def forward_price(
        self,
        spot: float,
        maturity: float,
        convenience_yield: Optional[float] = None,
    ) -> float:
        """Calculate forward price."""
        if maturity <= 0:
            return spot

        cy = convenience_yield if convenience_yield is not None else self.long_term_cy
        kappa = self.kappa
        r = self.interest_rate

        e_kT = np.exp(-kappa * maturity)

        # Gibson-Schwartz formula
        B = (1 - e_kT) / kappa

        # Expected CY integral
        int_cy = cy * B + self.long_term_cy * (maturity - B)

        ln_F = np.log(spot) + (r * maturity) - int_cy

        return np.exp(ln_F)

    def forward_curve(
        self,
        spot: float,
        maturities: Sequence[float],
        convenience_yield: Optional[float] = None,
    ) -> Dict[float, float]:
        """Generate forward curve."""
        return {
            t: self.forward_price(spot, t, convenience_yield)
            for t in maturities
        }


@dataclass(repr=False)
class BlackModel(CommodityCurveModel, ReprMixin):
    """
    Black (1976) Model - Geometric Brownian Motion.

    Forward follows: dF = σF dW

    Used when forward curve is given exogenously.

    Example:
        >>> model = BlackModel(sigma=0.30)
    """
    _repr_fields_compact = ('sigma', 'interest_rate')

    sigma: float = 0.30
    interest_rate: float = 0.05
    convenience_yield: float = 0.0  # Continuous convenience yield

    @property
    def model_type(self) -> CurveModelType:
        return CurveModelType.BLACK

    def forward_price(self, spot: float, maturity: float) -> float:
        """Forward = Spot × exp((r - cy) × T)."""
        return spot * np.exp((self.interest_rate - self.convenience_yield) * maturity)

    def forward_curve(
        self,
        spot: float,
        maturities: Sequence[float],
    ) -> Dict[float, float]:
        """Generate forward curve."""
        return {t: self.forward_price(spot, t) for t in maturities}


class ModelCalibrator:
    """
    Calibrator for commodity curve models.

    Calibrates model parameters to fit observed forward curve.

    Example:
        >>> calibrator = ModelCalibrator()
        >>> result = calibrator.calibrate_schwartz_1f(
        ...     spot=72,
        ...     forward_prices=market_forwards,
        ... )
        >>> print(result.parameters)
    """

    def calibrate_schwartz_1f(
        self,
        spot: float,
        forward_prices: Dict[float, float],
        initial_guess: Optional[Dict[str, float]] = None,
    ) -> Tuple[SchwartzOneFactorModel, ModelCalibrationResult]:
        """
        Calibrate Schwartz one-factor model.

        Args:
            spot: Current spot price
            forward_prices: Dict of maturity to forward price
            initial_guess: Initial parameter guess

        Returns:
            Tuple of (calibrated model, calibration result)
        """
        maturities = sorted(forward_prices.keys())
        market_prices = [forward_prices[t] for t in maturities]

        # Initial guess
        if initial_guess is None:
            initial_guess = {
                "kappa": 1.0,
                "sigma": 0.30,
                "long_term_mean": np.mean(market_prices),
            }

        x0 = [
            initial_guess["kappa"],
            initial_guess["sigma"],
            np.log(initial_guess["long_term_mean"]),
        ]

        def objective(params):
            kappa, sigma, ln_mu = params
            if kappa <= 0 or sigma <= 0:
                return 1e10

            model = SchwartzOneFactorModel(
                kappa=kappa,
                sigma=sigma,
                long_term_mean=np.exp(ln_mu),
            )

            model_prices = [model.forward_price(spot, t) for t in maturities]
            errors = [(m - p) / p for m, p in zip(model_prices, market_prices)]
            return np.sum(np.array(errors) ** 2)

        result = optimize.minimize(
            objective,
            x0,
            method='Nelder-Mead',
            options={'maxiter': 1000},
        )

        kappa, sigma, ln_mu = result.x
        model = SchwartzOneFactorModel(
            kappa=max(0.01, kappa),
            sigma=max(0.01, sigma),
            long_term_mean=np.exp(ln_mu),
        )

        # Calculate fit metrics
        model_prices_dict = model.forward_curve(spot, maturities)
        errors = [
            abs(model_prices_dict[t] - forward_prices[t])
            for t in maturities
        ]

        calib_result = ModelCalibrationResult(
            model_type=CurveModelType.SCHWARTZ_ONE_FACTOR,
            converged=result.success,
            rmse=np.sqrt(np.mean(np.array(errors) ** 2)),
            mae=np.mean(errors),
            max_error=max(errors),
            parameters={
                "kappa": model.kappa,
                "sigma": model.sigma,
                "long_term_mean": model.long_term_mean,
            },
            model_prices=model_prices_dict,
            market_prices=forward_prices,
        )

        return model, calib_result

    def calibrate_schwartz_2f(
        self,
        spot: float,
        forward_prices: Dict[float, float],
        initial_cy: float = 0.05,
        initial_guess: Optional[Dict[str, float]] = None,
    ) -> Tuple[SchwartzTwoFactorModel, ModelCalibrationResult]:
        """
        Calibrate Schwartz two-factor model.

        Args:
            spot: Current spot price
            forward_prices: Dict of maturity to forward price
            initial_cy: Initial convenience yield estimate
            initial_guess: Initial parameter guess

        Returns:
            Tuple of (calibrated model, calibration result)
        """
        maturities = sorted(forward_prices.keys())
        market_prices = [forward_prices[t] for t in maturities]

        if initial_guess is None:
            initial_guess = {
                "kappa": 1.5,
                "sigma_spot": 0.30,
                "sigma_cy": 0.20,
                "correlation": 0.0,
                "long_term_cy": 0.05,
            }

        x0 = [
            initial_guess["kappa"],
            initial_guess["sigma_spot"],
            initial_guess["sigma_cy"],
            initial_guess["correlation"],
            initial_guess["long_term_cy"],
        ]

        def objective(params):
            kappa, sigma_s, sigma_cy, rho, alpha = params
            if kappa <= 0 or sigma_s <= 0 or sigma_cy <= 0:
                return 1e10
            if abs(rho) >= 1:
                return 1e10

            model = SchwartzTwoFactorModel(
                kappa=kappa,
                sigma_spot=sigma_s,
                sigma_cy=sigma_cy,
                correlation=rho,
                long_term_cy=alpha,
            )

            model_prices = [
                model.forward_price(spot, t, initial_cy)
                for t in maturities
            ]
            errors = [(m - p) / p for m, p in zip(model_prices, market_prices)]
            return np.sum(np.array(errors) ** 2)

        result = optimize.minimize(
            objective,
            x0,
            method='Nelder-Mead',
            options={'maxiter': 2000},
        )

        kappa, sigma_s, sigma_cy, rho, alpha = result.x
        model = SchwartzTwoFactorModel(
            kappa=max(0.01, kappa),
            sigma_spot=max(0.01, sigma_s),
            sigma_cy=max(0.01, sigma_cy),
            correlation=max(-0.99, min(0.99, rho)),
            long_term_cy=alpha,
        )

        model_prices_dict = {
            t: model.forward_price(spot, t, initial_cy)
            for t in maturities
        }
        errors = [
            abs(model_prices_dict[t] - forward_prices[t])
            for t in maturities
        ]

        calib_result = ModelCalibrationResult(
            model_type=CurveModelType.SCHWARTZ_TWO_FACTOR,
            converged=result.success,
            rmse=np.sqrt(np.mean(np.array(errors) ** 2)),
            mae=np.mean(errors),
            max_error=max(errors),
            parameters={
                "kappa": model.kappa,
                "sigma_spot": model.sigma_spot,
                "sigma_cy": model.sigma_cy,
                "correlation": model.correlation,
                "long_term_cy": model.long_term_cy,
            },
            model_prices=model_prices_dict,
            market_prices=forward_prices,
        )

        return model, calib_result


def create_schwartz_model(
    model_type: str = "1f",
    **kwargs,
) -> CommodityCurveModel:
    """
    Factory function to create Schwartz model.

    Args:
        model_type: "1f" for one-factor, "2f" for two-factor
        **kwargs: Model parameters

    Returns:
        Configured Schwartz model
    """
    if model_type == "1f":
        return SchwartzOneFactorModel(**kwargs)
    elif model_type == "2f":
        return SchwartzTwoFactorModel(**kwargs)
    else:
        raise ValueError(f"Unknown model type: {model_type}")


# Default model parameters for common commodities
DEFAULT_CRUDE_OIL_PARAMS = {
    "kappa": 1.0,
    "sigma": 0.35,
    "long_term_mean": 70.0,
}

DEFAULT_NATURAL_GAS_PARAMS = {
    "kappa": 2.5,        # Higher mean reversion for gas
    "sigma": 0.50,       # Higher volatility
    "long_term_mean": 4.0,
}

DEFAULT_GOLD_PARAMS = {
    "kappa": 0.1,        # Low mean reversion (close to GBM)
    "sigma": 0.15,       # Lower volatility
    "long_term_mean": 2000.0,
}
