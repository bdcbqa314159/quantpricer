"""
PINN Solver for Option Pricing
==============================

High-level interface for pricing options using physics-informed neural networks.

Uses normalized coordinates for stable training:
- x_norm in [-1, 1] mapped from log-price domain
- t in [0, 1] where t=0 is now, t=1 is maturity
- V_norm = V / scale where scale ≈ max(S_max - K, K)
"""

from dataclasses import dataclass, field
from typing import Optional, Sequence, Tuple
import numpy as np
import jax
import jax.numpy as jnp
from jax import random

from quantpricer.numerics.pde.pinn.network import (
    Params,
    init_network_params,
    mlp_forward,
    MLP,
)
from quantpricer.numerics.pde.pinn.trainer import (
    PINNTrainer,
    TrainingConfig,
    TrainingResult,
)


@dataclass
class PINNResult:
    """
    Result from PINN option pricing.

    Attributes:
        price: Option price at spot
        delta: Delta (dV/dS)
        gamma: Gamma (d²V/dS²)
        training_result: Full training result (if available)
        n_epochs: Number of training epochs
        final_loss: Final training loss
    """

    price: float
    delta: Optional[float] = None
    gamma: Optional[float] = None
    training_result: Optional[TrainingResult] = None
    n_epochs: int = 0
    final_loss: float = 0.0

    @property
    def npv(self) -> float:
        """Alias for price."""
        return self.price


@dataclass
class PINNSolver:
    """
    PINN-based solver for option pricing.

    Trains a neural network to satisfy the Black-Scholes PDE,
    then evaluates it at the desired spot price.

    Example:
        >>> from quantpricer.numerics.pde.pinn import PINNSolver
        >>> solver = PINNSolver(hidden_layers=[64, 64], n_epochs=5000)
        >>> result = solver.price_european(
        ...     spot=100, strike=100, maturity=1.0,
        ...     volatility=0.2, rate=0.05, is_call=True,
        ... )
        >>> print(f"Price: {result.price:.4f}")

    Note:
        PINN training can be slow and results may vary.
        For production use, consider the other PDE methods.
        PINN excels at high-dimensional problems and inverse problems.
    """

    hidden_layers: Sequence[int] = (64, 64)
    n_epochs: int = 10000
    learning_rate: float = 1e-3
    n_stdev: float = 4.0  # Domain size in standard deviations
    activation: str = "tanh"
    seed: int = 42
    lambda_pde: float = 1.0
    lambda_bc: float = 20.0
    lambda_ic: float = 50.0  # Terminal condition is critical
    verbose: bool = False

    def __post_init__(self):
        """Validate parameters."""
        if self.n_epochs < 100:
            raise ValueError("n_epochs should be at least 100 for PINN")
        if not self.hidden_layers:
            raise ValueError("hidden_layers cannot be empty")

    def _get_activation(self):
        """Get activation function."""
        if self.activation == "tanh":
            return jax.nn.tanh
        elif self.activation == "relu":
            return jax.nn.relu
        elif self.activation == "sigmoid":
            return jax.nn.sigmoid
        elif self.activation == "swish":
            return jax.nn.swish
        else:
            raise ValueError(f"Unknown activation: {self.activation}")

    def price_european(
        self,
        spot: float,
        strike: float,
        maturity: float,
        volatility: float,
        rate: float,
        dividend: float = 0.0,
        is_call: bool = True,
    ) -> PINNResult:
        """
        Price European option using PINN.

        Args:
            spot: Current spot price
            strike: Strike price
            maturity: Time to maturity (years)
            volatility: Volatility (annualized)
            rate: Risk-free rate
            dividend: Dividend yield
            is_call: True for call, False for put

        Returns:
            PINNResult with price and Greeks.
        """
        sigma = volatility
        r = rate
        q = dividend
        T = maturity

        # Domain setup in log-space
        x_spot = np.log(spot)
        sigma_sqrt_T = sigma * np.sqrt(T)
        x_min = x_spot - self.n_stdev * sigma_sqrt_T
        x_max = x_spot + self.n_stdev * sigma_sqrt_T

        # Scaling factor - approximate maximum option value
        S_max = np.exp(x_max)
        if is_call:
            scale = max(S_max - strike, strike)
        else:
            scale = max(strike - np.exp(x_min), strike)
        scale = max(scale, strike * 0.5)  # Ensure minimum scale

        # Network architecture: [2, hidden..., 1]
        layer_sizes = [2] + list(self.hidden_layers) + [1]

        # Initialize network
        key = random.PRNGKey(self.seed)
        params = init_network_params(key, layer_sizes)

        # Training configuration
        config = TrainingConfig(
            n_epochs=self.n_epochs,
            learning_rate=self.learning_rate,
            lambda_pde=self.lambda_pde,
            lambda_bc=self.lambda_bc,
            lambda_ic=self.lambda_ic,
            seed=self.seed,
            print_every=self.n_epochs // 5 if self.verbose else self.n_epochs + 1,
        )

        # Train PINN
        trainer = PINNTrainer(config)
        activation = self._get_activation()

        training_result = trainer.train(
            params,
            r,
            q,
            sigma,
            T,
            strike,
            x_min,
            x_max,
            scale,
            is_call,
            activation,
            verbose=self.verbose,
        )

        trained_params = training_result.final_params

        # Convert spot to normalized coordinate
        x_spot_norm = 2.0 * (x_spot - x_min) / (x_max - x_min) - 1.0

        # Evaluate at spot (t=0 in our formulation)
        x_eval = jnp.array([[x_spot_norm, 0.0]])
        V_norm = float(mlp_forward(trained_params, x_eval, activation)[0, 0])
        price = V_norm * scale

        # Compute Greeks using automatic differentiation
        delta, gamma = self._compute_greeks(
            trained_params, x_spot_norm, x_min, x_max, spot, scale, activation
        )

        return PINNResult(
            price=max(price, 0.0),
            delta=delta,
            gamma=gamma,
            training_result=training_result,
            n_epochs=self.n_epochs,
            final_loss=training_result.final_loss,
        )

    def _compute_greeks(
        self,
        params: Params,
        x_spot_norm: float,
        x_min: float,
        x_max: float,
        spot: float,
        scale: float,
        activation,
    ) -> Tuple[Optional[float], Optional[float]]:
        """
        Compute Greeks using automatic differentiation.

        V = scale * V_norm(x_norm(x), t)
        where x_norm = 2*(x - x_min)/(x_max - x_min) - 1
        and x = ln(S)

        Delta = dV/dS = (scale / S) * dV_norm/dx_norm * dx_norm/dx
              = (scale / S) * dV_norm/dx_norm * 2/(x_max - x_min)

        Gamma = d²V/dS² = (1/S²)(d²V/dx² - dV/dx)
              = (scale / S²) * [(2/(x_max-x_min))² * d²V_norm/dx_norm² - 2/(x_max-x_min) * dV_norm/dx_norm]
        """
        dx_norm_dx = 2.0 / (x_max - x_min)

        # Define V_norm as function of x_norm at t=0
        def V_norm(x_n):
            inputs = jnp.array([[x_n, 0.0]])
            return mlp_forward(params, inputs, activation)[0, 0]

        # Compute derivatives wrt x_norm
        dV_norm_dx_norm = float(jax.grad(V_norm)(x_spot_norm))
        d2V_norm_dx_norm2 = float(jax.grad(jax.grad(V_norm))(x_spot_norm))

        # Convert to x-space derivatives
        dV_dx = scale * dV_norm_dx_norm * dx_norm_dx
        d2V_dx2 = scale * d2V_norm_dx_norm2 * dx_norm_dx**2

        # Convert to S-space (V as function of S through x = ln(S))
        # dV/dS = (1/S) dV/dx
        # d²V/dS² = (1/S²)(d²V/dx² - dV/dx)
        # Guard against division by zero for spot near zero
        if spot < 1e-10:
            delta = 0.0
            gamma = 0.0
        else:
            delta = dV_dx / spot
            gamma = (d2V_dx2 - dV_dx) / spot**2

        return delta, gamma

    def price_american(
        self,
        spot: float,
        strike: float,
        maturity: float,
        volatility: float,
        rate: float,
        dividend: float = 0.0,
        is_call: bool = True,
    ) -> PINNResult:
        """
        Price American option using PINN.

        Note: American options with PINNs require special treatment
        (variational inequalities). This implementation uses a penalty
        method approximation.

        For now, this returns the European price as a lower bound.
        Full American PINN implementation is a research topic.
        """
        # For American calls without dividends, equal to European
        if is_call and dividend == 0:
            return self.price_european(
                spot, strike, maturity, volatility, rate, dividend, is_call
            )

        # For American puts/calls with dividends, use European as approximation
        # (True American PINN would require penalty/variational approach)
        result = self.price_european(
            spot, strike, maturity, volatility, rate, dividend, is_call
        )

        # American options are worth at least intrinsic value
        if is_call:
            intrinsic = max(spot - strike, 0)
        else:
            intrinsic = max(strike - spot, 0)

        # Ensure price >= intrinsic (rough American approximation)
        if result.price < intrinsic:
            result = PINNResult(
                price=intrinsic,
                delta=result.delta,
                gamma=result.gamma,
                training_result=result.training_result,
                n_epochs=result.n_epochs,
                final_loss=result.final_loss,
            )

        return result


def get_default_pinn_solver(
    hidden_layers: Sequence[int] = (64, 64),
    n_epochs: int = 10000,
) -> PINNSolver:
    """Get default PINN solver with tuned hyperparameters."""
    return PINNSolver(hidden_layers=hidden_layers, n_epochs=n_epochs)
