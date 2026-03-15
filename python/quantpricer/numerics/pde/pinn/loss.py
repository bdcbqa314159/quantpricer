"""
PINN Loss Functions
===================

Loss functions for training physics-informed neural networks.

The total PINN loss consists of:
1. PDE residual loss: How well the network satisfies the PDE
2. Boundary condition loss: How well BCs are satisfied
3. Terminal condition loss: How well the payoff is matched at t=T

For Black-Scholes in log-space (x = ln(S)):
    ∂V/∂t + μ ∂V/∂x + D ∂²V/∂x² - rV = 0

where μ = r - q - σ²/2, D = σ²/2

This implementation uses normalized coordinates:
- x_norm in [-1, 1] mapped from [x_min, x_max]
- t in [0, 1] where t=0 is now, t=1 is maturity
- V_norm = V / scale_factor (scaled output)
"""

from typing import Callable, Tuple
import jax
import jax.numpy as jnp
from functools import partial

from quantpricer.numerics.pde.pinn.network import Params, mlp_forward


def black_scholes_residual(
    params: Params,
    x_norm: jnp.ndarray,
    t: jnp.ndarray,
    r: float,
    q: float,
    sigma: float,
    x_min: float,
    x_max: float,
    scale: float,
    activation: Callable = jax.nn.tanh,
) -> jnp.ndarray:
    """
    Compute Black-Scholes PDE residual with normalized inputs.

    PDE: ∂V/∂t + μ ∂V/∂x + D ∂²V/∂x² - rV = 0

    With normalization x_norm = 2*(x - x_min)/(x_max - x_min) - 1
    and V = scale * V_norm, the PDE becomes:

    scale * ∂V_norm/∂t + μ * (2/(x_max-x_min)) * scale * ∂V_norm/∂x_norm
        + D * (2/(x_max-x_min))² * scale * ∂²V_norm/∂x_norm² - r * scale * V_norm = 0

    Divide by scale:
    ∂V_norm/∂t + μ' * ∂V_norm/∂x_norm + D' * ∂²V_norm/∂x_norm² - r * V_norm = 0

    where μ' = μ * 2/(x_max-x_min), D' = D * (2/(x_max-x_min))²

    Args:
        params: Network parameters
        x_norm: Normalized log-price points in [-1, 1]
        t: Time points in [0, 1]
        r, q, sigma: Black-Scholes parameters
        x_min, x_max: Domain boundaries in log-space
        scale: Output scaling factor
        activation: Network activation function

    Returns:
        PDE residual at each point
    """
    mu = r - q - 0.5 * sigma**2
    D = 0.5 * sigma**2

    # Scaling factors for derivatives
    # Guard against x_max == x_min
    x_range = x_max - x_min
    if x_range < 1e-14:
        x_range = 1e-14  # Prevent division by zero
    dx_factor = 2.0 / x_range  # dx_norm/dx
    mu_scaled = mu * dx_factor
    D_scaled = D * dx_factor**2

    # Define V_norm as function of (x_norm, t) for differentiation
    def V_norm(x_n, t_val):
        inputs = jnp.array([[x_n, t_val]])
        return mlp_forward(params, inputs, activation)[0, 0]

    # Vectorized derivatives using vmap
    # ∂V_norm/∂t
    dV_dt = jax.vmap(jax.grad(V_norm, argnums=1))(x_norm, t)

    # ∂V_norm/∂x_norm
    dV_dx = jax.vmap(jax.grad(V_norm, argnums=0))(x_norm, t)

    # ∂²V_norm/∂x_norm²
    d2V_dx2 = jax.vmap(jax.grad(jax.grad(V_norm, argnums=0), argnums=0))(x_norm, t)

    # V_norm values
    V_vals = jax.vmap(V_norm)(x_norm, t)

    # PDE residual (already scale-invariant after division by scale)
    residual = dV_dt + mu_scaled * dV_dx + D_scaled * d2V_dx2 - r * V_vals

    return residual


def terminal_loss(
    params: Params,
    x_norm: jnp.ndarray,
    x_min: float,
    x_max: float,
    strike: float,
    scale: float,
    is_call: bool,
    activation: Callable = jax.nn.tanh,
) -> jnp.ndarray:
    """
    Compute terminal condition loss (payoff at t=T).

    Args:
        params: Network parameters
        x_norm: Normalized log-price points at t=1
        x_min, x_max: Domain boundaries
        strike: Strike price
        scale: Output scaling factor
        is_call: True for call, False for put
        activation: Network activation function

    Returns:
        MSE of (V_norm(x, 1) - payoff/scale)²
    """
    # Terminal time (t=1 in normalized time)
    t = jnp.ones_like(x_norm)

    # Network prediction at terminal time
    inputs = jnp.stack([x_norm, t], axis=-1)
    V_norm_pred = mlp_forward(params, inputs, activation).squeeze(-1)

    # Convert normalized x back to original x, then to S
    x = x_min + (x_norm + 1) * (x_max - x_min) / 2
    S = jnp.exp(x)

    # True payoff, normalized
    if is_call:
        payoff = jnp.maximum(S - strike, 0.0)
    else:
        payoff = jnp.maximum(strike - S, 0.0)

    payoff_norm = payoff / scale

    # MSE loss
    return jnp.mean((V_norm_pred - payoff_norm) ** 2)


def boundary_loss(
    params: Params,
    t: jnp.ndarray,
    x_min: float,
    x_max: float,
    strike: float,
    r: float,
    q: float,
    T: float,
    scale: float,
    is_call: bool,
    activation: Callable = jax.nn.tanh,
) -> jnp.ndarray:
    """
    Compute boundary condition loss with normalized coordinates.

    For call options:
    - V(S_min, t) ≈ 0
    - V(S_max, t) ≈ S_max * e^{-q(T-t)} - K * e^{-r(T-t)}

    For put options:
    - V(S_min, t) ≈ K * e^{-r(T-t)} - S_min * e^{-q(T-t)}
    - V(S_max, t) ≈ 0

    Args:
        params: Network parameters
        t: Time points (normalized to [0, 1])
        x_min: Lower boundary in log-space
        x_max: Upper boundary in log-space
        strike: Strike price
        r, q: Risk-free rate, dividend yield
        T: Maturity (for discounting)
        scale: Output scaling factor
        is_call: True for call, False for put
        activation: Network activation function

    Returns:
        MSE of boundary condition violations
    """
    n_points = len(t)
    # Clamp exponents to prevent overflow (exp(700) ≈ 1e304)
    S_min = jnp.exp(jnp.clip(x_min, -700.0, 700.0))
    S_max = jnp.exp(jnp.clip(x_max, -700.0, 700.0))

    # Time to maturity (t is normalized, so tau = T * (1 - t))
    tau = T * (1 - t)

    # Left boundary (x_norm = -1)
    x_left = jnp.full(n_points, -1.0)
    inputs_left = jnp.stack([x_left, t], axis=-1)
    V_norm_left = mlp_forward(params, inputs_left, activation).squeeze(-1)

    # Right boundary (x_norm = +1)
    x_right = jnp.full(n_points, 1.0)
    inputs_right = jnp.stack([x_right, t], axis=-1)
    V_norm_right = mlp_forward(params, inputs_right, activation).squeeze(-1)

    if is_call:
        # Call: V(S_min) = 0, V(S_max) = S_max*e^{-q*tau} - K*e^{-r*tau}
        bc_left_true = jnp.zeros(n_points)
        bc_right_true = jnp.maximum(
            S_max * jnp.exp(-q * tau) - strike * jnp.exp(-r * tau), 0.0
        )
    else:
        # Put: V(S_min) = K*e^{-r*tau} - S_min*e^{-q*tau}, V(S_max) = 0
        bc_left_true = jnp.maximum(
            strike * jnp.exp(-r * tau) - S_min * jnp.exp(-q * tau), 0.0
        )
        bc_right_true = jnp.zeros(n_points)

    # Normalize boundary values (guard against scale = 0)
    safe_scale = jnp.maximum(scale, 1e-10)
    bc_left_norm = bc_left_true / safe_scale
    bc_right_norm = bc_right_true / safe_scale

    loss_left = jnp.mean((V_norm_left - bc_left_norm) ** 2)
    loss_right = jnp.mean((V_norm_right - bc_right_norm) ** 2)

    return loss_left + loss_right


def total_pinn_loss(
    params: Params,
    x_pde: jnp.ndarray,
    t_pde: jnp.ndarray,
    x_terminal: jnp.ndarray,
    t_boundary: jnp.ndarray,
    r: float,
    q: float,
    sigma: float,
    T: float,
    strike: float,
    x_min: float,
    x_max: float,
    scale: float,
    is_call: bool,
    lambda_pde: float = 1.0,
    lambda_bc: float = 1.0,
    lambda_ic: float = 1.0,
    activation: Callable = jax.nn.tanh,
) -> Tuple[jnp.ndarray, dict]:
    """
    Compute total PINN loss with normalized coordinates.

    Total loss = λ_pde * L_pde + λ_bc * L_bc + λ_ic * L_ic

    All spatial inputs (x_pde, x_terminal) should be normalized to [-1, 1].

    Args:
        params: Network parameters
        x_pde: Normalized log-price points for PDE residual
        t_pde: Time points for PDE residual
        x_terminal: Normalized log-price points for terminal condition
        t_boundary: Time points for boundary conditions
        r, q, sigma: Model parameters
        T: Maturity
        strike: Strike price
        x_min, x_max: Domain boundaries (in original log-space)
        scale: Output scaling factor
        is_call: True for call, False for put
        lambda_pde, lambda_bc, lambda_ic: Loss weights
        activation: Network activation function

    Returns:
        (total_loss, loss_dict) where loss_dict contains individual losses
    """
    # PDE residual loss
    residual = black_scholes_residual(
        params, x_pde, t_pde, r, q, sigma, x_min, x_max, scale, activation
    )
    loss_pde = jnp.mean(residual**2)

    # Terminal condition loss
    loss_ic = terminal_loss(
        params, x_terminal, x_min, x_max, strike, scale, is_call, activation
    )

    # Boundary condition loss
    loss_bc = boundary_loss(
        params, t_boundary, x_min, x_max, strike, r, q, T, scale, is_call, activation
    )

    # Total loss
    total = lambda_pde * loss_pde + lambda_bc * loss_bc + lambda_ic * loss_ic

    loss_dict = {
        "total": total,
        "pde": loss_pde,
        "bc": loss_bc,
        "ic": loss_ic,
    }

    return total, loss_dict
