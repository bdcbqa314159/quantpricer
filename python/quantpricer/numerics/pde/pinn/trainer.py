"""
PINN Training
=============

Training loop for physics-informed neural networks using JAX.

Uses Adam optimizer with optional learning rate scheduling.
"""

from dataclasses import dataclass, field
from typing import Callable, Optional, Tuple, Dict, Any
import jax
import jax.numpy as jnp
from jax import random
import optax

from quantpricer.numerics.pde.pinn.network import Params, init_network_params
from quantpricer.numerics.pde.pinn.loss import total_pinn_loss


@dataclass
class TrainingConfig:
    """Configuration for PINN training."""

    n_epochs: int = 10000
    learning_rate: float = 1e-3
    batch_size_pde: int = 2000  # Collocation points for PDE
    batch_size_bc: int = 200  # Points for boundary conditions
    batch_size_ic: int = 500  # Points for initial/terminal condition (critical)
    lambda_pde: float = 1.0  # Weight for PDE loss
    lambda_bc: float = 20.0  # Weight for BC loss
    lambda_ic: float = 50.0  # Weight for IC loss (terminal condition is critical)
    lr_decay: bool = True  # Use learning rate decay
    print_every: int = 1000  # Print loss every N epochs
    seed: int = 42


@dataclass
class TrainingResult:
    """Result of PINN training."""

    final_params: Params
    loss_history: list
    final_loss: float
    n_epochs: int


def sample_collocation_points_normalized(
    key: random.PRNGKey,
    n_points: int,
    t_min: float = 0.0,
    t_max: float = 1.0,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """
    Sample random collocation points in normalized domain.

    Args:
        key: JAX random key
        n_points: Number of points to sample
        t_min, t_max: Domain in t (time)

    Returns:
        (x_norm, t) arrays of shape (n_points,)
        x_norm is in [-1, 1], t is in [t_min, t_max]
    """
    k1, k2 = random.split(key)
    # x_norm in [-1, 1]
    x_norm = random.uniform(k1, (n_points,), minval=-1.0, maxval=1.0)
    t = random.uniform(k2, (n_points,), minval=t_min, maxval=t_max)
    return x_norm, t


def sample_terminal_points_normalized(
    key: random.PRNGKey,
    n_points: int,
) -> jnp.ndarray:
    """Sample normalized x points at terminal time (t=1)."""
    return random.uniform(key, (n_points,), minval=-1.0, maxval=1.0)


def sample_boundary_points(
    key: random.PRNGKey,
    n_points: int,
    t_min: float = 0.0,
    t_max: float = 1.0,
) -> jnp.ndarray:
    """Sample time points for boundary conditions."""
    return random.uniform(key, (n_points,), minval=t_min, maxval=t_max)


class PINNTrainer:
    """
    Trainer for physics-informed neural networks.

    Uses JAX's JIT compilation for efficient training.

    Example:
        >>> trainer = PINNTrainer(config)
        >>> result = trainer.train(params, ...)
    """

    def __init__(self, config: Optional[TrainingConfig] = None):
        """
        Initialize trainer.

        Args:
            config: Training configuration
        """
        self.config = config or TrainingConfig()

    def train(
        self,
        params: Params,
        r: float,
        q: float,
        sigma: float,
        T: float,
        strike: float,
        x_min: float,
        x_max: float,
        scale: float,
        is_call: bool,
        activation: Callable = jax.nn.tanh,
        verbose: bool = True,
    ) -> TrainingResult:
        """
        Train the PINN with normalized coordinates.

        Args:
            params: Initial network parameters
            r, q, sigma: Black-Scholes parameters
            T: Maturity
            strike: Strike price
            x_min, x_max: Domain boundaries in log-space
            scale: Output scaling factor
            is_call: True for call, False for put
            activation: Network activation function
            verbose: Print training progress

        Returns:
            TrainingResult with trained parameters and loss history
        """
        cfg = self.config

        # Setup optimizer
        if cfg.lr_decay:
            schedule = optax.exponential_decay(
                init_value=cfg.learning_rate,
                transition_steps=cfg.n_epochs // 3,
                decay_rate=0.5,
            )
            optimizer = optax.adam(schedule)
        else:
            optimizer = optax.adam(cfg.learning_rate)

        opt_state = optimizer.init(params)

        # JIT-compiled loss function
        @jax.jit
        def loss_fn(params, x_pde, t_pde, x_terminal, t_boundary):
            total, _ = total_pinn_loss(
                params,
                x_pde,
                t_pde,
                x_terminal,
                t_boundary,
                r,
                q,
                sigma,
                T,
                strike,
                x_min,
                x_max,
                scale,
                is_call,
                cfg.lambda_pde,
                cfg.lambda_bc,
                cfg.lambda_ic,
                activation,
            )
            return total

        # JIT-compiled training step
        @jax.jit
        def train_step(params, opt_state, x_pde, t_pde, x_terminal, t_boundary):
            loss, grads = jax.value_and_grad(loss_fn)(
                params, x_pde, t_pde, x_terminal, t_boundary
            )
            updates, opt_state = optimizer.update(grads, opt_state, params)
            params = optax.apply_updates(params, updates)
            return params, opt_state, loss

        # Training loop
        key = random.PRNGKey(cfg.seed)
        loss_history = []

        for epoch in range(cfg.n_epochs):
            # Sample new collocation points each epoch (normalized)
            key, k1, k2, k3 = random.split(key, 4)

            x_pde, t_pde = sample_collocation_points_normalized(
                k1, cfg.batch_size_pde
            )
            x_terminal = sample_terminal_points_normalized(k2, cfg.batch_size_ic)
            t_boundary = sample_boundary_points(k3, cfg.batch_size_bc)

            # Training step
            params, opt_state, loss = train_step(
                params, opt_state, x_pde, t_pde, x_terminal, t_boundary
            )

            loss_val = float(loss)
            loss_history.append(loss_val)

            if verbose and (epoch + 1) % cfg.print_every == 0:
                print(f"Epoch {epoch + 1}/{cfg.n_epochs}, Loss: {loss_val:.6f}")

        return TrainingResult(
            final_params=params,
            loss_history=loss_history,
            final_loss=loss_history[-1],
            n_epochs=cfg.n_epochs,
        )


def train_pinn(
    layer_sizes: list,
    r: float,
    q: float,
    sigma: float,
    T: float,
    strike: float,
    x_min: float,
    x_max: float,
    scale: float,
    is_call: bool,
    n_epochs: int = 5000,
    learning_rate: float = 1e-3,
    seed: int = 42,
    verbose: bool = True,
) -> Tuple[Params, list]:
    """
    High-level function to train a PINN.

    Args:
        layer_sizes: Network architecture [input, hidden..., output]
        r, q, sigma: Black-Scholes parameters
        T: Maturity
        strike: Strike price
        x_min, x_max: Domain boundaries
        scale: Output scaling factor
        is_call: True for call, False for put
        n_epochs: Number of training epochs
        learning_rate: Initial learning rate
        seed: Random seed
        verbose: Print progress

    Returns:
        (trained_params, loss_history)
    """
    # Initialize network
    key = random.PRNGKey(seed)
    params = init_network_params(key, layer_sizes)

    # Configure training
    config = TrainingConfig(
        n_epochs=n_epochs,
        learning_rate=learning_rate,
        seed=seed,
    )

    # Train
    trainer = PINNTrainer(config)
    result = trainer.train(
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
        verbose=verbose,
    )

    return result.final_params, result.loss_history
