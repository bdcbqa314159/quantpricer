"""
Physics-Informed Neural Networks (PINNs) for Option Pricing
===========================================================

Deep learning approach to solving PDEs by encoding physics in the loss function.

This module provides:

**Networks**:
- MLP: Multi-layer perceptron with configurable architecture
- create_network: Factory for network initialization

**Loss Functions**:
- black_scholes_residual: PDE residual for Black-Scholes equation
- boundary_loss: Boundary condition loss
- terminal_loss: Terminal condition (payoff) loss
- total_pinn_loss: Combined PINN loss

**Training**:
- PINNTrainer: Training loop with Adam optimizer
- train_pinn: High-level training function

**Solvers**:
- PINNSolver: PINN-based option pricer
- PINNResult: Result container

The PINN approach:

1. Define neural network V_θ(x, t) approximating option value
2. ``Loss = λ_pde * |PDE residual|² + λ_bc * |BC error|² + λ_ic * |IC error|²``
3. Train using gradient descent to minimize loss
4. Evaluate trained network at desired (S, t) points

Advantages:
- Mesh-free: No spatial/temporal discretization
- Scalable to high dimensions
- Can solve inverse problems (calibration)
- Transfer learning possible

Requirements:
- JAX (for automatic differentiation)

Example:
    >>> from quantpricer.numerics.pde.pinn import PINNSolver
    >>> solver = PINNSolver(hidden_layers=[32, 32], n_epochs=5000)
    >>> result = solver.price_european(
    ...     spot=100, strike=100, maturity=1.0,
    ...     volatility=0.2, rate=0.05, is_call=True,
    ... )
    >>> print(f"Price: {result.price:.4f}")

References:
    Raissi, M., Perdikaris, P., and Karniadakis, G.E. (2019)
    "Physics-informed neural networks: A deep learning framework for
    solving forward and inverse problems involving nonlinear PDEs"
    Journal of Computational Physics, 378, 686-707.
"""

try:
    import jax
    JAX_AVAILABLE = True
except ImportError:
    JAX_AVAILABLE = False

if JAX_AVAILABLE:
    from quantpricer.numerics.pde.pinn.network import (
        MLP,
        create_network,
        init_network_params,
    )
    from quantpricer.numerics.pde.pinn.loss import (
        black_scholes_residual,
        boundary_loss,
        terminal_loss,
        total_pinn_loss,
    )
    from quantpricer.numerics.pde.pinn.trainer import (
        PINNTrainer,
        train_pinn,
    )
    from quantpricer.numerics.pde.pinn.pinn_solver import (
        PINNSolver,
        PINNResult,
        get_default_pinn_solver,
    )

    __all__ = [
        # Network
        "MLP",
        "create_network",
        "init_network_params",
        # Loss functions
        "black_scholes_residual",
        "boundary_loss",
        "terminal_loss",
        "total_pinn_loss",
        # Training
        "PINNTrainer",
        "train_pinn",
        # Solver
        "PINNSolver",
        "PINNResult",
        "get_default_pinn_solver",
        # Flag
        "JAX_AVAILABLE",
    ]
else:
    __all__ = ["JAX_AVAILABLE"]

    def _jax_not_available(*args, **kwargs):
        raise ImportError(
            "JAX is required for PINN functionality. "
            "Install with: pip install jax jaxlib"
        )

    # Provide stubs that raise ImportError
    MLP = _jax_not_available
    create_network = _jax_not_available
    PINNSolver = _jax_not_available
    PINNResult = _jax_not_available
