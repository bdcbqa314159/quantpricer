"""
Neural Network Architecture for PINNs
=====================================

Multi-layer perceptron (MLP) implementation using JAX.

The network takes (x, t) as input and outputs V(x, t), the option value.
We use a fully-connected feedforward network with tanh activations.
"""

from typing import Sequence, Tuple, Callable
import jax
import jax.numpy as jnp
from jax import random


# Type aliases
Params = list[Tuple[jnp.ndarray, jnp.ndarray]]  # List of (weight, bias) tuples


def init_layer_params(
    key: random.PRNGKey,
    n_in: int,
    n_out: int,
    scale: float = 1.0,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """
    Initialize weights and biases for a single layer.

    Uses Xavier/Glorot initialization for weights.

    Args:
        key: JAX random key
        n_in: Number of input features
        n_out: Number of output features
        scale: Scaling factor for initialization

    Returns:
        (weights, biases) tuple
    """
    k1, k2 = random.split(key)

    # Xavier initialization
    std = scale * jnp.sqrt(2.0 / (n_in + n_out))
    W = std * random.normal(k1, (n_in, n_out))
    b = jnp.zeros(n_out)

    return W, b


def init_network_params(
    key: random.PRNGKey,
    layer_sizes: Sequence[int],
) -> Params:
    """
    Initialize parameters for a multi-layer perceptron.

    Args:
        key: JAX random key
        layer_sizes: List of layer sizes [input, hidden1, ..., output]

    Returns:
        List of (weight, bias) tuples for each layer
    """
    keys = random.split(key, len(layer_sizes) - 1)
    params = []

    for i, (k, n_in, n_out) in enumerate(
        zip(keys, layer_sizes[:-1], layer_sizes[1:])
    ):
        # Use smaller initialization for output layer
        scale = 0.1 if i == len(layer_sizes) - 2 else 1.0
        params.append(init_layer_params(k, n_in, n_out, scale))

    return params


def mlp_forward(
    params: Params,
    x: jnp.ndarray,
    activation: Callable = jax.nn.tanh,
) -> jnp.ndarray:
    """
    Forward pass through MLP.

    Args:
        params: Network parameters [(W1, b1), (W2, b2), ...]
        x: Input array of shape (batch, input_dim)
        activation: Activation function (default: tanh)

    Returns:
        Output array of shape (batch, output_dim)
    """
    # Validate params is not empty
    if not params:
        raise ValueError("params cannot be empty - need at least one layer")

    # Ensure x is 2D
    if x.ndim == 1:
        x = x.reshape(1, -1)

    # Hidden layers with activation
    for W, b in params[:-1]:
        x = activation(jnp.dot(x, W) + b)

    # Output layer (no activation for regression)
    W, b = params[-1]
    return jnp.dot(x, W) + b


class MLP:
    """
    Multi-layer perceptron for PINN.

    Wraps the functional JAX implementation with a stateful interface.

    Example:
        >>> from quantpricer.numerics.pde.pinn import MLP
        >>> net = MLP(layer_sizes=[2, 32, 32, 1], seed=42)
        >>> x = jnp.array([[0.0, 0.5]])  # (x, t)
        >>> y = net(x)
    """

    def __init__(
        self,
        layer_sizes: Sequence[int],
        seed: int = 42,
        activation: str = "tanh",
    ):
        """
        Initialize MLP.

        Args:
            layer_sizes: [input_dim, hidden1, ..., output_dim]
            seed: Random seed for initialization
            activation: Activation function ('tanh', 'relu', 'sigmoid')
        """
        self.layer_sizes = list(layer_sizes)
        self.seed = seed

        # Initialize parameters
        key = random.PRNGKey(seed)
        self.params = init_network_params(key, layer_sizes)

        # Set activation
        if activation == "tanh":
            self.activation = jax.nn.tanh
        elif activation == "relu":
            self.activation = jax.nn.relu
        elif activation == "sigmoid":
            self.activation = jax.nn.sigmoid
        elif activation == "swish":
            self.activation = jax.nn.swish
        else:
            raise ValueError(f"Unknown activation: {activation}")

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        """Forward pass."""
        return mlp_forward(self.params, x, self.activation)

    def predict(self, x: jnp.ndarray) -> jnp.ndarray:
        """Alias for __call__."""
        return self(x)

    @property
    def n_params(self) -> int:
        """Total number of trainable parameters."""
        count = 0
        for W, b in self.params:
            count += W.size + b.size
        return count


def create_network(
    input_dim: int = 2,
    output_dim: int = 1,
    hidden_layers: Sequence[int] = (32, 32),
    seed: int = 42,
    activation: str = "tanh",
) -> MLP:
    """
    Factory function to create MLP network.

    Args:
        input_dim: Input dimension (default 2 for (x, t))
        output_dim: Output dimension (default 1 for V)
        hidden_layers: Tuple of hidden layer sizes
        seed: Random seed
        activation: Activation function

    Returns:
        Initialized MLP
    """
    layer_sizes = [input_dim] + list(hidden_layers) + [output_dim]
    return MLP(layer_sizes=layer_sizes, seed=seed, activation=activation)
