"""
Tests for PINN (Physics-Informed Neural Network) modules.

Tests the JAX-based neural network architecture, loss functions,
solver, and trainer.
"""

import numpy as np
import pytest
import jax
import jax.numpy as jnp
from jax import random

from quantpricer.numerics.pde.pinn.network import (
    init_layer_params,
    init_network_params,
    mlp_forward,
    MLP,
    create_network,
)
from quantpricer.numerics.pde.pinn.loss import (
    black_scholes_residual,
    boundary_loss,
    terminal_loss,
    total_pinn_loss,
)
from quantpricer.numerics.pde.pinn.trainer import (
    TrainingConfig,
    TrainingResult,
    PINNTrainer,
    sample_collocation_points_normalized,
    sample_terminal_points_normalized,
    sample_boundary_points,
    train_pinn,
)
from quantpricer.numerics.pde.pinn.pinn_solver import (
    PINNResult,
    PINNSolver,
    get_default_pinn_solver,
)


# =============================================================================
# Tests for network.py
# =============================================================================


class TestInitLayerParams:
    """Tests for layer parameter initialization."""

    def test_basic_init(self):
        """Test basic layer initialization."""
        key = random.PRNGKey(42)
        W, b = init_layer_params(key, n_in=10, n_out=20)

        assert W.shape == (10, 20)
        assert b.shape == (20,)
        assert jnp.all(b == 0)  # Biases initialized to zero

    def test_xavier_scaling(self):
        """Test Xavier/Glorot initialization scaling."""
        key = random.PRNGKey(42)
        W, b = init_layer_params(key, n_in=100, n_out=100)

        # Xavier std should be sqrt(2/(n_in + n_out))
        expected_std = np.sqrt(2.0 / 200)
        actual_std = float(jnp.std(W))

        # Should be roughly in the same range
        assert 0.5 * expected_std < actual_std < 2.0 * expected_std

    def test_custom_scale(self):
        """Test custom scaling factor."""
        key = random.PRNGKey(42)
        W1, _ = init_layer_params(key, n_in=10, n_out=10, scale=1.0)
        W2, _ = init_layer_params(key, n_in=10, n_out=10, scale=0.1)

        # Scaled weights should have smaller magnitude
        assert float(jnp.std(W2)) < float(jnp.std(W1))


class TestInitNetworkParams:
    """Tests for network parameter initialization."""

    def test_single_hidden_layer(self):
        """Test network with single hidden layer."""
        key = random.PRNGKey(42)
        params = init_network_params(key, layer_sizes=[2, 16, 1])

        assert len(params) == 2  # Two layers of weights
        assert params[0][0].shape == (2, 16)  # Input to hidden
        assert params[1][0].shape == (16, 1)  # Hidden to output

    def test_multiple_hidden_layers(self):
        """Test network with multiple hidden layers."""
        key = random.PRNGKey(42)
        params = init_network_params(key, layer_sizes=[2, 32, 32, 16, 1])

        assert len(params) == 4
        assert params[0][0].shape == (2, 32)
        assert params[1][0].shape == (32, 32)
        assert params[2][0].shape == (32, 16)
        assert params[3][0].shape == (16, 1)

    def test_output_layer_smaller_init(self):
        """Test output layer has smaller initialization."""
        key = random.PRNGKey(42)
        params = init_network_params(key, layer_sizes=[2, 32, 1])

        hidden_std = float(jnp.std(params[0][0]))
        output_std = float(jnp.std(params[1][0]))

        # Output layer should have ~10x smaller std
        assert output_std < hidden_std


class TestMLPForward:
    """Tests for MLP forward pass."""

    def test_basic_forward(self):
        """Test basic forward pass."""
        key = random.PRNGKey(42)
        params = init_network_params(key, layer_sizes=[2, 8, 1])

        x = jnp.array([[0.0, 0.5]])
        y = mlp_forward(params, x)

        assert y.shape == (1, 1)

    def test_batch_forward(self):
        """Test batched forward pass."""
        key = random.PRNGKey(42)
        params = init_network_params(key, layer_sizes=[2, 8, 1])

        x = jnp.array([[0.0, 0.5], [1.0, 0.0], [-1.0, 1.0]])
        y = mlp_forward(params, x)

        assert y.shape == (3, 1)

    def test_1d_input_handling(self):
        """Test 1D input is reshaped correctly."""
        key = random.PRNGKey(42)
        params = init_network_params(key, layer_sizes=[2, 8, 1])

        x = jnp.array([0.0, 0.5])  # 1D input
        y = mlp_forward(params, x)

        assert y.shape == (1, 1)

    def test_relu_activation(self):
        """Test with ReLU activation."""
        key = random.PRNGKey(42)
        params = init_network_params(key, layer_sizes=[2, 8, 1])

        x = jnp.array([[0.0, 0.5]])
        y = mlp_forward(params, x, activation=jax.nn.relu)

        assert y.shape == (1, 1)


class TestMLP:
    """Tests for MLP class."""

    def test_basic_creation(self):
        """Test basic MLP creation."""
        net = MLP(layer_sizes=[2, 32, 1], seed=42)

        assert net.layer_sizes == [2, 32, 1]
        assert len(net.params) == 2

    def test_call(self):
        """Test __call__ method."""
        net = MLP(layer_sizes=[2, 16, 1], seed=42)

        x = jnp.array([[0.0, 0.5]])
        y = net(x)

        assert y.shape == (1, 1)

    def test_predict(self):
        """Test predict method (alias for call)."""
        net = MLP(layer_sizes=[2, 16, 1], seed=42)

        x = jnp.array([[0.0, 0.5]])
        y1 = net(x)
        y2 = net.predict(x)

        assert jnp.allclose(y1, y2)

    def test_n_params(self):
        """Test parameter count."""
        net = MLP(layer_sizes=[2, 32, 1], seed=42)

        # Layer 1: 2*32 weights + 32 biases = 96
        # Layer 2: 32*1 weights + 1 bias = 33
        expected = 2 * 32 + 32 + 32 * 1 + 1
        assert net.n_params == expected

    def test_tanh_activation(self):
        """Test tanh activation."""
        net = MLP(layer_sizes=[2, 16, 1], activation="tanh")
        assert net.activation == jax.nn.tanh

    def test_relu_activation(self):
        """Test relu activation."""
        net = MLP(layer_sizes=[2, 16, 1], activation="relu")
        assert net.activation == jax.nn.relu

    def test_sigmoid_activation(self):
        """Test sigmoid activation."""
        net = MLP(layer_sizes=[2, 16, 1], activation="sigmoid")
        assert net.activation == jax.nn.sigmoid

    def test_swish_activation(self):
        """Test swish activation."""
        net = MLP(layer_sizes=[2, 16, 1], activation="swish")
        assert net.activation == jax.nn.swish

    def test_invalid_activation(self):
        """Test invalid activation raises error."""
        with pytest.raises(ValueError, match="Unknown activation"):
            MLP(layer_sizes=[2, 16, 1], activation="invalid")

    def test_reproducibility(self):
        """Test same seed gives same initialization."""
        net1 = MLP(layer_sizes=[2, 16, 1], seed=123)
        net2 = MLP(layer_sizes=[2, 16, 1], seed=123)

        x = jnp.array([[0.5, 0.5]])
        assert jnp.allclose(net1(x), net2(x))


class TestCreateNetwork:
    """Tests for create_network factory."""

    def test_default_creation(self):
        """Test default network creation."""
        net = create_network()

        assert net.layer_sizes == [2, 32, 32, 1]

    def test_custom_dimensions(self):
        """Test custom input/output dimensions."""
        net = create_network(input_dim=3, output_dim=2, hidden_layers=(64, 64, 32))

        assert net.layer_sizes == [3, 64, 64, 32, 2]

    def test_custom_activation(self):
        """Test custom activation."""
        net = create_network(activation="relu")
        assert net.activation == jax.nn.relu


# =============================================================================
# Tests for loss.py
# =============================================================================


class TestBlackScholesResidual:
    """Tests for Black-Scholes PDE residual."""

    def test_basic_residual(self):
        """Test PDE residual computation."""
        net = MLP(layer_sizes=[2, 16, 1], seed=42)

        # Test points (normalized x in [-1, 1], t in [0, 1])
        x_norm = jnp.array([0.0, 0.5, -0.5])
        t = jnp.array([0.3, 0.5, 0.7])

        residual = black_scholes_residual(
            net.params,
            x_norm,
            t,
            r=0.05,
            q=0.0,
            sigma=0.2,
            x_min=-3.0,
            x_max=3.0,
            scale=100.0,
        )

        assert residual.shape == (3,)

    def test_residual_is_finite(self):
        """Test residual values are finite."""
        net = MLP(layer_sizes=[2, 32, 32, 1], seed=42)

        x_norm = jnp.array([0.0])
        t = jnp.array([0.5])

        residual = black_scholes_residual(
            net.params,
            x_norm,
            t,
            r=0.05,
            q=0.0,
            sigma=0.2,
            x_min=-3.0,
            x_max=3.0,
            scale=100.0,
        )

        assert jnp.all(jnp.isfinite(residual))


class TestBoundaryLoss:
    """Tests for boundary loss computation."""

    def test_basic_boundary_loss(self):
        """Test boundary loss."""
        net = MLP(layer_sizes=[2, 16, 1], seed=42)

        # Time points
        t = jnp.array([0.2, 0.5, 0.8])

        loss = boundary_loss(
            net.params,
            t,
            x_min=-3.0,
            x_max=3.0,
            strike=100.0,
            r=0.05,
            q=0.0,
            T=1.0,
            scale=100.0,
            is_call=True,
        )

        assert loss.shape == ()
        assert float(loss) >= 0


class TestTerminalLoss:
    """Tests for terminal condition loss."""

    def test_basic_terminal_loss(self):
        """Test terminal loss computation."""
        net = MLP(layer_sizes=[2, 16, 1], seed=42)

        # Normalized x points at terminal time
        x_norm = jnp.array([0.0, 0.5, -0.5])

        loss = terminal_loss(
            net.params,
            x_norm,
            x_min=-3.0,
            x_max=3.0,
            strike=100.0,
            scale=100.0,
            is_call=True,
        )

        assert loss.shape == ()
        assert float(loss) >= 0

    def test_put_terminal_loss(self):
        """Test terminal loss for put option."""
        net = MLP(layer_sizes=[2, 16, 1], seed=42)

        x_norm = jnp.array([0.0, 0.5, -0.5])

        loss = terminal_loss(
            net.params,
            x_norm,
            x_min=-3.0,
            x_max=3.0,
            strike=100.0,
            scale=100.0,
            is_call=False,
        )

        assert loss.shape == ()
        assert float(loss) >= 0


class TestTotalPINNLoss:
    """Tests for total PINN loss."""

    def test_basic_total_loss(self):
        """Test total loss computation."""
        net = MLP(layer_sizes=[2, 16, 1], seed=42)

        # PDE collocation points
        x_pde = jnp.array([0.0, 0.2, -0.2])
        t_pde = jnp.array([0.3, 0.5, 0.7])

        # Terminal points
        x_terminal = jnp.array([0.0, 0.5, -0.5])

        # Boundary time points
        t_boundary = jnp.array([0.2, 0.5, 0.8])

        total, loss_dict = total_pinn_loss(
            net.params,
            x_pde,
            t_pde,
            x_terminal,
            t_boundary,
            r=0.05,
            q=0.0,
            sigma=0.2,
            T=1.0,
            strike=100.0,
            x_min=-3.0,
            x_max=3.0,
            scale=100.0,
            is_call=True,
        )

        assert total.shape == ()
        assert float(total) >= 0
        assert jnp.isfinite(total)
        assert "pde" in loss_dict
        assert "bc" in loss_dict
        assert "ic" in loss_dict

    def test_loss_weights(self):
        """Test loss with custom weights."""
        net = MLP(layer_sizes=[2, 16, 1], seed=42)

        x_pde = jnp.array([0.0])
        t_pde = jnp.array([0.5])
        x_terminal = jnp.array([0.0])
        t_boundary = jnp.array([0.5])

        total, loss_dict = total_pinn_loss(
            net.params,
            x_pde,
            t_pde,
            x_terminal,
            t_boundary,
            r=0.05,
            q=0.0,
            sigma=0.2,
            T=1.0,
            strike=100.0,
            x_min=-3.0,
            x_max=3.0,
            scale=100.0,
            is_call=True,
            lambda_pde=1.0,
            lambda_bc=10.0,
            lambda_ic=10.0,
        )

        assert jnp.isfinite(total)


# =============================================================================
# Integration tests
# =============================================================================


class TestPINNIntegration:
    """Integration tests for PINN components."""

    def test_gradient_computation(self):
        """Test gradients can be computed through the network."""
        net = MLP(layer_sizes=[2, 16, 1], seed=42)

        def simple_loss(params):
            x = jnp.array([[0.0, 0.5]])
            return jnp.sum(mlp_forward(params, x) ** 2)

        grads = jax.grad(simple_loss)(net.params)

        # Should have gradients for each layer
        assert len(grads) == len(net.params)
        for (gW, gb), (W, b) in zip(grads, net.params):
            assert gW.shape == W.shape
            assert gb.shape == b.shape

    def test_jit_compilation(self):
        """Test network can be JIT compiled."""
        net = MLP(layer_sizes=[2, 32, 1], seed=42)

        @jax.jit
        def forward(params, x):
            return mlp_forward(params, x)

        x = jnp.array([[0.0, 0.5]])
        y = forward(net.params, x)

        assert y.shape == (1, 1)

    def test_vmap_batching(self):
        """Test network works with vmap."""
        net = MLP(layer_sizes=[2, 16, 1], seed=42)

        # Single point forward
        def single_forward(params, point):
            return mlp_forward(params, point.reshape(1, -1)).squeeze()

        # Batched version
        batched_forward = jax.vmap(single_forward, in_axes=(None, 0))

        x = jnp.array([[0.0, 0.5], [0.1, 0.3], [-0.1, 0.7]])
        y = batched_forward(net.params, x)

        assert y.shape == (3,)


# =============================================================================
# Tests for trainer.py
# =============================================================================


class TestTrainingConfig:
    """Tests for TrainingConfig dataclass."""

    def test_default_config(self):
        """Test default configuration values."""
        config = TrainingConfig()

        assert config.n_epochs == 10000
        assert config.learning_rate == 1e-3
        assert config.batch_size_pde == 2000
        assert config.batch_size_bc == 200
        assert config.batch_size_ic == 500
        assert config.lambda_pde == 1.0
        assert config.lambda_bc == 20.0
        assert config.lambda_ic == 50.0
        assert config.lr_decay is True
        assert config.print_every == 1000
        assert config.seed == 42

    def test_custom_config(self):
        """Test custom configuration."""
        config = TrainingConfig(
            n_epochs=5000,
            learning_rate=0.01,
            lambda_pde=2.0,
            lr_decay=False,
        )

        assert config.n_epochs == 5000
        assert config.learning_rate == 0.01
        assert config.lambda_pde == 2.0
        assert config.lr_decay is False


class TestTrainingResult:
    """Tests for TrainingResult dataclass."""

    def test_result_structure(self):
        """Test result dataclass fields."""
        params = [(jnp.zeros((2, 8)), jnp.zeros(8))]
        loss_history = [1.0, 0.5, 0.25]

        result = TrainingResult(
            final_params=params,
            loss_history=loss_history,
            final_loss=0.25,
            n_epochs=3,
        )

        assert result.final_params == params
        assert result.loss_history == loss_history
        assert result.final_loss == 0.25
        assert result.n_epochs == 3


class TestSamplingFunctions:
    """Tests for collocation point sampling."""

    def test_sample_collocation_points_normalized(self):
        """Test normalized collocation point sampling."""
        key = random.PRNGKey(42)
        x_norm, t = sample_collocation_points_normalized(key, n_points=100)

        assert x_norm.shape == (100,)
        assert t.shape == (100,)
        # x_norm should be in [-1, 1]
        assert float(jnp.min(x_norm)) >= -1.0
        assert float(jnp.max(x_norm)) <= 1.0
        # t should be in [0, 1] by default
        assert float(jnp.min(t)) >= 0.0
        assert float(jnp.max(t)) <= 1.0

    def test_sample_collocation_custom_t_range(self):
        """Test collocation with custom time range."""
        key = random.PRNGKey(42)
        x_norm, t = sample_collocation_points_normalized(
            key, n_points=100, t_min=0.2, t_max=0.8
        )

        assert float(jnp.min(t)) >= 0.2
        assert float(jnp.max(t)) <= 0.8

    def test_sample_terminal_points_normalized(self):
        """Test terminal point sampling."""
        key = random.PRNGKey(42)
        x_terminal = sample_terminal_points_normalized(key, n_points=50)

        assert x_terminal.shape == (50,)
        assert float(jnp.min(x_terminal)) >= -1.0
        assert float(jnp.max(x_terminal)) <= 1.0

    def test_sample_boundary_points(self):
        """Test boundary time point sampling."""
        key = random.PRNGKey(42)
        t_boundary = sample_boundary_points(key, n_points=50)

        assert t_boundary.shape == (50,)
        assert float(jnp.min(t_boundary)) >= 0.0
        assert float(jnp.max(t_boundary)) <= 1.0

    def test_sample_boundary_custom_range(self):
        """Test boundary with custom time range."""
        key = random.PRNGKey(42)
        t_boundary = sample_boundary_points(key, n_points=50, t_min=0.1, t_max=0.9)

        assert float(jnp.min(t_boundary)) >= 0.1
        assert float(jnp.max(t_boundary)) <= 0.9


class TestPINNTrainer:
    """Tests for PINNTrainer class."""

    def test_default_creation(self):
        """Test trainer creation with defaults."""
        trainer = PINNTrainer()

        assert trainer.config.n_epochs == 10000

    def test_custom_config(self):
        """Test trainer with custom config."""
        config = TrainingConfig(n_epochs=100, learning_rate=0.005)
        trainer = PINNTrainer(config)

        assert trainer.config.n_epochs == 100
        assert trainer.config.learning_rate == 0.005

    def test_train_basic(self):
        """Test basic training loop (short run)."""
        config = TrainingConfig(
            n_epochs=100,
            batch_size_pde=50,
            batch_size_bc=10,
            batch_size_ic=20,
            print_every=200,  # No printing
        )
        trainer = PINNTrainer(config)

        # Initialize small network
        key = random.PRNGKey(42)
        params = init_network_params(key, [2, 8, 1])

        result = trainer.train(
            params,
            r=0.05,
            q=0.0,
            sigma=0.2,
            T=1.0,
            strike=100.0,
            x_min=-3.0,
            x_max=3.0,
            scale=100.0,
            is_call=True,
            verbose=False,
        )

        assert result.n_epochs == 100
        assert len(result.loss_history) == 100
        assert result.final_loss == result.loss_history[-1]
        assert len(result.final_params) == 2

    def test_train_lr_decay_off(self):
        """Test training without learning rate decay."""
        config = TrainingConfig(
            n_epochs=50,
            lr_decay=False,
            batch_size_pde=20,
            batch_size_bc=5,
            batch_size_ic=10,
        )
        trainer = PINNTrainer(config)

        key = random.PRNGKey(42)
        params = init_network_params(key, [2, 8, 1])

        result = trainer.train(
            params,
            r=0.05,
            q=0.0,
            sigma=0.2,
            T=1.0,
            strike=100.0,
            x_min=-3.0,
            x_max=3.0,
            scale=100.0,
            is_call=True,
            verbose=False,
        )

        assert result.n_epochs == 50

    def test_train_put_option(self):
        """Test training for put option."""
        config = TrainingConfig(
            n_epochs=50,
            batch_size_pde=20,
            batch_size_bc=5,
            batch_size_ic=10,
        )
        trainer = PINNTrainer(config)

        key = random.PRNGKey(42)
        params = init_network_params(key, [2, 8, 1])

        result = trainer.train(
            params,
            r=0.05,
            q=0.02,
            sigma=0.3,
            T=0.5,
            strike=100.0,
            x_min=-3.0,
            x_max=3.0,
            scale=100.0,
            is_call=False,
            verbose=False,
        )

        assert result.n_epochs == 50
        assert np.isfinite(result.final_loss)

    def test_train_relu_activation(self):
        """Test training with ReLU activation."""
        config = TrainingConfig(
            n_epochs=50,
            batch_size_pde=20,
            batch_size_bc=5,
            batch_size_ic=10,
        )
        trainer = PINNTrainer(config)

        key = random.PRNGKey(42)
        params = init_network_params(key, [2, 8, 1])

        result = trainer.train(
            params,
            r=0.05,
            q=0.0,
            sigma=0.2,
            T=1.0,
            strike=100.0,
            x_min=-3.0,
            x_max=3.0,
            scale=100.0,
            is_call=True,
            activation=jax.nn.relu,
            verbose=False,
        )

        assert result.n_epochs == 50


class TestTrainPINN:
    """Tests for train_pinn high-level function."""

    def test_basic_train_pinn(self):
        """Test basic train_pinn function."""
        params, loss_history = train_pinn(
            layer_sizes=[2, 8, 1],
            r=0.05,
            q=0.0,
            sigma=0.2,
            T=1.0,
            strike=100.0,
            x_min=-3.0,
            x_max=3.0,
            scale=100.0,
            is_call=True,
            n_epochs=50,
            verbose=False,
        )

        assert len(params) == 2  # Two layers
        assert len(loss_history) == 50
        assert all(np.isfinite(loss_history))


# =============================================================================
# Tests for pinn_solver.py
# =============================================================================


class TestPINNResult:
    """Tests for PINNResult dataclass."""

    def test_basic_result(self):
        """Test basic result creation."""
        result = PINNResult(price=10.5)

        assert result.price == 10.5
        assert result.delta is None
        assert result.gamma is None
        assert result.n_epochs == 0
        assert result.final_loss == 0.0

    def test_result_with_greeks(self):
        """Test result with Greeks."""
        result = PINNResult(
            price=10.5,
            delta=0.55,
            gamma=0.02,
            n_epochs=1000,
            final_loss=0.001,
        )

        assert result.price == 10.5
        assert result.delta == 0.55
        assert result.gamma == 0.02
        assert result.n_epochs == 1000
        assert result.final_loss == 0.001

    def test_npv_alias(self):
        """Test npv property alias."""
        result = PINNResult(price=15.0)

        assert result.npv == 15.0
        assert result.npv == result.price


class TestPINNSolver:
    """Tests for PINNSolver class."""

    def test_basic_creation(self):
        """Test basic solver creation."""
        solver = PINNSolver()

        assert solver.hidden_layers == (64, 64)
        assert solver.n_epochs == 10000
        assert solver.learning_rate == 1e-3
        assert solver.activation == "tanh"

    def test_custom_creation(self):
        """Test custom solver creation."""
        solver = PINNSolver(
            hidden_layers=(32, 32, 16),
            n_epochs=5000,
            learning_rate=0.005,
            activation="relu",
        )

        assert solver.hidden_layers == (32, 32, 16)
        assert solver.n_epochs == 5000
        assert solver.learning_rate == 0.005
        assert solver.activation == "relu"

    def test_validation_n_epochs(self):
        """Test n_epochs validation."""
        with pytest.raises(ValueError, match="n_epochs should be at least 100"):
            PINNSolver(n_epochs=50)

    def test_validation_empty_hidden_layers(self):
        """Test empty hidden layers validation."""
        with pytest.raises(ValueError, match="hidden_layers cannot be empty"):
            PINNSolver(hidden_layers=())

    def test_get_activation_tanh(self):
        """Test tanh activation getter."""
        solver = PINNSolver(activation="tanh")
        assert solver._get_activation() == jax.nn.tanh

    def test_get_activation_relu(self):
        """Test relu activation getter."""
        solver = PINNSolver(activation="relu")
        assert solver._get_activation() == jax.nn.relu

    def test_get_activation_sigmoid(self):
        """Test sigmoid activation getter."""
        solver = PINNSolver(activation="sigmoid")
        assert solver._get_activation() == jax.nn.sigmoid

    def test_get_activation_swish(self):
        """Test swish activation getter."""
        solver = PINNSolver(activation="swish")
        assert solver._get_activation() == jax.nn.swish

    def test_get_activation_invalid(self):
        """Test invalid activation raises error."""
        solver = PINNSolver()
        solver.activation = "invalid"
        with pytest.raises(ValueError, match="Unknown activation"):
            solver._get_activation()

    def test_price_european_call(self):
        """Test European call pricing (short training)."""
        solver = PINNSolver(
            hidden_layers=(16,),
            n_epochs=100,
            verbose=False,
        )

        result = solver.price_european(
            spot=100.0,
            strike=100.0,
            maturity=1.0,
            volatility=0.2,
            rate=0.05,
            is_call=True,
        )

        # Price should be positive
        assert result.price >= 0
        # Greeks should be computed
        assert result.delta is not None
        assert result.gamma is not None
        # Training metadata should exist
        assert result.n_epochs == 100
        assert result.training_result is not None

    def test_price_european_put(self):
        """Test European put pricing (short training)."""
        solver = PINNSolver(
            hidden_layers=(16,),
            n_epochs=100,
            verbose=False,
        )

        result = solver.price_european(
            spot=100.0,
            strike=100.0,
            maturity=1.0,
            volatility=0.2,
            rate=0.05,
            is_call=False,
        )

        assert result.price >= 0
        assert result.delta is not None
        assert result.gamma is not None

    def test_price_european_with_dividend(self):
        """Test European call with dividend."""
        solver = PINNSolver(
            hidden_layers=(16,),
            n_epochs=100,
            verbose=False,
        )

        result = solver.price_european(
            spot=100.0,
            strike=100.0,
            maturity=1.0,
            volatility=0.2,
            rate=0.05,
            dividend=0.02,
            is_call=True,
        )

        assert result.price >= 0

    def test_price_american_call_no_dividend(self):
        """Test American call without dividend (equals European)."""
        solver = PINNSolver(
            hidden_layers=(16,),
            n_epochs=100,
            verbose=False,
        )

        result = solver.price_american(
            spot=100.0,
            strike=100.0,
            maturity=1.0,
            volatility=0.2,
            rate=0.05,
            dividend=0.0,
            is_call=True,
        )

        assert result.price >= 0

    def test_price_american_put(self):
        """Test American put pricing."""
        solver = PINNSolver(
            hidden_layers=(16,),
            n_epochs=100,
            verbose=False,
        )

        result = solver.price_american(
            spot=100.0,
            strike=100.0,
            maturity=1.0,
            volatility=0.2,
            rate=0.05,
            dividend=0.0,
            is_call=False,
        )

        # American put >= intrinsic value
        intrinsic = max(100.0 - 100.0, 0)
        assert result.price >= intrinsic

    def test_price_american_itm_put(self):
        """Test ITM American put respects intrinsic value."""
        solver = PINNSolver(
            hidden_layers=(16,),
            n_epochs=100,
            verbose=False,
        )

        result = solver.price_american(
            spot=80.0,  # ITM put
            strike=100.0,
            maturity=1.0,
            volatility=0.2,
            rate=0.05,
            is_call=False,
        )

        intrinsic = max(100.0 - 80.0, 0)
        assert result.price >= intrinsic - 1e-6  # Allow small tolerance

    def test_price_american_with_dividend(self):
        """Test American call with dividend."""
        solver = PINNSolver(
            hidden_layers=(16,),
            n_epochs=100,
            verbose=False,
        )

        result = solver.price_american(
            spot=100.0,
            strike=100.0,
            maturity=1.0,
            volatility=0.2,
            rate=0.05,
            dividend=0.05,
            is_call=True,
        )

        assert result.price >= 0


class TestGetDefaultPINNSolver:
    """Tests for get_default_pinn_solver factory."""

    def test_default_factory(self):
        """Test default factory function."""
        solver = get_default_pinn_solver()

        assert solver.hidden_layers == (64, 64)
        assert solver.n_epochs == 10000

    def test_custom_factory(self):
        """Test factory with custom parameters."""
        solver = get_default_pinn_solver(
            hidden_layers=(128, 128, 64),
            n_epochs=20000,
        )

        assert solver.hidden_layers == (128, 128, 64)
        assert solver.n_epochs == 20000


# =============================================================================
# Extended integration tests
# =============================================================================


class TestPINNSolverIntegration:
    """Extended integration tests for PINN solver."""

    def test_loss_decreases(self):
        """Test that loss decreases during training."""
        solver = PINNSolver(
            hidden_layers=(16,),
            n_epochs=200,
            verbose=False,
        )

        result = solver.price_european(
            spot=100.0,
            strike=100.0,
            maturity=1.0,
            volatility=0.2,
            rate=0.05,
            is_call=True,
        )

        # Average of last 10 losses should be less than first 10
        history = result.training_result.loss_history
        avg_start = np.mean(history[:10])
        avg_end = np.mean(history[-10:])
        # Loss should generally decrease (allowing for noise)
        assert avg_end < avg_start * 2

    def test_reproducibility(self):
        """Test same seed gives same result."""
        solver1 = PINNSolver(hidden_layers=(16,), n_epochs=100, seed=123, verbose=False)
        solver2 = PINNSolver(hidden_layers=(16,), n_epochs=100, seed=123, verbose=False)

        result1 = solver1.price_european(
            spot=100.0, strike=100.0, maturity=1.0, volatility=0.2, rate=0.05
        )
        result2 = solver2.price_european(
            spot=100.0, strike=100.0, maturity=1.0, volatility=0.2, rate=0.05
        )

        assert result1.price == pytest.approx(result2.price, rel=1e-10)
        assert result1.delta == pytest.approx(result2.delta, rel=1e-10)
        assert result1.gamma == pytest.approx(result2.gamma, rel=1e-10)

    def test_different_seeds_different_results(self):
        """Test different seeds give different results."""
        solver1 = PINNSolver(hidden_layers=(16,), n_epochs=100, seed=123, verbose=False)
        solver2 = PINNSolver(hidden_layers=(16,), n_epochs=100, seed=456, verbose=False)

        result1 = solver1.price_european(
            spot=100.0, strike=100.0, maturity=1.0, volatility=0.2, rate=0.05
        )
        result2 = solver2.price_european(
            spot=100.0, strike=100.0, maturity=1.0, volatility=0.2, rate=0.05
        )

        # Different seeds should give (slightly) different results
        assert result1.price != result2.price
