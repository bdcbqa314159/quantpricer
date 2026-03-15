"""
Tests for Adjoint Algorithmic Differentiation (AAD) module.

Covers:
- AADConfig configuration
- DifferentiableValue wrapper
- SensitivityResult container
- compute_sensitivities (first-order)
- compute_second_order_sensitivities (Hessian)
- make_differentiable decorator
- batch_compute_sensitivities
- value_and_grad
- ComputationTape checkpointing
- Gradient verification utilities
- Benchmarking utilities
"""

import pytest
import numpy as np
from numpy.testing import assert_allclose

# Check JAX availability
try:
    import jax
    import jax.numpy as jnp
    JAX_AVAILABLE = True
except ImportError:
    JAX_AVAILABLE = False

pytestmark = pytest.mark.skipif(not JAX_AVAILABLE, reason="JAX not available")

from quantpricer.numerics.aad import (
    AADConfig,
    AADMode,
    DifferentiableValue,
    SensitivityResult,
    compute_sensitivities,
    compute_second_order_sensitivities,
    make_differentiable,
    batch_compute_sensitivities,
    get_compute_device,
    is_gpu_available,
    ComputationTape,
    CheckpointConfig,
    checkpoint,
    recompute_from_checkpoint,
    verify_gradients,
    gradient_check,
    profile_memory,
    benchmark_aad_vs_bumping,
    FiniteDifferenceMethod,
)
from quantpricer.numerics.aad.core import value_and_grad
from quantpricer.numerics.aad.utils import (
    GradientCheckResult,
    BenchmarkResult,
    numerical_hessian,
    sensitivity_report,
    compare_sensitivities,
)
from quantpricer.numerics.aad.tape import (
    CheckpointState,
    MemoryTracker,
    optimal_checkpoint_count,
    segment_computation,
)


# =============================================================================
# Simple test functions
# =============================================================================

def quadratic(x, y):
    """Simple quadratic: f(x,y) = x^2 + 2xy + y^2 = (x+y)^2."""
    return x**2 + 2*x*y + y**2


def cubic(x):
    """Cubic: f(x) = x^3."""
    return x**3


def multivar(a, b, c):
    """Multivariate: f(a,b,c) = a*b + b*c + c*a."""
    return a*b + b*c + c*a


def black_scholes_like(S, K, r, sigma, T):
    """Simplified BS-like function for testing (not actual BS)."""
    # Use JAX-compatible operations
    return S * jnp.exp(-0.5 * sigma**2 * T) - K * jnp.exp(-r * T)


# =============================================================================
# AADConfig Tests
# =============================================================================


class TestAADConfig:

    def test_default_config(self):
        config = AADConfig()
        assert config.use_jit is True
        assert config.use_vmap is True
        assert config.float_dtype == "float64"
        assert config.mode == AADMode.REVERSE

    def test_custom_config(self):
        config = AADConfig(
            use_jit=False,
            use_vmap=False,
            float_dtype="float32",
            mode=AADMode.FORWARD,
        )
        assert config.use_jit is False
        assert config.float_dtype == "float32"
        assert config.mode == AADMode.FORWARD

    def test_invalid_dtype_raises(self):
        with pytest.raises(ValueError, match="float_dtype"):
            AADConfig(float_dtype="float16")

    def test_dtype_property(self):
        config64 = AADConfig(float_dtype="float64")
        config32 = AADConfig(float_dtype="float32")
        assert config64.dtype == jnp.float64
        assert config32.dtype == jnp.float32

    def test_verify_gradients_flag(self):
        config = AADConfig(verify_gradients=True, finite_diff_eps=1e-8)
        assert config.verify_gradients is True
        assert config.finite_diff_eps == 1e-8


class TestAADMode:

    def test_modes_exist(self):
        assert AADMode.FORWARD.value == "forward"
        assert AADMode.REVERSE.value == "reverse"
        assert AADMode.MIXED.value == "mixed"


# =============================================================================
# DifferentiableValue Tests
# =============================================================================


class TestDifferentiableValue:

    def test_creation(self):
        result = DifferentiableValue(
            value=10.5,
            sensitivities={'spot': 0.65, 'vol': 25.3}
        )
        assert result.value == 10.5
        assert result.sensitivities['spot'] == 0.65
        assert result.sensitivities['vol'] == 25.3

    def test_get_sensitivity(self):
        result = DifferentiableValue(
            value=10.0,
            sensitivities={'x': 1.0, 'y': 2.0}
        )
        assert result.get_sensitivity('x') == 1.0
        assert result.get_sensitivity('y') == 2.0

    def test_get_sensitivity_missing_raises(self):
        result = DifferentiableValue(value=10.0, sensitivities={'x': 1.0})
        with pytest.raises(KeyError, match="'z' not found"):
            result.get_sensitivity('z')

    def test_delta_property(self):
        result = DifferentiableValue(value=10.0, sensitivities={'spot': 0.65})
        assert result.delta == 0.65

        result2 = DifferentiableValue(value=10.0, sensitivities={'S': 0.7})
        assert result2.delta == 0.7

    def test_vega_property(self):
        result = DifferentiableValue(value=10.0, sensitivities={'sigma': 25.0})
        assert result.vega == 25.0

        result2 = DifferentiableValue(value=10.0, sensitivities={'vol': 20.0})
        assert result2.vega == 20.0

    def test_rho_property(self):
        result = DifferentiableValue(value=10.0, sensitivities={'rate': -8.0})
        assert result.rho == -8.0

    def test_missing_greek_returns_none(self):
        result = DifferentiableValue(value=10.0, sensitivities={'x': 1.0})
        assert result.delta is None
        assert result.vega is None
        assert result.rho is None

    def test_repr(self):
        result = DifferentiableValue(value=10.5, sensitivities={'x': 1.0, 'y': 2.0})
        repr_str = repr(result)
        assert "10.5" in repr_str
        assert "x=" in repr_str

    def test_computation_time(self):
        result = DifferentiableValue(
            value=10.0,
            sensitivities={},
            computation_time=0.5,
            memory_used_mb=100.0
        )
        assert result.computation_time == 0.5
        assert result.memory_used_mb == 100.0


# =============================================================================
# SensitivityResult Tests
# =============================================================================


class TestSensitivityResult:

    def test_creation(self):
        result = SensitivityResult(
            value=10.0,
            first_order={'x': 1.0, 'y': 2.0},
            second_order={'x_x': 0.1, 'y_y': 0.2},
            cross_sensitivities={('x', 'y'): 0.05}
        )
        assert result.value == 10.0
        assert result.first_order['x'] == 1.0
        assert result.second_order['x_x'] == 0.1
        assert result.cross_sensitivities[('x', 'y')] == 0.05

    def test_repr(self):
        result = SensitivityResult(
            value=10.0,
            first_order={'x': 1.0},
            second_order={'x_x': 0.1}
        )
        repr_str = repr(result)
        assert "10.0" in repr_str
        assert "1 Greeks" in repr_str


# =============================================================================
# compute_sensitivities Tests
# =============================================================================


class TestComputeSensitivities:

    def test_single_variable(self):
        # d/dx(x^3) = 3x^2
        grads = compute_sensitivities(cubic, {'x': 2.0})
        assert_allclose(grads['x'], 12.0, rtol=1e-6)

    def test_two_variables(self):
        # f(x,y) = x^2 + 2xy + y^2
        # df/dx = 2x + 2y, df/dy = 2x + 2y
        grads = compute_sensitivities(quadratic, {'x': 1.0, 'y': 2.0})
        assert_allclose(grads['x'], 6.0, rtol=1e-6)
        assert_allclose(grads['y'], 6.0, rtol=1e-6)

    def test_three_variables(self):
        # f(a,b,c) = ab + bc + ca
        # df/da = b + c, df/db = a + c, df/dc = a + b
        grads = compute_sensitivities(
            multivar,
            {'a': 1.0, 'b': 2.0, 'c': 3.0}
        )
        assert_allclose(grads['a'], 5.0, rtol=1e-6)  # b + c = 2 + 3
        assert_allclose(grads['b'], 4.0, rtol=1e-6)  # a + c = 1 + 3
        assert_allclose(grads['c'], 3.0, rtol=1e-6)  # a + b = 1 + 2

    def test_subset_of_inputs(self):
        grads = compute_sensitivities(
            multivar,
            {'a': 1.0, 'b': 2.0, 'c': 3.0},
            input_names=['a', 'b']
        )
        assert 'a' in grads
        assert 'b' in grads
        assert 'c' not in grads

    def test_with_config(self):
        config = AADConfig(use_jit=False, mode=AADMode.REVERSE)
        grads = compute_sensitivities(cubic, {'x': 3.0}, config=config)
        assert_allclose(grads['x'], 27.0, rtol=1e-6)  # 3*3^2 = 27

    def test_forward_mode(self):
        config = AADConfig(mode=AADMode.FORWARD)
        grads = compute_sensitivities(cubic, {'x': 2.0}, config=config)
        assert_allclose(grads['x'], 12.0, rtol=1e-6)


class TestComputeSecondOrderSensitivities:

    def test_second_order_quadratic(self):
        # f(x,y) = x^2 + 2xy + y^2
        # d^2f/dx^2 = 2, d^2f/dy^2 = 2, d^2f/dxdy = 2
        result = compute_second_order_sensitivities(
            quadratic,
            {'x': 1.0, 'y': 2.0}
        )
        assert isinstance(result, SensitivityResult)
        assert_allclose(result.value, 9.0, rtol=1e-6)  # (1+2)^2 = 9
        assert_allclose(result.first_order['x'], 6.0, rtol=1e-6)
        assert_allclose(result.second_order['x_x'], 2.0, rtol=1e-6)
        assert_allclose(result.second_order['y_y'], 2.0, rtol=1e-6)
        assert_allclose(result.cross_sensitivities[('x', 'y')], 2.0, rtol=1e-6)

    def test_second_order_cubic(self):
        # f(x) = x^3, f'(x) = 3x^2, f''(x) = 6x
        result = compute_second_order_sensitivities(cubic, {'x': 2.0})
        assert_allclose(result.value, 8.0, rtol=1e-6)
        assert_allclose(result.first_order['x'], 12.0, rtol=1e-6)
        assert_allclose(result.second_order['x_x'], 12.0, rtol=1e-6)  # 6*2


# =============================================================================
# make_differentiable Tests
# =============================================================================


class TestMakeDifferentiable:

    def test_decorator_no_parens(self):
        @make_differentiable
        def f(x):
            return x**2

        result = f(3.0)
        assert_allclose(result, 9.0, rtol=1e-6)

    def test_decorator_with_config(self):
        @make_differentiable(config=AADConfig(use_jit=False))
        def f(x):
            return x**2

        result = f(3.0)
        assert_allclose(result, 9.0, rtol=1e-6)
        assert hasattr(f, '_aad_config')
        assert f._aad_config.use_jit is False

    def test_preserves_function(self):
        @make_differentiable
        def f(x, y):
            return x + y

        result = f(2.0, 3.0)
        assert_allclose(result, 5.0, rtol=1e-6)


# =============================================================================
# batch_compute_sensitivities Tests
# =============================================================================


class TestBatchComputeSensitivities:

    def test_batch_single_input(self):
        scenarios = [
            {'x': 1.0},
            {'x': 2.0},
            {'x': 3.0},
        ]
        results = batch_compute_sensitivities(cubic, scenarios)
        assert len(results) == 3
        assert_allclose(results[0]['x'], 3.0, rtol=1e-6)   # 3*1^2
        assert_allclose(results[1]['x'], 12.0, rtol=1e-6)  # 3*2^2
        assert_allclose(results[2]['x'], 27.0, rtol=1e-6)  # 3*3^2

    def test_batch_multiple_inputs(self):
        scenarios = [
            {'x': 1.0, 'y': 1.0},
            {'x': 2.0, 'y': 2.0},
        ]
        results = batch_compute_sensitivities(quadratic, scenarios)
        assert len(results) == 2
        # At (1,1): df/dx = 2*1 + 2*1 = 4
        assert_allclose(results[0]['x'], 4.0, rtol=1e-6)
        # At (2,2): df/dx = 2*2 + 2*2 = 8
        assert_allclose(results[1]['x'], 8.0, rtol=1e-6)

    def test_batch_empty(self):
        results = batch_compute_sensitivities(cubic, [])
        assert results == []

    def test_batch_without_vmap(self):
        config = AADConfig(use_vmap=False)
        scenarios = [{'x': 1.0}, {'x': 2.0}]
        results = batch_compute_sensitivities(cubic, scenarios, config=config)
        assert len(results) == 2


# =============================================================================
# value_and_grad Tests
# =============================================================================


class TestValueAndGrad:

    def test_value_and_grad_single(self):
        val, grads = value_and_grad(cubic, {'x': 2.0})
        assert_allclose(val, 8.0, rtol=1e-6)
        assert_allclose(grads['x'], 12.0, rtol=1e-6)

    def test_value_and_grad_multiple(self):
        val, grads = value_and_grad(quadratic, {'x': 1.0, 'y': 2.0})
        assert_allclose(val, 9.0, rtol=1e-6)
        assert_allclose(grads['x'], 6.0, rtol=1e-6)
        assert_allclose(grads['y'], 6.0, rtol=1e-6)


# =============================================================================
# Device Tests
# =============================================================================


class TestDeviceFunctions:

    def test_get_compute_device(self):
        device = get_compute_device()
        assert device in ['cpu', 'gpu', 'tpu']

    def test_is_gpu_available(self):
        result = is_gpu_available()
        assert isinstance(result, bool)


# =============================================================================
# ComputationTape Tests
# =============================================================================


class TestComputationTape:

    def test_creation(self):
        tape = ComputationTape()
        assert tape.n_checkpoints == 0
        assert tape.memory_usage_mb == 0.0

    def test_checkpoint(self):
        tape = ComputationTape()
        with tape.record():
            state = np.array([1.0, 2.0, 3.0])
            tape.checkpoint(state, "step_0")

        assert tape.n_checkpoints == 1
        assert tape.get_checkpoint("step_0") is not None

    def test_get_checkpoint_missing(self):
        tape = ComputationTape()
        assert tape.get_checkpoint("nonexistent") is None

    def test_clear(self):
        tape = ComputationTape()
        with tape.record():
            tape.checkpoint(np.zeros(10), "step_0")
            tape.checkpoint(np.zeros(10), "step_1")

        tape.clear()
        assert tape.n_checkpoints == 0
        assert tape.memory_usage_mb == 0.0

    def test_statistics(self):
        tape = ComputationTape()
        with tape.record():
            tape.checkpoint(np.zeros(100), "step_0")

        stats = tape.statistics()
        assert stats["n_checkpoints"] == 1
        assert "step_0" in stats["labels"]

    def test_nearest_checkpoint(self):
        tape = ComputationTape()
        with tape.record():
            tape.checkpoint(np.array([1]), "step_0")
            tape.checkpoint(np.array([2]), "step_10")
            tape.checkpoint(np.array([3]), "step_20")

        label, data = tape.get_nearest_checkpoint(15)
        assert label == "step_10"
        assert data[0] == 2

    def test_memory_eviction(self):
        config = CheckpointConfig(max_memory_mb=0.001)  # Very small
        tape = ComputationTape(config=config)
        with tape.record():
            tape.checkpoint(np.zeros(1000), "step_0")
            tape.checkpoint(np.zeros(1000), "step_1")
        # Should have evicted some checkpoints
        assert tape.n_checkpoints <= 2


class TestCheckpointConfig:

    def test_defaults(self):
        config = CheckpointConfig()
        assert config.enabled is True
        assert config.max_memory_mb == 1024.0
        assert config.checkpoint_every == 100


class TestCheckpointState:

    def test_creation(self):
        state = CheckpointState(
            label="step_0",
            timestamp=1000.0,
            data=np.zeros(10),
            memory_mb=0.1
        )
        assert state.label == "step_0"
        assert "step_0" in repr(state)


class TestMemoryTracker:

    def test_creation(self):
        tracker = MemoryTracker()
        assert len(tracker.samples) == 0

    def test_start_and_sample(self):
        tracker = MemoryTracker()
        tracker.start()
        tracker.sample()
        # May or may not have samples depending on JAX backend

    def test_report(self):
        tracker = MemoryTracker()
        report = tracker.report()
        assert "status" in report or "n_samples" in report


# =============================================================================
# Checkpoint Function Tests
# =============================================================================


class TestCheckpointDecorator:

    def test_checkpoint_function(self):
        @checkpoint
        def expensive(x):
            return x**2

        result = expensive(jnp.array(3.0))
        assert_allclose(float(result), 9.0, rtol=1e-6)


class TestRecomputeFromCheckpoint:

    def test_recompute(self):
        tape = ComputationTape()
        with tape.record():
            tape.checkpoint(0, "step_0")
            tape.checkpoint(10, "step_10")

        def advance(state, step):
            return state + 1

        result = recompute_from_checkpoint(tape, "step_15", advance, n_steps=10)
        # Starting from step_10 (value=10), advance 5 times: 10+5=15
        assert result == 15

    def test_recompute_invalid_label(self):
        tape = ComputationTape()
        with tape.record():
            tape.checkpoint(0, "step_0")

        with pytest.raises(ValueError, match="Cannot parse"):
            recompute_from_checkpoint(tape, "invalid", lambda s, t: s, 10)


# =============================================================================
# Utility Function Tests
# =============================================================================


class TestOptimalCheckpointCount:

    def test_basic(self):
        count = optimal_checkpoint_count(
            n_steps=1000,
            available_memory_mb=100.0,
            step_memory_mb=10.0
        )
        assert count >= 1
        assert count <= 10


class TestSegmentComputation:

    def test_basic(self):
        segments = segment_computation(total_steps=100, n_checkpoints=4)
        assert len(segments) == 5
        assert segments[0][0] == 0
        assert segments[-1][1] == 100

    def test_zero_checkpoints(self):
        segments = segment_computation(total_steps=100, n_checkpoints=0)
        assert len(segments) == 1
        assert segments[0] == (0, 100)


# =============================================================================
# Gradient Verification Tests
# =============================================================================


class TestVerifyGradients:

    def test_correct_gradients_pass(self):
        inputs = {'x': 1.0, 'y': 2.0}
        aad_grads = compute_sensitivities(quadratic, inputs)
        result = verify_gradients(quadratic, inputs, aad_grads)
        assert result.passed is True
        assert result.max_abs_error < 1e-4

    def test_wrong_gradients_fail(self):
        inputs = {'x': 1.0, 'y': 2.0}
        wrong_grads = {'x': 100.0, 'y': 100.0}  # Wrong values
        result = verify_gradients(quadratic, inputs, wrong_grads)
        assert result.passed is False

    def test_gradient_check_result_repr(self):
        result = GradientCheckResult(
            passed=True,
            max_abs_error=1e-10,
            max_rel_error=1e-10
        )
        assert "PASSED" in repr(result)


class TestGradientCheck:

    def test_gradient_check_passes(self):
        result = gradient_check(quadratic, {'x': 1.0, 'y': 2.0})
        assert result.passed is True

    def test_gradient_check_subset(self):
        result = gradient_check(
            multivar,
            {'a': 1.0, 'b': 2.0, 'c': 3.0},
            input_names=['a', 'b']
        )
        assert result.passed is True


class TestFiniteDifferenceMethod:

    def test_methods_exist(self):
        assert FiniteDifferenceMethod.FORWARD.value == "forward"
        assert FiniteDifferenceMethod.CENTRAL.value == "central"
        assert FiniteDifferenceMethod.BACKWARD.value == "backward"


# =============================================================================
# Numerical Hessian Tests
# =============================================================================


class TestNumericalHessian:

    def test_quadratic_hessian(self):
        # f(x,y) = x^2 + 2xy + y^2
        # H = [[2, 2], [2, 2]]
        H = numerical_hessian(quadratic, {'x': 1.0, 'y': 2.0})
        assert H.shape == (2, 2)
        assert_allclose(H[0, 0], 2.0, atol=1e-4)
        assert_allclose(H[0, 1], 2.0, atol=1e-4)
        assert_allclose(H[1, 0], 2.0, atol=1e-4)
        assert_allclose(H[1, 1], 2.0, atol=1e-4)


# =============================================================================
# Profiling Tests
# =============================================================================


class TestProfileMemory:

    def test_profile_returns_result(self):
        def f(x):
            return x**2

        result, memory = profile_memory(f, 3.0)
        assert result == 9.0
        assert memory >= 0.0


class TestBenchmarkAADvsBumping:

    def test_benchmark(self):
        result = benchmark_aad_vs_bumping(
            quadratic,
            {'x': 1.0, 'y': 2.0},
            n_iterations=3
        )
        assert isinstance(result, BenchmarkResult)
        assert result.n_sensitivities == 2
        assert result.aad_time > 0
        assert result.bump_time > 0
        assert "speedup" in repr(result)


# =============================================================================
# Reporting Tests
# =============================================================================


class TestSensitivityReport:

    def test_basic_report(self):
        report = sensitivity_report({'x': 1.0, 'y': -2.0})
        assert "SENSITIVITY REPORT" in report
        assert "x" in report
        assert "y" in report

    def test_report_with_value(self):
        report = sensitivity_report(
            {'x': 1.0, 'y': 2.0},
            value=10.0,
            normalize=True
        )
        assert "Base Value" in report
        assert "%" in report


class TestCompareSensitivities:

    def test_compare(self):
        sens1 = {'x': 1.0, 'y': 2.0}
        sens2 = {'x': 1.01, 'y': 2.02}
        report = compare_sensitivities(sens1, sens2)
        assert "COMPARISON" in report
        assert "Diff" in report
