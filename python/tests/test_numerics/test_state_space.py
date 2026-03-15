"""
Tests for state space models and Kalman filters.
"""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from quantpricer.numerics.state_space import (
    LinearStateSpace,
    NonlinearStateSpace,
    KalmanFilter,
    SquareRootKalmanFilter,
    ExtendedKalmanFilter,
    UnscentedKalmanFilter,
    ParticleFilter,
    KalmanResult,
    KalmanState,
    EKFResult,
    UKFResult,
    ParticleFilterResult,
    ResamplingMethod,
    sigma_points_merwe,
    sigma_points_julier,
)


class TestLinearStateSpace:
    """Tests for LinearStateSpace model."""

    def test_basic_construction(self):
        """Test basic model construction."""
        model = LinearStateSpace(
            A=np.array([[0.9]]),
            C=np.array([[1.0]]),
            Q=np.array([[0.1]]),
            R=np.array([[0.5]]),
        )
        assert model.n_states == 1
        assert model.n_obs == 1
        assert model.n_inputs == 0

    def test_multidimensional_model(self):
        """Test multidimensional state space model."""
        A = np.array([[0.9, 0.1], [0.0, 0.8]])
        C = np.array([[1.0, 0.0]])
        Q = np.eye(2) * 0.1
        R = np.array([[0.5]])

        model = LinearStateSpace(A=A, C=C, Q=Q, R=R)
        assert model.n_states == 2
        assert model.n_obs == 1

    def test_predict_state(self):
        """Test state prediction."""
        model = LinearStateSpace(
            A=np.array([[0.9]]),
            C=np.array([[1.0]]),
            Q=np.array([[0.1]]),
            R=np.array([[0.5]]),
        )
        x = np.array([1.0])
        x_next = model.predict_state(x)
        assert_allclose(x_next, [0.9])

    def test_predict_state_with_control(self):
        """Test state prediction with control input."""
        model = LinearStateSpace(
            A=np.array([[0.9]]),
            C=np.array([[1.0]]),
            Q=np.array([[0.1]]),
            R=np.array([[0.5]]),
            B=np.array([[0.5]]),
        )
        x = np.array([1.0])
        u = np.array([2.0])
        x_next = model.predict_state(x, u)
        assert_allclose(x_next, [0.9 + 1.0])

    def test_observe(self):
        """Test observation function."""
        model = LinearStateSpace(
            A=np.array([[0.9]]),
            C=np.array([[2.0]]),
            Q=np.array([[0.1]]),
            R=np.array([[0.5]]),
        )
        x = np.array([1.5])
        y = model.observe(x)
        assert_allclose(y, [3.0])

    def test_simulate(self):
        """Test simulation."""
        model = LinearStateSpace(
            A=np.array([[0.9]]),
            C=np.array([[1.0]]),
            Q=np.array([[0.01]]),
            R=np.array([[0.1]]),
        )
        rng = np.random.default_rng(42)
        states, obs = model.simulate(100, rng=rng)

        assert states.shape == (100, 1)
        assert obs.shape == (100, 1)
        # Check observations are correlated with states
        assert np.corrcoef(states.flatten(), obs.flatten())[0, 1] > 0.5

    def test_dimension_validation(self):
        """Test dimension validation."""
        with pytest.raises(ValueError):
            LinearStateSpace(
                A=np.array([[0.9, 0.1]]),  # Not square
                C=np.array([[1.0]]),
                Q=np.array([[0.1]]),
                R=np.array([[0.5]]),
            )

    def test_c_dimension_mismatch(self):
        """Test C dimension mismatch raises error."""
        with pytest.raises(ValueError, match="columns"):
            LinearStateSpace(
                A=np.array([[0.9, 0.1], [0.0, 0.8]]),  # 2x2
                C=np.array([[1.0]]),  # Only 1 column, needs 2
                Q=np.eye(2) * 0.1,
                R=np.array([[0.5]]),
            )

    def test_q_dimension_mismatch(self):
        """Test Q dimension mismatch raises error."""
        with pytest.raises(ValueError, match="Q must be"):
            LinearStateSpace(
                A=np.array([[0.9, 0.1], [0.0, 0.8]]),
                C=np.array([[1.0, 0.0]]),
                Q=np.array([[0.1]]),  # 1x1, needs 2x2
                R=np.array([[0.5]]),
            )

    def test_r_dimension_mismatch(self):
        """Test R dimension mismatch raises error."""
        with pytest.raises(ValueError, match="R must be"):
            LinearStateSpace(
                A=np.array([[0.9]]),
                C=np.array([[1.0], [2.0]]),  # 2 observations
                Q=np.array([[0.1]]),
                R=np.array([[0.5]]),  # 1x1, needs 2x2
            )

    def test_custom_initial_conditions(self):
        """Test model with custom x0 and P0."""
        model = LinearStateSpace(
            A=np.array([[0.9]]),
            C=np.array([[1.0]]),
            Q=np.array([[0.1]]),
            R=np.array([[0.5]]),
            x0=np.array([5.0]),
            P0=np.array([[2.0]]),
        )
        assert_allclose(model.x0, [5.0])
        assert_allclose(model.P0, [[2.0]])

    def test_observe_with_feedthrough(self):
        """Test observation with feedthrough matrix D."""
        model = LinearStateSpace(
            A=np.array([[0.9]]),
            C=np.array([[1.0]]),
            Q=np.array([[0.1]]),
            R=np.array([[0.5]]),
            D=np.array([[0.5]]),
        )
        x = np.array([1.0])
        u = np.array([2.0])
        y = model.observe(x, u)
        # y = C*x + D*u = 1.0 + 0.5*2.0 = 2.0
        assert_allclose(y, [2.0])

    def test_simulate_with_control(self):
        """Test simulation with control inputs."""
        model = LinearStateSpace(
            A=np.array([[0.9]]),
            C=np.array([[1.0]]),
            Q=np.array([[0.01]]),
            R=np.array([[0.1]]),
            B=np.array([[0.5]]),
        )
        rng = np.random.default_rng(42)
        u = np.ones((20, 1)) * 0.1  # Constant control input
        states, obs = model.simulate(20, u=u, rng=rng)

        assert states.shape == (20, 1)
        assert obs.shape == (20, 1)
        # States should be positive due to positive control input
        assert np.mean(states) > 0


class TestNonlinearStateSpace:
    """Tests for NonlinearStateSpace model."""

    def test_basic_construction(self):
        """Test basic model construction."""
        def f(x, u):
            return x * 0.9

        def h(x, u):
            return x

        model = NonlinearStateSpace(
            f=f, h=h,
            Q=np.array([[0.1]]),
            R=np.array([[0.5]]),
            n_states=1,
            n_obs=1,
        )
        assert model.n_states == 1
        assert model.n_obs == 1

    def test_nonlinear_functions(self):
        """Test nonlinear state transition and observation."""
        def f(x, u):
            return np.array([x[0] ** 2, x[1] * 0.9])

        def h(x, u):
            return np.array([x[0] + x[1]])

        model = NonlinearStateSpace(
            f=f, h=h,
            Q=np.eye(2) * 0.01,
            R=np.array([[0.1]]),
            n_states=2,
            n_obs=1,
        )

        x = np.array([0.5, 1.0])
        x_next = model.predict_state(x)
        assert_allclose(x_next, [0.25, 0.9])

        y = model.observe(x)
        assert_allclose(y, [1.5])

    def test_jacobian_finite_difference(self):
        """Test Jacobian computation via finite differences."""
        def f(x, u):
            return np.array([x[0] ** 2, x[1] * 0.9])

        def h(x, u):
            return np.array([x[0] + x[1]])

        model = NonlinearStateSpace(
            f=f, h=h,
            Q=np.eye(2) * 0.01,
            R=np.array([[0.1]]),
            n_states=2,
            n_obs=1,
        )

        x = np.array([0.5, 1.0])
        F = model.get_f_jacobian(x)
        # df/dx = [[2*x[0], 0], [0, 0.9]]
        expected_F = np.array([[1.0, 0.0], [0.0, 0.9]])
        assert_allclose(F, expected_F, atol=1e-5)

        H = model.get_h_jacobian(x)
        # dh/dx = [[1, 1]]
        expected_H = np.array([[1.0, 1.0]])
        assert_allclose(H, expected_H, atol=1e-5)

    def test_jacobian_analytical(self):
        """Test analytical Jacobian functions."""
        def f(x, u):
            return np.array([x[0] ** 2, x[1] * 0.9])

        def h(x, u):
            return np.array([x[0] + x[1]])

        def f_jac(x, u):
            return np.array([[2 * x[0], 0.0], [0.0, 0.9]])

        def h_jac(x, u):
            return np.array([[1.0, 1.0]])

        model = NonlinearStateSpace(
            f=f, h=h,
            Q=np.eye(2) * 0.01,
            R=np.array([[0.1]]),
            n_states=2,
            n_obs=1,
            f_jacobian=f_jac,
            h_jacobian=h_jac,
        )

        x = np.array([0.5, 1.0])
        F = model.get_f_jacobian(x)
        expected_F = np.array([[1.0, 0.0], [0.0, 0.9]])
        assert_allclose(F, expected_F)

    def test_simulate(self):
        """Test simulation with nonlinear model."""
        def f(x, u):
            return x * 0.95  # Nearly linear for stability

        def h(x, u):
            return x

        model = NonlinearStateSpace(
            f=f, h=h,
            Q=np.array([[0.01]]),
            R=np.array([[0.1]]),
            n_states=1,
            n_obs=1,
            x0=np.array([1.0]),
        )

        rng = np.random.default_rng(42)
        states, obs = model.simulate(50, rng=rng)

        assert states.shape == (50, 1)
        assert obs.shape == (50, 1)

    def test_q_dimension_validation(self):
        """Test Q dimension validation in NonlinearStateSpace."""
        def f(x, u):
            return x * 0.9

        def h(x, u):
            return x

        with pytest.raises(ValueError, match="Q shape"):
            NonlinearStateSpace(
                f=f, h=h,
                Q=np.array([[0.1, 0.0], [0.0, 0.1]]),  # 2x2, but n_states=1
                R=np.array([[0.5]]),
                n_states=1,
                n_obs=1,
            )

    def test_r_dimension_validation(self):
        """Test R dimension validation in NonlinearStateSpace."""
        def f(x, u):
            return x * 0.9

        def h(x, u):
            return x

        with pytest.raises(ValueError, match="R shape"):
            NonlinearStateSpace(
                f=f, h=h,
                Q=np.array([[0.1]]),
                R=np.array([[0.5, 0.0], [0.0, 0.5]]),  # 2x2, but n_obs=1
                n_states=1,
                n_obs=1,
            )

    def test_custom_initial_conditions(self):
        """Test nonlinear model with custom x0 and P0."""
        def f(x, u):
            return x * 0.9

        def h(x, u):
            return x

        model = NonlinearStateSpace(
            f=f, h=h,
            Q=np.array([[0.1]]),
            R=np.array([[0.5]]),
            n_states=1,
            n_obs=1,
            x0=np.array([3.0]),
            P0=np.array([[4.0]]),
        )

        assert_allclose(model.x0, [3.0])
        assert_allclose(model.P0, [[4.0]])

    def test_simulate_with_control(self):
        """Test nonlinear simulation with control inputs."""
        def f(x, u):
            return x * 0.9 + (u if u is not None else np.zeros_like(x))

        def h(x, u):
            return x

        model = NonlinearStateSpace(
            f=f, h=h,
            Q=np.array([[0.01]]),
            R=np.array([[0.1]]),
            n_states=1,
            n_obs=1,
            x0=np.array([0.0]),
        )

        rng = np.random.default_rng(42)
        u = np.ones((30, 1)) * 0.5
        states, obs = model.simulate(30, u=u, rng=rng)

        assert states.shape == (30, 1)
        assert obs.shape == (30, 1)
        # With positive control inputs, states should trend positive
        assert np.mean(states) > 0


class TestKalmanFilter:
    """Tests for KalmanFilter."""

    def test_ar1_filtering(self):
        """Test Kalman filter on AR(1) process."""
        # AR(1) model
        model = LinearStateSpace(
            A=np.array([[0.9]]),
            C=np.array([[1.0]]),
            Q=np.array([[0.1]]),
            R=np.array([[0.5]]),
            x0=np.array([0.0]),
            P0=np.array([[1.0]]),
        )

        # Generate data
        rng = np.random.default_rng(42)
        true_states, observations = model.simulate(100, rng=rng)

        # Filter
        kf = KalmanFilter(model)
        result = kf.filter(observations)

        assert isinstance(result, KalmanResult)
        assert result.filtered_states.shape == (100, 1)
        assert result.filtered_covs.shape == (100, 1, 1)
        assert np.isfinite(result.log_likelihood)

        # Filtered states should track true states
        mse = np.mean((result.filtered_states - true_states) ** 2)
        assert mse < 0.5  # Reasonable tracking

    def test_predict_update_steps(self):
        """Test individual predict and update steps."""
        model = LinearStateSpace(
            A=np.array([[0.9]]),
            C=np.array([[1.0]]),
            Q=np.array([[0.1]]),
            R=np.array([[0.5]]),
        )

        kf = KalmanFilter(model)

        x = np.array([1.0])
        P = np.array([[0.5]])

        # Predict
        x_pred, P_pred = kf.predict(x, P)
        assert_allclose(x_pred, [0.9])
        expected_P_pred = 0.9 ** 2 * 0.5 + 0.1
        assert_allclose(P_pred, [[expected_P_pred]])

        # Update
        y = np.array([1.2])
        state = kf.update(x_pred, P_pred, y)

        assert hasattr(state, 'x')
        assert hasattr(state, 'P')
        assert hasattr(state, 'innovation')
        assert hasattr(state, 'K')

    def test_rts_smoother(self):
        """Test Rauch-Tung-Striebel smoother."""
        model = LinearStateSpace(
            A=np.array([[0.9]]),
            C=np.array([[1.0]]),
            Q=np.array([[0.1]]),
            R=np.array([[0.5]]),
        )

        rng = np.random.default_rng(42)
        true_states, observations = model.simulate(50, rng=rng)

        kf = KalmanFilter(model)
        filter_result = kf.filter(observations)
        smooth_result = kf.smooth(filter_result)

        assert smooth_result.smoothed_states is not None
        assert smooth_result.smoothed_covs is not None

        # Smoothed estimates should have lower MSE than filtered
        filter_mse = np.mean((filter_result.filtered_states - true_states) ** 2)
        smooth_mse = np.mean((smooth_result.smoothed_states - true_states) ** 2)
        assert smooth_mse <= filter_mse * 1.1  # Allow small tolerance

    def test_multidimensional(self):
        """Test with multidimensional state."""
        # Random walk in 2D
        A = np.eye(2) * 0.95
        C = np.eye(2)
        Q = np.eye(2) * 0.1
        R = np.eye(2) * 0.3

        model = LinearStateSpace(A=A, C=C, Q=Q, R=R)

        rng = np.random.default_rng(42)
        true_states, observations = model.simulate(50, rng=rng)

        kf = KalmanFilter(model)
        result = kf.filter(observations)

        assert result.filtered_states.shape == (50, 2)
        assert result.filtered_covs.shape == (50, 2, 2)


class TestSquareRootKalmanFilter:
    """Tests for SquareRootKalmanFilter."""

    def test_matches_standard_filter(self):
        """Square-root filter should match standard filter."""
        model = LinearStateSpace(
            A=np.array([[0.9]]),
            C=np.array([[1.0]]),
            Q=np.array([[0.1]]),
            R=np.array([[0.5]]),
        )

        rng = np.random.default_rng(42)
        _, observations = model.simulate(50, rng=rng)

        kf = KalmanFilter(model)
        sqrt_kf = SquareRootKalmanFilter(model)

        result_std = kf.filter(observations)
        result_sqrt = sqrt_kf.filter(observations)

        assert_allclose(
            result_sqrt.filtered_states,
            result_std.filtered_states,
            rtol=1e-5
        )
        assert_allclose(
            result_sqrt.log_likelihood,
            result_std.log_likelihood,
            rtol=1e-4
        )

    def test_numerical_stability(self):
        """Test that square-root filter maintains positive definiteness."""
        # Poorly conditioned problem
        A = np.array([[0.999, 0.001], [0.0, 0.999]])
        C = np.array([[1.0, 0.0]])
        Q = np.diag([1e-6, 1e-6])
        R = np.array([[1e-8]])

        model = LinearStateSpace(A=A, C=C, Q=Q, R=R, P0=np.eye(2) * 100)

        rng = np.random.default_rng(42)
        _, observations = model.simulate(100, rng=rng)

        sqrt_kf = SquareRootKalmanFilter(model)
        result = sqrt_kf.filter(observations)

        # All covariances should be positive definite
        for P in result.filtered_covs:
            eigvals = np.linalg.eigvalsh(P)
            assert np.all(eigvals > -1e-10)  # Allow small numerical error


class TestExtendedKalmanFilter:
    """Tests for ExtendedKalmanFilter."""

    def test_linear_system(self):
        """EKF should match KF for linear systems."""
        # Create linear model as nonlinear
        def f(x, u):
            return 0.9 * x

        def h(x, u):
            return x

        nonlinear_model = NonlinearStateSpace(
            f=f, h=h,
            Q=np.array([[0.1]]),
            R=np.array([[0.5]]),
            n_states=1,
            n_obs=1,
        )

        linear_model = LinearStateSpace(
            A=np.array([[0.9]]),
            C=np.array([[1.0]]),
            Q=np.array([[0.1]]),
            R=np.array([[0.5]]),
        )

        rng = np.random.default_rng(42)
        _, observations = linear_model.simulate(50, rng=rng)

        kf = KalmanFilter(linear_model)
        ekf = ExtendedKalmanFilter(nonlinear_model)

        kf_result = kf.filter(observations)
        ekf_result = ekf.filter(observations)

        assert_allclose(
            ekf_result.filtered_states,
            kf_result.filtered_states,
            rtol=1e-4
        )

    def test_nonlinear_system(self):
        """Test EKF on mildly nonlinear system."""
        # x_{t+1} = 0.5 * x_t + 25 * x_t / (1 + x_t^2) + noise
        # y_t = x_t^2 / 20 + noise
        def f(x, u):
            return np.array([0.5 * x[0] + 25 * x[0] / (1 + x[0]**2)])

        def h(x, u):
            return np.array([x[0]**2 / 20])

        model = NonlinearStateSpace(
            f=f, h=h,
            Q=np.array([[1.0]]),
            R=np.array([[0.1]]),
            n_states=1,
            n_obs=1,
            x0=np.array([0.1]),
            P0=np.array([[2.0]]),
        )

        rng = np.random.default_rng(42)
        true_states, observations = model.simulate(30, rng=rng)

        ekf = ExtendedKalmanFilter(model)
        result = ekf.filter(observations)

        assert isinstance(result, EKFResult)
        assert result.filtered_states.shape == (30, 1)
        assert np.isfinite(result.log_likelihood)


class TestUnscentedKalmanFilter:
    """Tests for UnscentedKalmanFilter."""

    def test_sigma_points_merwe(self):
        """Test Merwe's sigma point generation."""
        x = np.array([1.0, 2.0])
        P = np.array([[1.0, 0.5], [0.5, 2.0]])

        sigma_pts, w_m, w_c = sigma_points_merwe(x, P)

        assert sigma_pts.shape == (5, 2)  # 2n+1 points
        assert len(w_m) == 5
        assert len(w_c) == 5

        # Weights should sum to 1
        assert_allclose(np.sum(w_m), 1.0, atol=1e-10)

        # First sigma point should be the mean
        assert_allclose(sigma_pts[0], x)

        # Weighted mean should recover original mean
        weighted_mean = np.sum(w_m[:, np.newaxis] * sigma_pts, axis=0)
        assert_allclose(weighted_mean, x, atol=1e-10)

    def test_sigma_points_julier(self):
        """Test Julier's sigma point generation."""
        x = np.array([1.0, 2.0])
        P = np.array([[1.0, 0.5], [0.5, 2.0]])

        sigma_pts, w_m, w_c = sigma_points_julier(x, P, kappa=1.0)

        assert sigma_pts.shape == (5, 2)
        assert_allclose(np.sum(w_m), 1.0, atol=1e-10)

    def test_linear_system(self):
        """UKF should match KF for linear systems."""
        def f(x, u):
            return 0.9 * x

        def h(x, u):
            return x

        nonlinear_model = NonlinearStateSpace(
            f=f, h=h,
            Q=np.array([[0.1]]),
            R=np.array([[0.5]]),
            n_states=1,
            n_obs=1,
        )

        linear_model = LinearStateSpace(
            A=np.array([[0.9]]),
            C=np.array([[1.0]]),
            Q=np.array([[0.1]]),
            R=np.array([[0.5]]),
        )

        rng = np.random.default_rng(42)
        _, observations = linear_model.simulate(50, rng=rng)

        kf = KalmanFilter(linear_model)
        ukf = UnscentedKalmanFilter(nonlinear_model)

        kf_result = kf.filter(observations)
        ukf_result = ukf.filter(observations)

        assert_allclose(
            ukf_result.filtered_states,
            kf_result.filtered_states,
            rtol=0.1  # UKF may differ slightly
        )

    def test_nonlinear_system(self):
        """Test UKF on nonlinear system."""
        def f(x, u):
            return np.array([x[0] * 0.9 + 0.1 * np.sin(x[0])])

        def h(x, u):
            return np.array([x[0]**2])

        model = NonlinearStateSpace(
            f=f, h=h,
            Q=np.array([[0.1]]),
            R=np.array([[0.5]]),
            n_states=1,
            n_obs=1,
            x0=np.array([1.0]),
        )

        rng = np.random.default_rng(42)
        true_states, observations = model.simulate(30, rng=rng)

        ukf = UnscentedKalmanFilter(model)
        result = ukf.filter(observations)

        assert isinstance(result, UKFResult)
        assert result.filtered_states.shape == (30, 1)


class TestParticleFilter:
    """Tests for ParticleFilter."""

    def test_basic_filtering(self):
        """Test basic particle filter operation."""
        def f(x, u):
            return 0.9 * x

        def h(x, u):
            return x

        model = NonlinearStateSpace(
            f=f, h=h,
            Q=np.array([[0.1]]),
            R=np.array([[0.5]]),
            n_states=1,
            n_obs=1,
        )

        rng = np.random.default_rng(42)
        true_states, observations = model.simulate(30, rng=rng)

        pf = ParticleFilter(model, n_particles=500, rng=np.random.default_rng(123))
        result = pf.filter(observations)

        assert isinstance(result, ParticleFilterResult)
        assert result.filtered_states.shape == (30, 1)
        assert result.particles.shape == (500, 1)
        assert result.weights.shape == (500,)
        assert_allclose(np.sum(result.weights), 1.0, atol=1e-10)

    def test_resampling_methods(self):
        """Test different resampling methods."""
        def f(x, u):
            return 0.9 * x

        def h(x, u):
            return x

        model = NonlinearStateSpace(
            f=f, h=h,
            Q=np.array([[0.1]]),
            R=np.array([[0.5]]),
            n_states=1,
            n_obs=1,
        )

        rng = np.random.default_rng(42)
        _, observations = model.simulate(20, rng=rng)

        for method in ResamplingMethod:
            pf = ParticleFilter(
                model,
                n_particles=200,
                resampling_method=method,
                rng=np.random.default_rng(123)
            )
            result = pf.filter(observations)
            assert result.filtered_states.shape == (20, 1)

    def test_effective_sample_size(self):
        """Test ESS tracking."""
        def f(x, u):
            return 0.9 * x

        def h(x, u):
            return x

        model = NonlinearStateSpace(
            f=f, h=h,
            Q=np.array([[0.1]]),
            R=np.array([[0.5]]),
            n_states=1,
            n_obs=1,
        )

        rng = np.random.default_rng(42)
        _, observations = model.simulate(30, rng=rng)

        pf = ParticleFilter(
            model,
            n_particles=500,
            resampling_threshold=0.5,
            rng=np.random.default_rng(123)
        )
        result = pf.filter(observations)

        assert result.effective_sample_sizes.shape == (30,)
        # ESS should be positive and <= n_particles
        assert np.all(result.effective_sample_sizes > 0)
        assert np.all(result.effective_sample_sizes <= 500)

    def test_smoother(self):
        """Test backward simulation smoother."""
        def f(x, u):
            return 0.9 * x

        def h(x, u):
            return x

        model = NonlinearStateSpace(
            f=f, h=h,
            Q=np.array([[0.1]]),
            R=np.array([[0.5]]),
            n_states=1,
            n_obs=1,
        )

        rng = np.random.default_rng(42)
        _, observations = model.simulate(20, rng=rng)

        pf = ParticleFilter(model, n_particles=200, rng=np.random.default_rng(123))
        smoothed = pf.smooth(observations, n_backward_samples=50)

        assert smoothed.shape == (50, 20, 1)

    def test_nonlinear_system(self):
        """Test particle filter on mildly nonlinear system."""
        # Use a more tractable nonlinear system
        def f(x, u):
            return np.array([0.9 * x[0] + 0.1 * np.sin(x[0])])

        def h(x, u):
            return np.array([x[0] + 0.1 * x[0]**2])

        model = NonlinearStateSpace(
            f=f, h=h,
            Q=np.array([[0.1]]),
            R=np.array([[0.2]]),
            n_states=1,
            n_obs=1,
            x0=np.array([1.0]),
            P0=np.array([[1.0]]),
        )

        rng = np.random.default_rng(42)
        true_states, observations = model.simulate(30, rng=rng)

        pf = ParticleFilter(model, n_particles=1000, rng=np.random.default_rng(123))
        result = pf.filter(observations)

        # Particle filter should produce finite results
        assert np.all(np.isfinite(result.filtered_states))
        # Check that it's tracking (correlation with true states)
        corr = np.corrcoef(result.filtered_states.flatten(), true_states.flatten())[0, 1]
        assert corr > 0.5  # Good correlation for this tractable system


class TestFilterComparison:
    """Compare different filter types."""

    def test_all_filters_run(self):
        """All filters should run without errors on same problem."""
        def f(x, u):
            return 0.9 * x

        def h(x, u):
            return x

        nonlinear_model = NonlinearStateSpace(
            f=f, h=h,
            Q=np.array([[0.1]]),
            R=np.array([[0.5]]),
            n_states=1,
            n_obs=1,
        )

        linear_model = LinearStateSpace(
            A=np.array([[0.9]]),
            C=np.array([[1.0]]),
            Q=np.array([[0.1]]),
            R=np.array([[0.5]]),
        )

        rng = np.random.default_rng(42)
        _, observations = linear_model.simulate(30, rng=rng)

        # Standard Kalman
        kf = KalmanFilter(linear_model)
        kf_result = kf.filter(observations)

        # Square-root Kalman
        sqrt_kf = SquareRootKalmanFilter(linear_model)
        sqrt_result = sqrt_kf.filter(observations)

        # Extended Kalman
        ekf = ExtendedKalmanFilter(nonlinear_model)
        ekf_result = ekf.filter(observations)

        # Unscented Kalman
        ukf = UnscentedKalmanFilter(nonlinear_model)
        ukf_result = ukf.filter(observations)

        # Particle filter
        pf = ParticleFilter(nonlinear_model, n_particles=500, rng=np.random.default_rng(123))
        pf_result = pf.filter(observations)

        # All should have similar filtered states for linear system
        assert_allclose(sqrt_result.filtered_states, kf_result.filtered_states, rtol=1e-4)
        assert_allclose(ekf_result.filtered_states, kf_result.filtered_states, rtol=0.1)
        assert_allclose(ukf_result.filtered_states, kf_result.filtered_states, rtol=0.1)
        # Particle filter has more variance - check correlation instead
        corr = np.corrcoef(
            pf_result.filtered_states.flatten(),
            kf_result.filtered_states.flatten()
        )[0, 1]
        assert corr > 0.9  # High correlation with Kalman filter

    def test_log_likelihood_consistency(self):
        """Log-likelihoods should be consistent across filters."""
        def f(x, u):
            return 0.9 * x

        def h(x, u):
            return x

        nonlinear_model = NonlinearStateSpace(
            f=f, h=h,
            Q=np.array([[0.1]]),
            R=np.array([[0.5]]),
            n_states=1,
            n_obs=1,
        )

        linear_model = LinearStateSpace(
            A=np.array([[0.9]]),
            C=np.array([[1.0]]),
            Q=np.array([[0.1]]),
            R=np.array([[0.5]]),
        )

        rng = np.random.default_rng(42)
        _, observations = linear_model.simulate(50, rng=rng)

        kf = KalmanFilter(linear_model)
        ekf = ExtendedKalmanFilter(nonlinear_model)
        ukf = UnscentedKalmanFilter(nonlinear_model)

        kf_ll = kf.filter(observations).log_likelihood
        ekf_ll = ekf.filter(observations).log_likelihood
        ukf_ll = ukf.filter(observations).log_likelihood

        # Should be relatively close for linear system
        assert abs(ekf_ll - kf_ll) < 5.0
        assert abs(ukf_ll - kf_ll) < 5.0
