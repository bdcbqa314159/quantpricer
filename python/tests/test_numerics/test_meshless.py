"""
Tests for meshless RBF methods.

Tests radial basis functions, stencil computation, and RBF-FD differentiation.
"""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy import sparse

from quantpricer.numerics.pde.meshless.rbf import (
    GaussianRBF,
    MultiquadricRBF,
    InverseMultiquadricRBF,
    PolyharmonicRBF,
    RadialBasisFunction,
    get_rbf,
    estimate_shape_parameter,
)
from quantpricer.numerics.pde.meshless.stencil import (
    find_stencil,
    RBFFDWeights,
    compute_rbf_fd_weights,
    compute_differentiation_matrix,
)


# =============================================================================
# Tests for rbf.py - Radial Basis Functions
# =============================================================================


class TestGaussianRBF:
    """Tests for Gaussian RBF."""

    def test_basic_evaluation(self):
        """Test basic RBF evaluation."""
        rbf = GaussianRBF(epsilon=1.0)
        r = np.array([0.0, 1.0, 2.0])
        values = rbf(r)

        # φ(r) = exp(-ε²r²)
        expected = np.exp(-r**2)
        assert_allclose(values, expected)

    def test_name(self):
        """Test RBF name property."""
        rbf = GaussianRBF(epsilon=1.0)
        assert rbf.name == "gaussian"

    def test_at_origin(self):
        """Test φ(0) = 1."""
        rbf = GaussianRBF(epsilon=2.0)
        assert rbf(np.array([0.0]))[0] == 1.0

    def test_custom_epsilon(self):
        """Test with custom epsilon."""
        rbf = GaussianRBF(epsilon=2.0)
        r = np.array([1.0])
        expected = np.exp(-4.0)  # exp(-ε²r²) = exp(-4)
        assert_allclose(rbf(r), expected)

    def test_derivative(self):
        """Test first derivative."""
        rbf = GaussianRBF(epsilon=1.0)
        r = np.array([0.0, 1.0])
        deriv = rbf.derivative(r)

        # dφ/dr = -2ε²r exp(-ε²r²)
        expected = -2 * r * np.exp(-r**2)
        assert_allclose(deriv, expected)

    def test_derivative_at_origin(self):
        """Test derivative is zero at origin."""
        rbf = GaussianRBF(epsilon=1.5)
        deriv = rbf.derivative(np.array([0.0]))
        assert deriv[0] == 0.0

    def test_second_derivative(self):
        """Test second derivative."""
        rbf = GaussianRBF(epsilon=1.0)
        r = np.array([0.0, 1.0])
        d2 = rbf.second_derivative(r)

        # d²φ/dr² = 2ε²(2ε²r² - 1) exp(-ε²r²)
        expected = 2 * (2 * r**2 - 1) * np.exp(-r**2)
        assert_allclose(d2, expected)

    def test_protocol_conformance(self):
        """Test RBF conforms to protocol."""
        rbf = GaussianRBF(epsilon=1.0)
        assert isinstance(rbf, RadialBasisFunction)

    def test_decay(self):
        """Test exponential decay for large r."""
        rbf = GaussianRBF(epsilon=1.0)
        r_large = np.array([10.0])
        assert rbf(r_large)[0] < 1e-40


class TestMultiquadricRBF:
    """Tests for Multiquadric RBF."""

    def test_basic_evaluation(self):
        """Test basic RBF evaluation."""
        rbf = MultiquadricRBF(epsilon=1.0)
        r = np.array([0.0, 1.0, 2.0])
        values = rbf(r)

        # φ(r) = √(1 + ε²r²)
        expected = np.sqrt(1 + r**2)
        assert_allclose(values, expected)

    def test_name(self):
        """Test RBF name property."""
        rbf = MultiquadricRBF(epsilon=1.0)
        assert rbf.name == "multiquadric"

    def test_at_origin(self):
        """Test φ(0) = 1."""
        rbf = MultiquadricRBF(epsilon=1.0)
        assert rbf(np.array([0.0]))[0] == 1.0

    def test_custom_epsilon(self):
        """Test with custom epsilon."""
        rbf = MultiquadricRBF(epsilon=2.0)
        r = np.array([1.0])
        expected = np.sqrt(1 + 4)  # √(1 + ε²r²) = √5
        assert_allclose(rbf(r), expected)

    def test_derivative(self):
        """Test first derivative."""
        rbf = MultiquadricRBF(epsilon=1.0)
        r = np.array([1.0, 2.0])
        deriv = rbf.derivative(r)

        # dφ/dr = ε²r / √(1 + ε²r²)
        expected = r / np.sqrt(1 + r**2)
        assert_allclose(deriv, expected)

    def test_derivative_at_origin(self):
        """Test derivative at origin is zero."""
        rbf = MultiquadricRBF(epsilon=1.0)
        deriv = rbf.derivative(np.array([0.0]))
        assert deriv[0] == 0.0

    def test_second_derivative(self):
        """Test second derivative."""
        rbf = MultiquadricRBF(epsilon=1.0)
        r = np.array([0.0, 1.0])
        d2 = rbf.second_derivative(r)

        # d²φ/dr² = ε² / (1 + ε²r²)^(3/2)
        expected = 1.0 / (1 + r**2) ** 1.5
        assert_allclose(d2, expected)

    def test_protocol_conformance(self):
        """Test RBF conforms to protocol."""
        rbf = MultiquadricRBF(epsilon=1.0)
        assert isinstance(rbf, RadialBasisFunction)


class TestInverseMultiquadricRBF:
    """Tests for Inverse Multiquadric RBF."""

    def test_basic_evaluation(self):
        """Test basic RBF evaluation."""
        rbf = InverseMultiquadricRBF(epsilon=1.0)
        r = np.array([0.0, 1.0, 2.0])
        values = rbf(r)

        # φ(r) = 1 / √(1 + ε²r²)
        expected = 1.0 / np.sqrt(1 + r**2)
        assert_allclose(values, expected)

    def test_name(self):
        """Test RBF name property."""
        rbf = InverseMultiquadricRBF(epsilon=1.0)
        assert rbf.name == "inverse_multiquadric"

    def test_at_origin(self):
        """Test φ(0) = 1."""
        rbf = InverseMultiquadricRBF(epsilon=1.0)
        assert rbf(np.array([0.0]))[0] == 1.0

    def test_decay(self):
        """Test decay to zero."""
        rbf = InverseMultiquadricRBF(epsilon=1.0)
        r_large = np.array([100.0])
        # Should decay like 1/r
        assert rbf(r_large)[0] < 0.01

    def test_derivative(self):
        """Test first derivative."""
        rbf = InverseMultiquadricRBF(epsilon=1.0)
        r = np.array([1.0, 2.0])
        deriv = rbf.derivative(r)

        # dφ/dr = -ε²r / (1 + ε²r²)^(3/2)
        expected = -r / (1 + r**2) ** 1.5
        assert_allclose(deriv, expected)

    def test_derivative_negative(self):
        """Test derivative is negative for r > 0."""
        rbf = InverseMultiquadricRBF(epsilon=1.0)
        r = np.array([0.5, 1.0, 2.0])
        deriv = rbf.derivative(r)
        assert np.all(deriv < 0)

    def test_second_derivative(self):
        """Test second derivative."""
        rbf = InverseMultiquadricRBF(epsilon=1.0)
        r = np.array([1.0])
        d2 = rbf.second_derivative(r)

        # d²φ/dr² = ε²(2ε²r² - 1) / (1 + ε²r²)^(5/2)
        expected = (2 * r**2 - 1) / (1 + r**2) ** 2.5
        assert_allclose(d2, expected)

    def test_protocol_conformance(self):
        """Test RBF conforms to protocol."""
        rbf = InverseMultiquadricRBF(epsilon=1.0)
        assert isinstance(rbf, RadialBasisFunction)


class TestPolyharmonicRBF:
    """Tests for Polyharmonic spline RBF."""

    def test_odd_order_cubic(self):
        """Test odd order k=3 (cubic)."""
        rbf = PolyharmonicRBF(k=3)
        r = np.array([0.0, 1.0, 2.0])
        values = rbf(r)

        # φ(r) = r^3
        expected = r**3
        assert_allclose(values, expected)

    def test_odd_order_linear(self):
        """Test odd order k=1 (linear)."""
        rbf = PolyharmonicRBF(k=1)
        r = np.array([0.0, 1.0, 2.0])
        values = rbf(r)

        expected = r
        assert_allclose(values, expected)

    def test_even_order_quadratic(self):
        """Test even order k=2."""
        rbf = PolyharmonicRBF(k=2)
        r = np.array([0.5, 1.0, 2.0])
        values = rbf(r)

        # φ(r) = r^2 log(r)
        expected = r**2 * np.log(r)
        assert_allclose(values, expected, rtol=1e-10)

    def test_even_order_at_zero(self):
        """Test even order k=2 at r=0 gives 0."""
        rbf = PolyharmonicRBF(k=2)
        r = np.array([0.0])
        assert rbf(r)[0] == 0.0

    def test_name(self):
        """Test RBF name property."""
        rbf = PolyharmonicRBF(k=3)
        assert rbf.name == "polyharmonic_3"

        rbf = PolyharmonicRBF(k=5)
        assert rbf.name == "polyharmonic_5"

    def test_derivative_odd_order(self):
        """Test derivative for odd k."""
        rbf = PolyharmonicRBF(k=3)
        r = np.array([1.0, 2.0])
        deriv = rbf.derivative(r)

        # dφ/dr = 3r² for k=3
        expected = 3 * r**2
        assert_allclose(deriv, expected)

    def test_derivative_even_order(self):
        """Test derivative for even k."""
        rbf = PolyharmonicRBF(k=2)
        r = np.array([1.0, 2.0])
        deriv = rbf.derivative(r)

        # d/dr[r² log(r)] = 2r log(r) + r
        expected = 2 * r * np.log(r) + r
        assert_allclose(deriv, expected, rtol=1e-10)

    def test_second_derivative_odd_order(self):
        """Test second derivative for odd k."""
        rbf = PolyharmonicRBF(k=3)
        r = np.array([1.0, 2.0])
        d2 = rbf.second_derivative(r)

        # d²φ/dr² = 6r for k=3
        expected = 6 * r
        assert_allclose(d2, expected)

    def test_second_derivative_linear(self):
        """Test second derivative for k=1 is zero."""
        rbf = PolyharmonicRBF(k=1)
        r = np.array([0.0, 1.0, 2.0])
        d2 = rbf.second_derivative(r)
        assert_allclose(d2, np.zeros_like(r))

    def test_protocol_conformance(self):
        """Test RBF conforms to protocol."""
        rbf = PolyharmonicRBF(k=3)
        assert isinstance(rbf, RadialBasisFunction)


class TestGetRBF:
    """Tests for get_rbf factory function."""

    def test_get_gaussian(self):
        """Test getting Gaussian RBF."""
        rbf = get_rbf("gaussian", epsilon=1.5)
        assert isinstance(rbf, GaussianRBF)
        assert rbf.epsilon == 1.5

    def test_get_gaussian_aliases(self):
        """Test Gaussian aliases."""
        rbf1 = get_rbf("ga")
        rbf2 = get_rbf("rbf")
        assert isinstance(rbf1, GaussianRBF)
        assert isinstance(rbf2, GaussianRBF)

    def test_get_multiquadric(self):
        """Test getting MQ RBF."""
        rbf = get_rbf("mq", epsilon=2.0)
        assert isinstance(rbf, MultiquadricRBF)
        assert rbf.epsilon == 2.0

    def test_get_multiquadric_full_name(self):
        """Test MQ full name."""
        rbf = get_rbf("multiquadric")
        assert isinstance(rbf, MultiquadricRBF)

    def test_get_inverse_multiquadric(self):
        """Test getting IMQ RBF."""
        rbf = get_rbf("imq", epsilon=0.5)
        assert isinstance(rbf, InverseMultiquadricRBF)
        assert rbf.epsilon == 0.5

    def test_get_inverse_multiquadric_full_name(self):
        """Test IMQ full name."""
        rbf = get_rbf("inverse_multiquadric")
        assert isinstance(rbf, InverseMultiquadricRBF)

    def test_get_polyharmonic(self):
        """Test getting polyharmonic RBF."""
        rbf = get_rbf("phs", k=5)
        assert isinstance(rbf, PolyharmonicRBF)
        assert rbf.k == 5

    def test_get_polyharmonic_full_name(self):
        """Test polyharmonic full name."""
        rbf = get_rbf("polyharmonic", k=3)
        assert isinstance(rbf, PolyharmonicRBF)
        assert rbf.k == 3

    def test_unknown_rbf_raises(self):
        """Test unknown RBF raises error."""
        with pytest.raises(ValueError, match="Unknown RBF"):
            get_rbf("unknown")

    def test_case_insensitive(self):
        """Test name is case-insensitive."""
        rbf = get_rbf("GAUSSIAN")
        assert isinstance(rbf, GaussianRBF)


class TestEstimateShapeParameter:
    """Tests for shape parameter estimation."""

    def test_average_distance_1d(self):
        """Test average distance method in 1D."""
        nodes = np.linspace(0, 1, 11).reshape(-1, 1)  # 10 segments
        eps = estimate_shape_parameter(nodes, method="average_distance")

        # Average spacing is 0.1, so eps ≈ 0.8/0.1 = 8
        assert 5 < eps < 15

    def test_average_distance_2d(self):
        """Test average distance method in 2D."""
        # Grid of nodes
        x = np.linspace(0, 1, 5)
        y = np.linspace(0, 1, 5)
        xx, yy = np.meshgrid(x, y)
        nodes = np.column_stack([xx.ravel(), yy.ravel()])

        eps = estimate_shape_parameter(nodes)
        assert eps > 0
        assert np.isfinite(eps)

    def test_fill_distance_method(self):
        """Test fill distance method."""
        np.random.seed(42)
        nodes = np.random.rand(50, 2)
        eps = estimate_shape_parameter(nodes, method="fill_distance")

        assert eps > 0
        assert np.isfinite(eps)

    def test_single_node(self):
        """Test with single node returns default."""
        nodes = np.array([[0.5, 0.5]])
        eps = estimate_shape_parameter(nodes)
        assert eps == 1.0

    def test_unknown_method_raises(self):
        """Test unknown method raises error."""
        nodes = np.array([[0, 0], [1, 0], [0, 1]])
        with pytest.raises(ValueError, match="Unknown method"):
            estimate_shape_parameter(nodes, method="unknown")


# =============================================================================
# Tests for stencil.py - RBF-FD Stencil Computation
# =============================================================================


class TestFindStencil:
    """Tests for stencil finding."""

    def test_basic_stencil(self):
        """Test finding k nearest neighbors."""
        nodes = np.array([
            [0.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
            [1.0, 1.0],
            [0.5, 0.5],
        ])

        stencil = find_stencil(nodes, center_idx=4, stencil_size=3)

        assert len(stencil) == 3
        assert 4 in stencil  # Center included

    def test_stencil_includes_center(self):
        """Test stencil always includes center node."""
        nodes = np.linspace(0, 1, 10).reshape(-1, 1)

        for i in range(10):
            stencil = find_stencil(nodes, center_idx=i, stencil_size=3)
            assert i in stencil

    def test_stencil_size(self):
        """Test correct stencil size returned."""
        nodes = np.random.rand(20, 2)

        for size in [3, 5, 7]:
            stencil = find_stencil(nodes, center_idx=0, stencil_size=size)
            assert len(stencil) == size

    def test_with_prebuilt_tree(self):
        """Test with pre-built KDTree."""
        from scipy.spatial import KDTree

        nodes = np.random.rand(20, 2)
        tree = KDTree(nodes)

        stencil = find_stencil(nodes, center_idx=5, stencil_size=4, tree=tree)
        assert len(stencil) == 4
        assert 5 in stencil


class TestRBFFDWeights:
    """Tests for RBFFDWeights container."""

    def test_basic_creation(self):
        """Test basic creation."""
        weights = RBFFDWeights(
            center_idx=0,
            stencil_indices=np.array([0, 1, 2]),
            weights_value=np.array([1.0, 0.0, 0.0]),
            weights_dx=np.array([0.0, 0.5, -0.5]),
            weights_dxx=np.array([-2.0, 1.0, 1.0]),
        )

        assert weights.center_idx == 0
        assert len(weights.stencil_indices) == 3
        assert weights.weights_dy is None

    def test_2d_weights(self):
        """Test 2D weights with dy, dyy, dxy."""
        weights = RBFFDWeights(
            center_idx=0,
            stencil_indices=np.array([0, 1, 2, 3]),
            weights_value=np.array([1.0, 0.0, 0.0, 0.0]),
            weights_dx=np.array([0.0, 0.5, -0.5, 0.0]),
            weights_dxx=np.array([-2.0, 1.0, 1.0, 0.0]),
            weights_dy=np.array([0.0, 0.0, 0.0, 0.5]),
            weights_dyy=np.array([0.0, 0.0, 0.0, 1.0]),
            weights_dxy=np.array([0.0, 0.0, 0.0, 0.25]),
        )

        assert weights.weights_dy is not None
        assert len(weights.weights_dy) == 4


class TestComputeRBFFDWeights:
    """Tests for computing RBF-FD weights."""

    def test_1d_weights(self):
        """Test 1D weight computation."""
        nodes = np.linspace(0, 1, 5).reshape(-1, 1)
        rbf = GaussianRBF(epsilon=1.0)
        stencil = np.array([1, 2, 3])  # Center at node 2

        weights = compute_rbf_fd_weights(nodes, 2, stencil, rbf)

        assert len(weights.weights_value) == 3
        assert len(weights.weights_dx) == 3
        assert len(weights.weights_dxx) == 3
        assert weights.weights_dy is None

    def test_2d_weights(self):
        """Test 2D weight computation."""
        nodes = np.array([
            [0.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
            [1.0, 1.0],
            [0.5, 0.5],
        ])
        rbf = GaussianRBF(epsilon=0.5)
        stencil = np.array([0, 1, 2, 3, 4])

        weights = compute_rbf_fd_weights(nodes, 4, stencil, rbf)

        assert len(weights.weights_value) == 5
        assert weights.weights_dy is not None
        assert weights.weights_dyy is not None
        assert weights.weights_dxy is not None

    def test_identity_weights_sum_to_one(self):
        """Test identity weights sum to approximately 1."""
        nodes = np.linspace(0, 1, 11).reshape(-1, 1)
        rbf = PolyharmonicRBF(k=3)
        stencil = np.array([4, 5, 6])

        weights = compute_rbf_fd_weights(nodes, 5, stencil, rbf, poly_degree=1)

        # Identity weights should sum to ~1
        assert_allclose(np.sum(weights.weights_value), 1.0, rtol=1e-6)

    def test_with_multiquadric(self):
        """Test with multiquadric RBF."""
        nodes = np.linspace(0, 1, 5).reshape(-1, 1)
        rbf = MultiquadricRBF(epsilon=1.0)
        stencil = np.array([1, 2, 3])

        weights = compute_rbf_fd_weights(nodes, 2, stencil, rbf)

        assert np.all(np.isfinite(weights.weights_dx))
        assert np.all(np.isfinite(weights.weights_dxx))

    def test_with_polyharmonic(self):
        """Test with polyharmonic RBF."""
        nodes = np.linspace(0, 1, 7).reshape(-1, 1)
        rbf = PolyharmonicRBF(k=3)
        stencil = np.array([2, 3, 4])

        weights = compute_rbf_fd_weights(nodes, 3, stencil, rbf, poly_degree=1)

        assert np.all(np.isfinite(weights.weights_dx))

    def test_different_poly_degrees(self):
        """Test different polynomial augmentation degrees."""
        nodes = np.linspace(0, 1, 9).reshape(-1, 1)
        rbf = GaussianRBF(epsilon=1.0)
        stencil = np.array([3, 4, 5])

        for degree in [0, 1, 2]:
            weights = compute_rbf_fd_weights(nodes, 4, stencil, rbf, poly_degree=degree)
            assert np.all(np.isfinite(weights.weights_dx))

    def test_2d_poly_degree_0(self):
        """Test 2D weights with poly_degree=0."""
        nodes = np.array([
            [0.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
            [1.0, 1.0],
            [0.5, 0.5],
        ])
        rbf = GaussianRBF(epsilon=0.5)
        stencil = np.array([0, 1, 2, 3, 4])

        weights = compute_rbf_fd_weights(nodes, 4, stencil, rbf, poly_degree=0)
        assert len(weights.weights_value) == 5
        assert weights.weights_dy is not None

    def test_2d_poly_degree_2(self):
        """Test 2D weights with poly_degree=2 for full coverage."""
        nodes = np.array([
            [0.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
            [1.0, 1.0],
            [0.5, 0.5],
            [0.25, 0.25],
            [0.75, 0.75],
        ])
        rbf = GaussianRBF(epsilon=0.5)
        stencil = np.arange(7)

        weights = compute_rbf_fd_weights(nodes, 4, stencil, rbf, poly_degree=2)
        assert len(weights.weights_value) == 7
        assert weights.weights_dxy is not None

    def test_3d_weights(self):
        """Test 3D weight computation (dim > 2)."""
        # Create simple 3D nodes
        nodes = np.array([
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.5, 0.5, 0.5],
        ])
        rbf = GaussianRBF(epsilon=0.5)
        stencil = np.arange(5)

        weights = compute_rbf_fd_weights(nodes, 4, stencil, rbf, poly_degree=0)
        assert len(weights.weights_value) == 5
        assert weights.weights_dy is not None

    def test_1d_poly_degree_0(self):
        """Test 1D weights with poly_degree=0."""
        nodes = np.linspace(0, 1, 7).reshape(-1, 1)
        rbf = GaussianRBF(epsilon=1.0)
        stencil = np.array([2, 3, 4])

        weights = compute_rbf_fd_weights(nodes, 3, stencil, rbf, poly_degree=0)
        assert len(weights.weights_value) == 3
        assert weights.weights_dy is None  # 1D case

    def test_center_node_included(self):
        """Test weights when center node has r=0."""
        # Create nodes where center is included in stencil
        nodes = np.array([
            [0.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
            [0.5, 0.5],  # center
        ])
        rbf = GaussianRBF(epsilon=1.0)
        stencil = np.array([0, 1, 2, 3])

        weights = compute_rbf_fd_weights(nodes, 3, stencil, rbf, poly_degree=1)
        # Should handle r=0 case without NaN
        assert np.all(np.isfinite(weights.weights_dx))
        assert np.all(np.isfinite(weights.weights_dxx))


class TestComputeDifferentiationMatrix:
    """Tests for sparse differentiation matrix computation."""

    def test_basic_matrix(self):
        """Test basic differentiation matrix."""
        nodes = np.linspace(0, 1, 10).reshape(-1, 1)
        rbf = GaussianRBF(epsilon=1.0)

        D = compute_differentiation_matrix(
            nodes, stencil_size=3, rbf=rbf, derivative="dx"
        )

        assert D.shape == (10, 10)
        assert sparse.issparse(D)

    def test_matrix_sparsity(self):
        """Test matrix is sparse with expected pattern."""
        nodes = np.linspace(0, 1, 20).reshape(-1, 1)
        rbf = GaussianRBF(epsilon=1.0)

        D = compute_differentiation_matrix(nodes, stencil_size=5, rbf=rbf)

        # Each row should have exactly stencil_size nonzeros
        assert D.nnz == 20 * 5

    def test_value_derivative(self):
        """Test 'value' derivative (identity)."""
        nodes = np.linspace(0, 1, 10).reshape(-1, 1)
        rbf = PolyharmonicRBF(k=3)

        D = compute_differentiation_matrix(
            nodes, stencil_size=5, rbf=rbf, derivative="value", poly_degree=1
        )

        # D * f should approximate f
        f = nodes.ravel() ** 2
        result = D @ f
        # Should be close to f
        assert_allclose(result, f, rtol=0.1)

    def test_dx_derivative_linear(self):
        """Test dx derivative on linear function."""
        nodes = np.linspace(0, 1, 15).reshape(-1, 1)
        rbf = PolyharmonicRBF(k=3)

        D = compute_differentiation_matrix(
            nodes, stencil_size=5, rbf=rbf, derivative="dx", poly_degree=1
        )

        # f(x) = x, f'(x) = 1
        f = nodes.ravel()
        result = D @ f
        # Interior points should be close to 1
        assert_allclose(result[2:-2], np.ones(11), rtol=0.1)

    def test_dxx_derivative(self):
        """Test dxx (second derivative) matrix."""
        nodes = np.linspace(0, 1, 10).reshape(-1, 1)
        rbf = GaussianRBF(epsilon=1.0)

        D = compute_differentiation_matrix(nodes, stencil_size=5, rbf=rbf, derivative="dxx")

        assert D.shape == (10, 10)
        assert sparse.issparse(D)

    def test_2d_derivatives(self):
        """Test 2D derivatives."""
        # Create 2D grid
        x = np.linspace(0, 1, 5)
        y = np.linspace(0, 1, 5)
        xx, yy = np.meshgrid(x, y)
        nodes = np.column_stack([xx.ravel(), yy.ravel()])

        rbf = GaussianRBF(epsilon=0.5)

        for deriv in ["dx", "dxx", "dy", "dyy", "dxy"]:
            D = compute_differentiation_matrix(
                nodes, stencil_size=9, rbf=rbf, derivative=deriv
            )
            assert D.shape == (25, 25)
            assert sparse.issparse(D)

    def test_unknown_derivative_raises(self):
        """Test unknown derivative raises error."""
        nodes = np.linspace(0, 1, 10).reshape(-1, 1)
        rbf = GaussianRBF(epsilon=1.0)

        with pytest.raises(ValueError, match="Unknown derivative"):
            compute_differentiation_matrix(nodes, stencil_size=3, rbf=rbf, derivative="unknown")


# =============================================================================
# Integration tests
# =============================================================================


class TestMeshlessIntegration:
    """Integration tests for meshless methods."""

    def test_polynomial_exactness(self):
        """Test polynomial exactness property."""
        # RBF-FD with poly_degree=1 should exactly differentiate linear functions
        nodes = np.linspace(0, 2, 21).reshape(-1, 1)
        rbf = PolyharmonicRBF(k=3)

        D = compute_differentiation_matrix(
            nodes, stencil_size=5, rbf=rbf, derivative="dx", poly_degree=1
        )

        # f(x) = 2x + 1, f'(x) = 2
        f = 2 * nodes.ravel() + 1
        result = D @ f

        # All interior points should be exactly 2
        assert_allclose(result[2:-2], 2 * np.ones(17), rtol=1e-6)

    def test_different_rbf_consistency(self):
        """Test different RBFs give similar results."""
        nodes = np.linspace(0, 1, 15).reshape(-1, 1)

        rbfs = [
            GaussianRBF(epsilon=2.0),
            MultiquadricRBF(epsilon=2.0),
            PolyharmonicRBF(k=3),
        ]

        # Test on f(x) = sin(πx), f'(x) = π cos(πx)
        f = np.sin(np.pi * nodes.ravel())
        true_deriv = np.pi * np.cos(np.pi * nodes.ravel())

        for rbf in rbfs:
            D = compute_differentiation_matrix(
                nodes, stencil_size=5, rbf=rbf, derivative="dx", poly_degree=1
            )
            result = D @ f
            # Check interior points are reasonable
            error = np.abs(result[3:-3] - true_deriv[3:-3])
            assert np.max(error) < 0.5  # Reasonable accuracy

    def test_2d_laplacian(self):
        """Test 2D Laplacian matrix construction."""
        # Create 2D grid
        n = 8
        x = np.linspace(0, 1, n)
        y = np.linspace(0, 1, n)
        xx, yy = np.meshgrid(x, y)
        nodes = np.column_stack([xx.ravel(), yy.ravel()])

        rbf = PolyharmonicRBF(k=3)

        Dxx = compute_differentiation_matrix(
            nodes, stencil_size=9, rbf=rbf, derivative="dxx", poly_degree=2
        )
        Dyy = compute_differentiation_matrix(
            nodes, stencil_size=9, rbf=rbf, derivative="dyy", poly_degree=2
        )

        # Laplacian should be constructible
        L = Dxx + Dyy

        assert L.shape == (64, 64)
        assert sparse.issparse(L)
        # Check matrix has reasonable entries (not NaN or inf)
        assert np.all(np.isfinite(L.toarray()))


# =============================================================================
# Tests for RBF-FD Solver
# =============================================================================


from quantpricer.numerics.pde.meshless.rbf_fd_solver import (
    RBFFDResult,
    RBFFDSolver1D,
    get_default_rbffd_solver,
)


class TestRBFFDResult:
    """Tests for RBFFDResult dataclass."""

    def test_basic_creation(self):
        """Test creating a result object."""
        result = RBFFDResult(price=10.5)
        assert result.price == 10.5
        assert result.delta is None
        assert result.gamma is None

    def test_npv_alias(self):
        """Test npv property is alias for price."""
        result = RBFFDResult(price=10.5)
        assert result.npv == 10.5

    def test_with_greeks(self):
        """Test creating result with Greeks."""
        result = RBFFDResult(price=10.5, delta=0.5, gamma=0.02)
        assert result.delta == 0.5
        assert result.gamma == 0.02

    def test_with_solution(self):
        """Test creating result with full solution."""
        nodes = np.linspace(0, 1, 10)
        solution = np.random.randn(10)
        result = RBFFDResult(
            price=10.5, solution=solution, nodes=nodes,
            n_nodes=10, stencil_size=5
        )
        assert result.n_nodes == 10
        assert result.stencil_size == 5
        assert len(result.nodes) == 10


class TestRBFFDSolver1D:
    """Tests for RBFFDSolver1D solver."""

    def test_basic_creation(self):
        """Test solver creation with defaults."""
        solver = RBFFDSolver1D()
        assert solver.n_nodes == 100
        assert solver.n_time == 100
        assert solver.stencil_size == 5
        assert solver.theta == 0.5

    def test_custom_parameters(self):
        """Test solver with custom parameters."""
        solver = RBFFDSolver1D(
            n_nodes=50, n_time=50, stencil_size=7,
            theta=1.0, rbf_type="gaussian"
        )
        assert solver.n_nodes == 50
        assert solver.stencil_size == 7
        assert solver.theta == 1.0
        assert solver.rbf_type == "gaussian"

    def test_validation_n_nodes(self):
        """Test validation rejects too few nodes."""
        with pytest.raises(ValueError, match="at least 10"):
            RBFFDSolver1D(n_nodes=5)

    def test_validation_stencil_size(self):
        """Test validation rejects too small stencil."""
        with pytest.raises(ValueError, match="at least 3"):
            RBFFDSolver1D(stencil_size=2)

    def test_validation_stencil_exceeds_nodes(self):
        """Test stencil cannot exceed nodes."""
        with pytest.raises(ValueError, match="cannot exceed"):
            RBFFDSolver1D(n_nodes=20, stencil_size=25)

    def test_european_call_positive_price(self):
        """Test European call has positive price."""
        solver = RBFFDSolver1D(n_nodes=50, n_time=50, stencil_size=5)
        result = solver.price_european(
            spot=100, strike=100, maturity=1.0,
            volatility=0.2, rate=0.05, is_call=True
        )
        assert result.price > 0

    def test_european_put_positive_price(self):
        """Test European put has positive price."""
        solver = RBFFDSolver1D(n_nodes=50, n_time=50, stencil_size=5)
        result = solver.price_european(
            spot=100, strike=100, maturity=1.0,
            volatility=0.2, rate=0.05, is_call=False
        )
        assert result.price > 0

    def test_european_call_itm_higher_than_otm(self):
        """Test ITM call is more expensive than OTM."""
        solver = RBFFDSolver1D(n_nodes=50, n_time=50)
        result_itm = solver.price_european(
            spot=120, strike=100, maturity=1.0,
            volatility=0.2, rate=0.05, is_call=True
        )
        result_otm = solver.price_european(
            spot=80, strike=100, maturity=1.0,
            volatility=0.2, rate=0.05, is_call=True
        )
        assert result_itm.price > result_otm.price

    def test_european_returns_greeks(self):
        """Test European pricing returns Greeks."""
        solver = RBFFDSolver1D(n_nodes=50, n_time=50)
        result = solver.price_european(
            spot=100, strike=100, maturity=1.0,
            volatility=0.2, rate=0.05, is_call=True
        )
        assert result.delta is not None
        assert result.gamma is not None
        # Call delta should be positive
        assert result.delta > 0
        # Gamma should be positive
        assert result.gamma > 0

    def test_american_put_positive_price(self):
        """Test American put has positive price."""
        solver = RBFFDSolver1D(n_nodes=50, n_time=50)
        result = solver.price_american(
            spot=100, strike=100, maturity=1.0,
            volatility=0.2, rate=0.05, is_call=False
        )
        assert result.price > 0

    def test_american_put_geq_european(self):
        """Test American put >= European put."""
        solver = RBFFDSolver1D(n_nodes=50, n_time=50)
        result_american = solver.price_american(
            spot=100, strike=110, maturity=1.0,
            volatility=0.3, rate=0.05, is_call=False
        )
        result_european = solver.price_european(
            spot=100, strike=110, maturity=1.0,
            volatility=0.3, rate=0.05, is_call=False
        )
        # American should be >= European (early exercise premium)
        assert result_american.price >= result_european.price * 0.99

    def test_uniform_node_distribution(self):
        """Test uniform node distribution."""
        solver = RBFFDSolver1D(n_nodes=50, node_distribution="uniform")
        result = solver.price_european(
            spot=100, strike=100, maturity=1.0,
            volatility=0.2, rate=0.05, is_call=True
        )
        assert result.price > 0
        # Check nodes are uniformly spaced
        diffs = np.diff(result.nodes)
        assert_allclose(diffs, diffs[0], rtol=1e-10)

    def test_clustered_node_distribution(self):
        """Test clustered node distribution."""
        solver = RBFFDSolver1D(n_nodes=50, node_distribution="clustered")
        result = solver.price_european(
            spot=100, strike=100, maturity=1.0,
            volatility=0.2, rate=0.05, is_call=True
        )
        assert result.price > 0
        # Check nodes are not uniformly spaced
        diffs = np.diff(result.nodes)
        assert not np.allclose(diffs, diffs[0])

    def test_invalid_node_distribution(self):
        """Test unknown node distribution raises error."""
        solver = RBFFDSolver1D(node_distribution="unknown")
        with pytest.raises(ValueError, match="Unknown node distribution"):
            solver.price_european(
                spot=100, strike=100, maturity=1.0,
                volatility=0.2, rate=0.05, is_call=True
            )

    def test_gaussian_rbf_type(self):
        """Test with Gaussian RBF."""
        solver = RBFFDSolver1D(n_nodes=50, rbf_type="gaussian")
        result = solver.price_european(
            spot=100, strike=100, maturity=1.0,
            volatility=0.2, rate=0.05, is_call=True
        )
        assert result.price > 0

    def test_mq_rbf_type(self):
        """Test with multiquadric RBF."""
        solver = RBFFDSolver1D(n_nodes=50, rbf_type="mq")
        result = solver.price_european(
            spot=100, strike=100, maturity=1.0,
            volatility=0.2, rate=0.05, is_call=True
        )
        assert result.price > 0

    def test_imq_rbf_type(self):
        """Test with inverse multiquadric RBF."""
        solver = RBFFDSolver1D(n_nodes=50, rbf_type="imq")
        result = solver.price_european(
            spot=100, strike=100, maturity=1.0,
            volatility=0.2, rate=0.05, is_call=True
        )
        assert result.price > 0

    def test_invalid_rbf_type(self):
        """Test unknown RBF type raises error."""
        solver = RBFFDSolver1D(rbf_type="unknown")
        with pytest.raises(ValueError, match="Unknown RBF type"):
            solver.price_european(
                spot=100, strike=100, maturity=1.0,
                volatility=0.2, rate=0.05, is_call=True
            )

    def test_with_dividend(self):
        """Test pricing with dividend yield."""
        solver = RBFFDSolver1D(n_nodes=50, n_time=50)
        result_no_div = solver.price_european(
            spot=100, strike=100, maturity=1.0,
            volatility=0.2, rate=0.05, dividend=0.0, is_call=True
        )
        result_with_div = solver.price_european(
            spot=100, strike=100, maturity=1.0,
            volatility=0.2, rate=0.05, dividend=0.02, is_call=True
        )
        # Call with dividend should be cheaper
        assert result_with_div.price < result_no_div.price

    def test_explicit_time_stepping(self):
        """Test explicit time stepping (theta=0)."""
        # Need more time steps for stability
        solver = RBFFDSolver1D(n_nodes=30, n_time=500, theta=0.0)
        result = solver.price_european(
            spot=100, strike=100, maturity=0.5,
            volatility=0.2, rate=0.05, is_call=True
        )
        assert result.price > 0

    def test_implicit_time_stepping(self):
        """Test implicit time stepping (theta=1)."""
        solver = RBFFDSolver1D(n_nodes=50, n_time=50, theta=1.0)
        result = solver.price_european(
            spot=100, strike=100, maturity=1.0,
            volatility=0.2, rate=0.05, is_call=True
        )
        assert result.price > 0


class TestGetDefaultRBFFDSolver:
    """Tests for get_default_rbffd_solver factory function."""

    def test_default_parameters(self):
        """Test factory with default parameters."""
        solver = get_default_rbffd_solver()
        assert solver.n_nodes == 100
        assert solver.stencil_size == 5

    def test_custom_parameters(self):
        """Test factory with custom parameters."""
        solver = get_default_rbffd_solver(n_nodes=200, stencil_size=7)
        assert solver.n_nodes == 200
        assert solver.stencil_size == 7


# =============================================================================
# Tests for Basket Option Pricer
# =============================================================================


from quantpricer.numerics.pde.meshless.basket_option import (
    BasketOptionResult,
    BasketOptionPricer,
    generate_nodes_2d,
    find_boundary_nodes,
    compute_rbf_fd_weights_2d,
    get_default_basket_pricer,
)


class TestBasketOptionResult:
    """Tests for BasketOptionResult dataclass."""

    def test_basic_creation(self):
        """Test creating a result object."""
        result = BasketOptionResult(price=15.0)
        assert result.price == 15.0
        assert result.deltas is None

    def test_npv_alias(self):
        """Test npv property is alias for price."""
        result = BasketOptionResult(price=15.0)
        assert result.npv == 15.0

    def test_with_deltas(self):
        """Test creating result with deltas."""
        deltas = np.array([0.4, 0.3])
        result = BasketOptionResult(price=15.0, deltas=deltas, n_nodes=500)
        assert result.n_nodes == 500
        assert len(result.deltas) == 2


class TestGenerateNodes2D:
    """Tests for generate_nodes_2d function."""

    def test_correct_shape(self):
        """Test nodes have correct shape."""
        nodes = generate_nodes_2d(0, 1, 0, 1, n_nodes=100)
        assert nodes.shape == (100, 2)

    def test_within_bounds(self):
        """Test nodes are within domain bounds."""
        nodes = generate_nodes_2d(-1, 1, -0.5, 0.5, n_nodes=200)
        assert np.all(nodes[:, 0] >= -1) and np.all(nodes[:, 0] <= 1)
        assert np.all(nodes[:, 1] >= -0.5) and np.all(nodes[:, 1] <= 0.5)

    def test_reproducibility(self):
        """Test same seed gives same nodes."""
        nodes1 = generate_nodes_2d(0, 1, 0, 1, n_nodes=50, seed=42)
        nodes2 = generate_nodes_2d(0, 1, 0, 1, n_nodes=50, seed=42)
        assert_allclose(nodes1, nodes2)

    def test_different_seeds(self):
        """Test different seeds give different nodes."""
        nodes1 = generate_nodes_2d(0, 1, 0, 1, n_nodes=50, seed=42)
        nodes2 = generate_nodes_2d(0, 1, 0, 1, n_nodes=50, seed=123)
        assert not np.allclose(nodes1, nodes2)


class TestFindBoundaryNodes:
    """Tests for find_boundary_nodes function."""

    def test_identifies_boundary(self):
        """Test boundary nodes are identified."""
        nodes = np.array([
            [0.0, 0.5],   # Left boundary
            [1.0, 0.5],   # Right boundary
            [0.5, 0.0],   # Bottom boundary
            [0.5, 1.0],   # Top boundary
            [0.5, 0.5],   # Interior
        ])
        boundary_idx, interior_idx = find_boundary_nodes(nodes, 0, 1, 0, 1, tol=0.05)
        assert len(boundary_idx) == 4
        assert len(interior_idx) == 1
        assert 4 in interior_idx

    def test_all_interior(self):
        """Test all nodes interior when far from boundary."""
        nodes = np.array([
            [0.5, 0.5],
            [0.4, 0.6],
            [0.6, 0.4],
        ])
        boundary_idx, interior_idx = find_boundary_nodes(nodes, 0, 1, 0, 1, tol=0.05)
        assert len(boundary_idx) == 0
        assert len(interior_idx) == 3


class TestComputeRBFFDWeights2D:
    """Tests for compute_rbf_fd_weights_2d function."""

    def test_weights_returned(self):
        """Test weights are returned."""
        center = np.array([0.5, 0.5])
        stencil = np.array([
            [0.5, 0.5],  # Center
            [0.4, 0.5],
            [0.6, 0.5],
            [0.5, 0.4],
            [0.5, 0.6],
        ])
        w_dx1, w_dx2, w_dx1x1, w_dx2x2, w_dx1x2 = compute_rbf_fd_weights_2d(
            center, stencil
        )
        assert len(w_dx1) == 5
        assert len(w_dx2) == 5
        assert len(w_dx1x1) == 5
        assert len(w_dx2x2) == 5
        assert len(w_dx1x2) == 5

    def test_finite_weights(self):
        """Test weights are finite."""
        center = np.array([0.0, 0.0])
        stencil = np.array([
            [0.0, 0.0],
            [0.1, 0.0],
            [-0.1, 0.0],
            [0.0, 0.1],
            [0.0, -0.1],
            [0.1, 0.1],
        ])
        weights = compute_rbf_fd_weights_2d(center, stencil)
        for w in weights:
            assert np.all(np.isfinite(w))


class TestBasketOptionPricer:
    """Tests for BasketOptionPricer."""

    def test_basic_creation(self):
        """Test pricer creation with defaults."""
        pricer = BasketOptionPricer()
        assert pricer.n_nodes == 500
        assert pricer.stencil_size == 15
        assert pricer.theta == 0.5

    def test_custom_parameters(self):
        """Test pricer with custom parameters."""
        pricer = BasketOptionPricer(
            n_nodes=200, n_time_steps=50, stencil_size=10
        )
        assert pricer.n_nodes == 200
        assert pricer.n_time_steps == 50

    def test_european_call_positive_price(self):
        """Test European basket call has positive price."""
        pricer = BasketOptionPricer(n_nodes=200, n_time_steps=50, stencil_size=10)
        result = pricer.price_european(
            spots=[100, 100],
            weights=[0.5, 0.5],
            strike=100,
            maturity=1.0,
            volatilities=[0.2, 0.2],
            correlation=0.5,
            rate=0.05,
            is_call=True,
        )
        assert result.price > 0

    def test_european_put_positive_price(self):
        """Test European basket put has positive price."""
        pricer = BasketOptionPricer(n_nodes=200, n_time_steps=50, stencil_size=10)
        result = pricer.price_european(
            spots=[100, 100],
            weights=[0.5, 0.5],
            strike=100,
            maturity=1.0,
            volatilities=[0.2, 0.2],
            correlation=0.5,
            rate=0.05,
            is_call=False,
        )
        assert result.price > 0

    def test_wrong_number_of_assets_raises(self):
        """Test error for wrong number of assets."""
        pricer = BasketOptionPricer(n_nodes=100)
        with pytest.raises(ValueError, match="exactly 2 assets"):
            pricer.price_european(
                spots=[100, 100, 100],  # 3 assets
                weights=[0.33, 0.33, 0.34],
                strike=100,
                maturity=1.0,
                volatilities=[0.2, 0.2, 0.2],
                correlation=0.5,
                rate=0.05,
                is_call=True,
            )

    def test_with_dividends(self):
        """Test pricing with dividend yields."""
        pricer = BasketOptionPricer(n_nodes=200, n_time_steps=50)
        result = pricer.price_european(
            spots=[100, 100],
            weights=[0.5, 0.5],
            strike=100,
            maturity=1.0,
            volatilities=[0.2, 0.2],
            correlation=0.5,
            rate=0.05,
            dividends=[0.02, 0.01],
            is_call=True,
        )
        assert result.price > 0

    def test_higher_correlation_different_price(self):
        """Test different correlations give different prices."""
        pricer = BasketOptionPricer(n_nodes=200, n_time_steps=50)
        result_low_corr = pricer.price_european(
            spots=[100, 100],
            weights=[0.5, 0.5],
            strike=100,
            maturity=1.0,
            volatilities=[0.3, 0.3],
            correlation=0.0,
            rate=0.05,
            is_call=True,
        )
        result_high_corr = pricer.price_european(
            spots=[100, 100],
            weights=[0.5, 0.5],
            strike=100,
            maturity=1.0,
            volatilities=[0.3, 0.3],
            correlation=0.9,
            rate=0.05,
            is_call=True,
        )
        # Higher correlation typically means higher basket option price
        # (less diversification benefit)
        assert result_low_corr.price != result_high_corr.price


class TestGetDefaultBasketPricer:
    """Tests for get_default_basket_pricer factory function."""

    def test_default_parameters(self):
        """Test factory with default parameters."""
        pricer = get_default_basket_pricer()
        assert pricer.n_nodes == 500
        assert pricer.n_time_steps == 100

    def test_custom_parameters(self):
        """Test factory with custom parameters."""
        pricer = get_default_basket_pricer(n_nodes=300, n_time_steps=75)
        assert pricer.n_nodes == 300
        assert pricer.n_time_steps == 75
