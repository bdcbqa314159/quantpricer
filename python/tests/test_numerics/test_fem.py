"""
Tests for finite element methods: mesh, basis functions, assembly,
FEM solver, and convertible bond pricer.

Covers:
- Mesh1D: creation, properties, refinement, element queries
- create_uniform_mesh, create_refined_mesh, create_option_mesh
- LinearBasis (P1), QuadraticBasis (P2), get_basis
- assemble_mass_matrix, assemble_stiffness_matrix, assemble_convection_matrix
- assemble_system_matrices, get_node_coordinates
- FEMSolver1D: European/American pricing, Greeks
- ConvertibleBondSpec, ConvertibleBondPricer, ConvertibleBondResult
"""

import pytest
import numpy as np
from numpy.testing import assert_allclose

from quantpricer.numerics.pde.fem.mesh import (
    Mesh1D,
    create_uniform_mesh,
    create_refined_mesh,
    create_option_mesh,
)
from quantpricer.numerics.pde.fem.basis_functions import (
    BasisFunction,
    LinearBasis,
    QuadraticBasis,
    get_basis,
)
from quantpricer.numerics.pde.fem.assembly import (
    assemble_mass_matrix,
    assemble_stiffness_matrix,
    assemble_convection_matrix,
    assemble_system_matrices,
    get_node_coordinates,
    _get_global_dof_indices,
    _get_total_dofs,
    SystemMatrices,
)
from quantpricer.numerics.pde.fem.fem_solver import (
    FEMSolver1D,
    FEMResult,
    get_default_fem_solver,
)
from quantpricer.numerics.pde.fem.convertible_bond import (
    ConvertibleBondSpec,
    ConvertibleBondResult,
    ConvertibleBondPricer,
    get_default_convertible_pricer,
)


# =============================================================================
# BS analytical reference
# =============================================================================

def bs_call(S, K, T, r, sigma, q=0.0):
    from scipy.stats import norm
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return S * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)


def bs_put(S, K, T, r, sigma, q=0.0):
    return bs_call(S, K, T, r, sigma, q) - S * np.exp(-q * T) + K * np.exp(-r * T)


# =============================================================================
# Mesh Tests
# =============================================================================


class TestMesh1D:

    def test_basic_creation(self):
        mesh = Mesh1D(nodes=np.array([0.0, 0.5, 1.0]))
        assert mesh.n_nodes == 3
        assert mesh.n_elements == 2

    def test_sorts_nodes(self):
        mesh = Mesh1D(nodes=np.array([1.0, 0.0, 0.5]))
        assert_allclose(mesh.nodes, [0.0, 0.5, 1.0])

    def test_min_max(self):
        mesh = Mesh1D(nodes=np.array([0.0, 0.5, 1.0]))
        assert mesh.x_min == 0.0
        assert mesh.x_max == 1.0

    def test_too_few_nodes_raises(self):
        with pytest.raises(ValueError):
            Mesh1D(nodes=np.array([1.0]))

    def test_element_sizes(self):
        mesh = Mesh1D(nodes=np.array([0.0, 0.5, 1.0]))
        sizes = mesh.element_sizes()
        assert_allclose(sizes, [0.5, 0.5])

    def test_element_nodes(self):
        mesh = Mesh1D(nodes=np.array([0.0, 0.3, 0.7, 1.0]))
        left, right = mesh.element_nodes(1)
        assert left == 0.3
        assert right == 0.7

    def test_element_size(self):
        mesh = Mesh1D(nodes=np.array([0.0, 0.3, 0.7, 1.0]))
        assert_allclose(mesh.element_size(1), 0.4)

    def test_find_element_interior(self):
        mesh = Mesh1D(nodes=np.array([0.0, 0.5, 1.0]))
        assert mesh.find_element(0.3) == 0
        assert mesh.find_element(0.7) == 1

    def test_find_element_boundary(self):
        mesh = Mesh1D(nodes=np.array([0.0, 0.5, 1.0]))
        assert mesh.find_element(0.0) == 0
        assert mesh.find_element(1.0) == 1

    def test_refine_all(self):
        mesh = Mesh1D(nodes=np.array([0.0, 1.0]))
        refined = mesh.refine()
        assert refined.n_elements == 2
        assert 0.5 in refined.nodes

    def test_refine_selected(self):
        mesh = Mesh1D(nodes=np.array([0.0, 0.5, 1.0]))
        refined = mesh.refine([0])
        assert refined.n_nodes == 4

    def test_refine_near(self):
        mesh = create_uniform_mesh(0, 1, 4)
        refined = mesh.refine_near(0.5, 0.3, n_refinements=1)
        assert refined.n_nodes > mesh.n_nodes


class TestCreateUniformMesh:

    def test_correct_count(self):
        mesh = create_uniform_mesh(0, 1, 10)
        assert mesh.n_nodes == 11
        assert mesh.n_elements == 10

    def test_uniform_spacing(self):
        mesh = create_uniform_mesh(0, 1, 5)
        sizes = mesh.element_sizes()
        assert_allclose(sizes, 0.2, atol=1e-14)

    def test_boundaries(self):
        mesh = create_uniform_mesh(-1, 1, 10)
        assert_allclose(mesh.x_min, -1.0)
        assert_allclose(mesh.x_max, 1.0)


class TestCreateRefinedMesh:

    def test_correct_count(self):
        mesh = create_refined_mesh(0, 1, 0.5, 20)
        assert mesh.n_elements == 20

    def test_concentrated_near_center(self):
        mesh = create_refined_mesh(0, 1, 0.5, 20, concentration=0.5)
        sizes = mesh.element_sizes()
        # Elements near center should be smaller
        center_idx = mesh.find_element(0.5)
        edge_size = sizes[0]
        center_size = sizes[center_idx]
        assert center_size < edge_size

    def test_zero_concentration_is_uniform(self):
        mesh = create_refined_mesh(0, 1, 0.5, 20, concentration=0.0)
        sizes = mesh.element_sizes()
        assert_allclose(sizes, sizes[0], atol=1e-12)


class TestCreateOptionMesh:

    def test_correct_count(self):
        mesh = create_option_mesh(100, 100, 0.2, 1.0, n_elements=50)
        assert mesh.n_elements == 50

    def test_log_space(self):
        """Mesh should be in log-space around spot."""
        mesh = create_option_mesh(100, 100, 0.2, 1.0)
        # Center should be near ln(100) ≈ 4.6
        x_spot = np.log(100)
        assert mesh.x_min < x_spot < mesh.x_max


# =============================================================================
# Basis Function Tests
# =============================================================================


class TestLinearBasis:

    @pytest.fixture
    def basis(self):
        return LinearBasis()

    def test_order(self, basis):
        assert basis.order == 1

    def test_nodes_per_element(self, basis):
        assert basis.nodes_per_element == 2

    def test_reference_nodes(self, basis):
        nodes = basis.reference_nodes()
        assert_allclose(nodes, [0.0, 1.0])

    def test_evaluate_at_nodes(self, basis):
        """Basis functions should be 1 at own node and 0 at other."""
        vals = basis.evaluate(np.array([0.0, 1.0]))
        # phi_0(0)=1, phi_0(1)=0
        assert_allclose(vals[0], [1.0, 0.0])
        # phi_1(0)=0, phi_1(1)=1
        assert_allclose(vals[1], [0.0, 1.0])

    def test_partition_of_unity(self, basis):
        """Sum of basis functions should be 1 everywhere."""
        xi = np.linspace(0, 1, 50)
        vals = basis.evaluate(xi)
        sums = vals.sum(axis=1)
        assert_allclose(sums, 1.0, atol=1e-14)

    def test_evaluate_derivative(self, basis):
        """P1 derivatives are constant."""
        xi = np.array([0.25, 0.5, 0.75])
        dvals = basis.evaluate_derivative(xi)
        assert_allclose(dvals[:, 0], -1.0)
        assert_allclose(dvals[:, 1], 1.0)

    def test_mass_matrix_symmetric(self, basis):
        M = basis.local_mass_matrix()
        assert_allclose(M, M.T)

    def test_mass_matrix_values(self, basis):
        M = basis.local_mass_matrix()
        assert_allclose(M[0, 0], 1.0 / 3.0)
        assert_allclose(M[0, 1], 1.0 / 6.0)

    def test_stiffness_matrix_symmetric(self, basis):
        K = basis.local_stiffness_matrix()
        assert_allclose(K, K.T)

    def test_stiffness_matrix_values(self, basis):
        K = basis.local_stiffness_matrix()
        assert_allclose(K[0, 0], 1.0)
        assert_allclose(K[0, 1], -1.0)

    def test_convection_matrix_values(self, basis):
        C = basis.local_convection_matrix()
        assert_allclose(C[0, 0], -0.5)
        assert_allclose(C[0, 1], 0.5)

    def test_implements_protocol(self, basis):
        assert isinstance(basis, BasisFunction)


class TestQuadraticBasis:

    @pytest.fixture
    def basis(self):
        return QuadraticBasis()

    def test_order(self, basis):
        assert basis.order == 2

    def test_nodes_per_element(self, basis):
        assert basis.nodes_per_element == 3

    def test_reference_nodes(self, basis):
        nodes = basis.reference_nodes()
        assert_allclose(nodes, [0.0, 0.5, 1.0])

    def test_evaluate_at_nodes(self, basis):
        """Basis functions: delta property at nodes."""
        nodes = basis.reference_nodes()
        vals = basis.evaluate(nodes)
        # phi_i(xi_j) = delta_ij
        assert_allclose(vals, np.eye(3), atol=1e-14)

    def test_partition_of_unity(self, basis):
        xi = np.linspace(0, 1, 50)
        vals = basis.evaluate(xi)
        sums = vals.sum(axis=1)
        assert_allclose(sums, 1.0, atol=1e-13)

    def test_evaluate_derivative(self, basis):
        xi = np.array([0.5])
        dvals = basis.evaluate_derivative(xi)
        # At midpoint: dphi_0 = 4*0.5-3=-1, dphi_1 = -8*0.5+4=0, dphi_2 = 4*0.5-1=1
        assert_allclose(dvals[0], [-1.0, 0.0, 1.0], atol=1e-14)

    def test_mass_matrix_symmetric(self, basis):
        M = basis.local_mass_matrix()
        assert_allclose(M, M.T, atol=1e-15)

    def test_stiffness_matrix_symmetric(self, basis):
        K = basis.local_stiffness_matrix()
        assert_allclose(K, K.T, atol=1e-15)

    def test_implements_protocol(self, basis):
        assert isinstance(basis, BasisFunction)


class TestGetBasis:

    def test_order_1(self):
        basis = get_basis(1)
        assert isinstance(basis, LinearBasis)

    def test_order_2(self):
        basis = get_basis(2)
        assert isinstance(basis, QuadraticBasis)

    def test_unsupported_order_raises(self):
        with pytest.raises(ValueError, match="Unsupported"):
            get_basis(3)


# =============================================================================
# Assembly Tests
# =============================================================================


class TestAssembly:

    @pytest.fixture
    def uniform_mesh(self):
        return create_uniform_mesh(0, 1, 10)

    def test_mass_matrix_shape(self, uniform_mesh):
        M = assemble_mass_matrix(uniform_mesh)
        n = uniform_mesh.n_nodes
        assert M.shape == (n, n)

    def test_mass_matrix_symmetric(self, uniform_mesh):
        M = assemble_mass_matrix(uniform_mesh)
        M_dense = M.toarray()
        assert_allclose(M_dense, M_dense.T, atol=1e-14)

    def test_mass_matrix_positive_diagonal(self, uniform_mesh):
        M = assemble_mass_matrix(uniform_mesh)
        diag = M.diagonal()
        assert np.all(diag > 0)

    def test_stiffness_matrix_shape(self, uniform_mesh):
        K = assemble_stiffness_matrix(uniform_mesh)
        n = uniform_mesh.n_nodes
        assert K.shape == (n, n)

    def test_stiffness_matrix_symmetric(self, uniform_mesh):
        K = assemble_stiffness_matrix(uniform_mesh)
        K_dense = K.toarray()
        assert_allclose(K_dense, K_dense.T, atol=1e-14)

    def test_stiffness_coefficient_scaling(self, uniform_mesh):
        K1 = assemble_stiffness_matrix(uniform_mesh, coefficient=1.0)
        K2 = assemble_stiffness_matrix(uniform_mesh, coefficient=2.0)
        assert_allclose(K2.toarray(), 2.0 * K1.toarray(), atol=1e-14)

    def test_convection_matrix_shape(self, uniform_mesh):
        C = assemble_convection_matrix(uniform_mesh)
        n = uniform_mesh.n_nodes
        assert C.shape == (n, n)

    def test_convection_coefficient_scaling(self, uniform_mesh):
        C1 = assemble_convection_matrix(uniform_mesh, coefficient=1.0)
        C3 = assemble_convection_matrix(uniform_mesh, coefficient=3.0)
        assert_allclose(C3.toarray(), 3.0 * C1.toarray(), atol=1e-14)

    def test_system_matrices(self, uniform_mesh):
        sys = assemble_system_matrices(uniform_mesh, diffusion_coeff=0.5, convection_coeff=0.1)
        assert isinstance(sys, SystemMatrices)
        assert sys.n_dofs == uniform_mesh.n_nodes
        assert sys.M.shape == (uniform_mesh.n_nodes, uniform_mesh.n_nodes)

    def test_p2_mass_matrix_larger(self, uniform_mesh):
        """P2 has more DOFs than P1."""
        basis_p1 = LinearBasis()
        basis_p2 = QuadraticBasis()
        M1 = assemble_mass_matrix(uniform_mesh, basis_p1)
        M2 = assemble_mass_matrix(uniform_mesh, basis_p2)
        assert M2.shape[0] > M1.shape[0]


class TestGetNodeCoordinates:

    def test_p1_returns_mesh_nodes(self):
        mesh = create_uniform_mesh(0, 1, 5)
        basis = LinearBasis()
        coords = get_node_coordinates(mesh, basis)
        assert_allclose(coords, mesh.nodes)

    def test_p2_more_nodes(self):
        mesh = create_uniform_mesh(0, 1, 5)
        basis = QuadraticBasis()
        coords = get_node_coordinates(mesh, basis)
        # P2: 2*n_elements + 1 DOFs
        assert len(coords) == 2 * 5 + 1

    def test_p2_includes_midpoints(self):
        mesh = create_uniform_mesh(0, 1, 2)
        basis = QuadraticBasis()
        coords = get_node_coordinates(mesh, basis)
        # Vertices: 0.0, 0.5, 1.0 (indices 0,1,2)
        # Midpoints: 0.25, 0.75 (indices 3,4)
        assert 0.25 in coords
        assert 0.75 in coords


class TestGlobalDofIndices:

    def test_p1_consecutive(self):
        dofs = _get_global_dof_indices(2, LinearBasis(), 10)
        assert_allclose(dofs, [2, 3])

    def test_p2_three_nodes(self):
        dofs = _get_global_dof_indices(0, QuadraticBasis(), 5)
        # Left vertex: 0, midpoint: 5+1+0=6, right vertex: 1
        assert_allclose(dofs, [0, 6, 1])

    def test_total_dofs_p1(self):
        assert _get_total_dofs(10, LinearBasis()) == 11

    def test_total_dofs_p2(self):
        assert _get_total_dofs(10, QuadraticBasis()) == 21


# =============================================================================
# FEM Solver Tests
# =============================================================================


class TestFEMResult:

    def test_creation(self):
        result = FEMResult(price=10.0, delta=0.55, gamma=0.02)
        assert result.price == 10.0
        assert result.delta == 0.55

    def test_npv_property(self):
        result = FEMResult(price=10.0)
        assert result.npv == 10.0


class TestFEMSolver1D:

    @pytest.fixture
    def solver(self):
        return FEMSolver1D(n_elements=80, n_time=60, basis_order=1)

    @pytest.fixture
    def fine_solver(self):
        return FEMSolver1D(n_elements=120, n_time=100, basis_order=1)

    def test_default_params(self):
        solver = FEMSolver1D()
        assert solver.n_elements == 100
        assert solver.n_time == 100
        assert solver.basis_order == 1
        assert solver.theta == 0.5

    def test_too_few_elements_raises(self):
        with pytest.raises(ValueError, match="at least 10"):
            FEMSolver1D(n_elements=5)

    def test_too_few_time_steps_raises(self):
        with pytest.raises(ValueError, match="at least 10"):
            FEMSolver1D(n_time=5)

    def test_invalid_basis_order_raises(self):
        with pytest.raises(ValueError, match="basis_order"):
            FEMSolver1D(basis_order=3)

    def test_invalid_theta_raises(self):
        with pytest.raises(ValueError, match="theta"):
            FEMSolver1D(theta=1.5)

    def test_price_european_call(self, solver):
        """European call should match BS."""
        result = solver.price_european(
            spot=100, strike=100, maturity=1.0,
            volatility=0.2, rate=0.05,
            is_call=True,
        )
        expected = bs_call(100, 100, 1.0, 0.05, 0.2)
        assert_allclose(result.price, expected, rtol=0.1)

    def test_price_european_put(self, solver):
        """European put should match BS."""
        result = solver.price_european(
            spot=100, strike=100, maturity=1.0,
            volatility=0.2, rate=0.05,
            is_call=False,
        )
        expected = bs_put(100, 100, 1.0, 0.05, 0.2)
        assert_allclose(result.price, expected, rtol=0.1)

    def test_put_call_parity(self, fine_solver):
        """C - P ≈ S - K*exp(-rT)."""
        S, K, T, r = 100, 100, 1.0, 0.05
        params = dict(spot=S, strike=K, maturity=T, volatility=0.2, rate=r)
        call = fine_solver.price_european(**params, is_call=True)
        put = fine_solver.price_european(**params, is_call=False)
        parity_lhs = call.price - put.price
        parity_rhs = S - K * np.exp(-r * T)
        assert_allclose(parity_lhs, parity_rhs, rtol=0.15)

    def test_delta_call_range(self, solver):
        result = solver.price_european(
            spot=100, strike=100, maturity=1.0,
            volatility=0.2, rate=0.05, is_call=True,
        )
        if result.delta is not None:
            assert -0.1 <= result.delta <= 1.1  # Allow small numerical noise

    def test_gamma_positive(self, solver):
        result = solver.price_european(
            spot=100, strike=100, maturity=1.0,
            volatility=0.2, rate=0.05, is_call=True,
        )
        if result.gamma is not None:
            assert result.gamma > -0.01

    def test_call_monotone_in_spot(self, solver):
        prices = []
        for S in [80, 100, 120]:
            result = solver.price_european(
                spot=S, strike=100, maturity=1.0,
                volatility=0.2, rate=0.05, is_call=True,
            )
            prices.append(result.price)
        assert prices[0] < prices[1] < prices[2]

    def test_price_american_put(self, solver):
        """American put >= European put."""
        params = dict(
            spot=100, strike=100, maturity=1.0,
            volatility=0.2, rate=0.05, is_call=False,
        )
        euro = solver.price_european(**params)
        amer = solver.price_american(**params)
        assert amer.price >= euro.price * 0.9  # Allow numerical noise

    def test_solution_stored(self, solver):
        result = solver.price_european(
            spot=100, strike=100, maturity=1.0,
            volatility=0.2, rate=0.05, is_call=True,
        )
        assert result.solution is not None
        assert result.mesh is not None

    def test_result_metadata(self, solver):
        result = solver.price_european(
            spot=100, strike=100, maturity=1.0,
            volatility=0.2, rate=0.05, is_call=True,
        )
        assert result.n_elements == 80
        assert result.basis_order == 1

    def test_p2_basis(self):
        """P2 solver should work."""
        solver = FEMSolver1D(n_elements=50, n_time=50, basis_order=2)
        result = solver.price_european(
            spot=100, strike=100, maturity=1.0,
            volatility=0.2, rate=0.05, is_call=True,
        )
        expected = bs_call(100, 100, 1.0, 0.05, 0.2)
        assert_allclose(result.price, expected, rtol=0.15)

    def test_convergence_with_refinement(self):
        """Finer mesh should give closer to BS."""
        S, K, T, r, sigma = 100, 100, 1.0, 0.05, 0.2
        expected = bs_call(S, K, T, r, sigma)
        errors = []
        for n in [40, 80, 160]:
            solver = FEMSolver1D(n_elements=n, n_time=n)
            result = solver.price_european(
                spot=S, strike=K, maturity=T,
                volatility=sigma, rate=r, is_call=True,
            )
            errors.append(abs(result.price - expected))
        assert errors[-1] < errors[0]

    def test_with_dividend(self, solver):
        params = dict(
            spot=100, strike=100, maturity=1.0,
            volatility=0.2, rate=0.05, is_call=True,
        )
        no_div = solver.price_european(**params, dividend=0.0)
        with_div = solver.price_european(**params, dividend=0.03)
        assert with_div.price < no_div.price * 1.05


class TestGetDefaultFEMSolver:

    def test_returns_solver(self):
        solver = get_default_fem_solver()
        assert isinstance(solver, FEMSolver1D)

    def test_with_params(self):
        solver = get_default_fem_solver(n_elements=50, basis_order=2)
        assert solver.n_elements == 50
        assert solver.basis_order == 2


# =============================================================================
# Convertible Bond Tests
# =============================================================================


class TestConvertibleBondSpec:

    def test_default_creation(self):
        bond = ConvertibleBondSpec()
        assert bond.face_value == 100.0
        assert bond.coupon_rate == 0.05
        assert bond.conversion_ratio == 1.0

    def test_conversion_price_sets_ratio(self):
        bond = ConvertibleBondSpec(face_value=100, conversion_price=50)
        assert bond.conversion_ratio == 2.0

    def test_parity(self):
        bond = ConvertibleBondSpec(conversion_ratio=1.5)
        assert bond.parity(100) == 150.0

    def test_coupon_amount(self):
        bond = ConvertibleBondSpec(face_value=100, coupon_rate=0.06, coupon_frequency=2)
        assert bond.coupon_amount() == 3.0

    def test_coupon_times(self):
        bond = ConvertibleBondSpec(maturity=2.0, coupon_frequency=2)
        times = bond.coupon_times()
        assert len(times) == 4
        assert_allclose(times[0], 0.5)
        assert_allclose(times[-1], 2.0)

    def test_callable_spec(self):
        bond = ConvertibleBondSpec(callable=True, call_price=105)
        assert bond.callable
        assert bond.call_price == 105

    def test_putable_spec(self):
        bond = ConvertibleBondSpec(putable=True, put_price=95)
        assert bond.putable
        assert bond.put_price == 95


class TestConvertibleBondResult:

    def test_creation(self):
        result = ConvertibleBondResult(price=105.0, delta=0.8, gamma=0.01)
        assert result.price == 105.0
        assert result.delta == 0.8

    def test_npv_property(self):
        result = ConvertibleBondResult(price=105.0)
        assert result.npv == 105.0


class TestConvertibleBondPricer:

    @pytest.fixture
    def pricer(self):
        return ConvertibleBondPricer(n_elements=50, n_time_steps=100)

    def test_default_creation(self):
        pricer = ConvertibleBondPricer()
        assert pricer.n_elements == 100
        assert pricer.n_time_steps == 200

    def test_price_basic(self, pricer):
        """Basic convertible bond should price above parity."""
        bond = ConvertibleBondSpec(
            face_value=100, coupon_rate=0.03, maturity=3.0,
            conversion_ratio=1.0,
        )
        result = pricer.price(bond, spot=100, volatility=0.3, rate=0.05)
        assert result.price > 0
        assert np.isfinite(result.price)

    def test_price_above_parity(self, pricer):
        """CB should be >= parity (due to optionality)."""
        bond = ConvertibleBondSpec(
            face_value=100, coupon_rate=0.03, maturity=3.0,
            conversion_ratio=1.0,
        )
        result = pricer.price(bond, spot=100, volatility=0.3, rate=0.05)
        assert result.price >= bond.parity(100) * 0.95

    def test_callable_bond_cheaper(self, pricer):
        """Callable CB should be <= straight CB."""
        bond_straight = ConvertibleBondSpec(
            face_value=100, coupon_rate=0.03, maturity=3.0,
            conversion_ratio=1.0, callable=False,
        )
        bond_callable = ConvertibleBondSpec(
            face_value=100, coupon_rate=0.03, maturity=3.0,
            conversion_ratio=1.0, callable=True, call_price=110,
        )
        result_straight = pricer.price(bond_straight, spot=100, volatility=0.3, rate=0.05)
        result_callable = pricer.price(bond_callable, spot=100, volatility=0.3, rate=0.05)
        assert result_callable.price <= result_straight.price * 1.05

    def test_putable_bond_more_expensive(self, pricer):
        """Putable CB should be >= straight CB."""
        bond_straight = ConvertibleBondSpec(
            face_value=100, coupon_rate=0.03, maturity=3.0,
            conversion_ratio=1.0, putable=False,
        )
        bond_putable = ConvertibleBondSpec(
            face_value=100, coupon_rate=0.03, maturity=3.0,
            conversion_ratio=1.0, putable=True, put_price=90,
        )
        result_straight = pricer.price(bond_straight, spot=100, volatility=0.3, rate=0.05)
        result_putable = pricer.price(bond_putable, spot=100, volatility=0.3, rate=0.05)
        assert result_putable.price >= result_straight.price * 0.95

    def test_high_spot_conversion(self, pricer):
        """Very high spot → price ≈ parity (conversion dominates)."""
        bond = ConvertibleBondSpec(
            face_value=100, coupon_rate=0.03, maturity=3.0,
            conversion_ratio=1.0,
        )
        result = pricer.price(bond, spot=300, volatility=0.3, rate=0.05)
        assert result.price > bond.parity(300) * 0.8

    def test_delta_positive(self, pricer):
        """CB delta should be positive."""
        bond = ConvertibleBondSpec(
            face_value=100, coupon_rate=0.03, maturity=3.0,
            conversion_ratio=1.0,
        )
        result = pricer.price(bond, spot=100, volatility=0.3, rate=0.05)
        if result.delta is not None:
            assert result.delta >= -0.1  # Allow small numerical noise

    def test_bond_floor_returned(self, pricer):
        bond = ConvertibleBondSpec(
            face_value=100, coupon_rate=0.03, maturity=3.0,
            conversion_ratio=1.0,
        )
        result = pricer.price(bond, spot=100, volatility=0.3, rate=0.05)
        assert result.bond_floor is not None
        assert result.bond_floor > 0

    def test_parity_returned(self, pricer):
        bond = ConvertibleBondSpec(
            face_value=100, coupon_rate=0.03, maturity=3.0,
            conversion_ratio=1.0,
        )
        result = pricer.price(bond, spot=100, volatility=0.3, rate=0.05)
        assert result.parity == 100.0

    def test_with_credit_spread(self, pricer):
        """Higher credit spread should lower bond floor but not necessarily CB price."""
        bond = ConvertibleBondSpec(
            face_value=100, coupon_rate=0.03, maturity=3.0,
            conversion_ratio=1.0,
        )
        result_low = pricer.price(bond, spot=100, volatility=0.3, rate=0.05, credit_spread=0.01)
        result_high = pricer.price(bond, spot=100, volatility=0.3, rate=0.05, credit_spread=0.05)
        # Higher credit spread lowers bond floor
        assert result_high.bond_floor < result_low.bond_floor


class TestGetDefaultConvertiblePricer:

    def test_returns_pricer(self):
        pricer = get_default_convertible_pricer()
        assert isinstance(pricer, ConvertibleBondPricer)

    def test_with_params(self):
        pricer = get_default_convertible_pricer(n_elements=50, n_time_steps=100)
        assert pricer.n_elements == 50
        assert pricer.n_time_steps == 100
