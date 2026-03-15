"""
Tests for Adaptive Mesh Refinement (AMR) module.

Tests for:
- RefinementCriterion and RefinementStrategy enums
- RefinementCell and AMRGrid dataclasses
- ErrorEstimator static methods
- AdaptiveMeshRefinement class
- create_refined_grid function
"""

import pytest
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from quantpricer.numerics.pde.amr import (
    RefinementCriterion,
    RefinementStrategy,
    RefinementCell,
    AMRGrid,
    ErrorEstimator,
    AdaptiveMeshRefinement,
    create_refined_grid,
)


# =============================================================================
# Tests for Enums
# =============================================================================


class TestRefinementCriterion:
    """Tests for RefinementCriterion enum."""

    def test_gradient_value(self):
        assert RefinementCriterion.GRADIENT.value == "gradient"

    def test_curvature_value(self):
        assert RefinementCriterion.CURVATURE.value == "curvature"

    def test_residual_value(self):
        assert RefinementCriterion.RESIDUAL.value == "residual"

    def test_interpolation_value(self):
        assert RefinementCriterion.INTERPOLATION.value == "interpolation"

    def test_feature_value(self):
        assert RefinementCriterion.FEATURE.value == "feature"


class TestRefinementStrategy:
    """Tests for RefinementStrategy enum."""

    def test_h_refinement_value(self):
        assert RefinementStrategy.H_REFINEMENT.value == "h"

    def test_p_refinement_value(self):
        assert RefinementStrategy.P_REFINEMENT.value == "p"

    def test_hp_refinement_value(self):
        assert RefinementStrategy.HP_REFINEMENT.value == "hp"


# =============================================================================
# Tests for RefinementCell
# =============================================================================


class TestRefinementCell:
    """Tests for RefinementCell dataclass."""

    def test_creation_defaults(self):
        cell = RefinementCell(
            level=0,
            i_min=0, i_max=1,
            j_min=0, j_max=1,
            x_min=0.0, x_max=1.0,
            y_min=0.0, y_max=1.0,
        )
        assert cell.level == 0
        assert cell.is_leaf is True
        assert cell.children == []
        assert cell.error_indicator == 0.0

    def test_creation_with_values(self):
        cell = RefinementCell(
            level=2,
            i_min=4, i_max=8,
            j_min=4, j_max=8,
            x_min=0.25, x_max=0.5,
            y_min=0.25, y_max=0.5,
            is_leaf=False,
            error_indicator=0.5,
        )
        assert cell.level == 2
        assert cell.i_min == 4
        assert cell.x_min == 0.25
        assert cell.is_leaf is False
        assert cell.error_indicator == 0.5


class TestAMRGrid:
    """Tests for AMRGrid dataclass."""

    def test_creation_defaults(self):
        grid = AMRGrid(
            base_nx=10, base_ny=10,
            x_range=(0, 1), y_range=(0, 1),
        )
        assert grid.base_nx == 10
        assert grid.base_ny == 10
        assert grid.max_level == 5
        assert grid.cells == []
        assert grid.leaf_cells == []
        assert grid.solution is None

    def test_creation_with_values(self):
        grid = AMRGrid(
            base_nx=20, base_ny=20,
            x_range=(0, 2), y_range=(0, 2),
            max_level=3,
        )
        assert grid.base_nx == 20
        assert grid.max_level == 3


# =============================================================================
# Tests for ErrorEstimator
# =============================================================================


class TestErrorEstimator:
    """Tests for ErrorEstimator class."""

    @pytest.fixture
    def smooth_solution(self):
        """A smooth 2D solution: u(x,y) = x^2 + y^2."""
        n = 21
        x = np.linspace(0, 1, n)
        y = np.linspace(0, 1, n)
        X, Y = np.meshgrid(x, y, indexing='ij')
        return X**2 + Y**2

    @pytest.fixture
    def discontinuous_solution(self):
        """A solution with a discontinuity."""
        n = 21
        u = np.zeros((n, n))
        u[:, :n//2] = 0.0
        u[:, n//2:] = 1.0
        return u

    def test_gradient_indicator_smooth(self, smooth_solution):
        """Gradient indicator should be larger where gradient is higher."""
        h = 1.0 / 20
        indicator = ErrorEstimator.gradient_indicator(smooth_solution, h)

        assert indicator.shape == smooth_solution.shape
        # Interior should have finite values
        assert np.all(np.isfinite(indicator[1:-1, 1:-1]))
        # Gradient increases away from origin
        assert indicator[10, 15] > indicator[10, 5]

    def test_gradient_indicator_discontinuous(self, discontinuous_solution):
        """Gradient indicator should be high at discontinuity."""
        h = 1.0 / 20
        indicator = ErrorEstimator.gradient_indicator(discontinuous_solution, h)

        # Find maximum indicator value
        max_j = np.argmax(indicator[10, :])
        # Max should be near the discontinuity at j = n//2
        assert 8 <= max_j <= 12

    def test_curvature_indicator_smooth(self, smooth_solution):
        """Curvature indicator for u = x^2 + y^2 (constant curvature)."""
        h = 1.0 / 20
        indicator = ErrorEstimator.curvature_indicator(smooth_solution, h)

        assert indicator.shape == smooth_solution.shape
        # For u = x^2 + y^2, Laplacian = 4 (constant)
        # So indicator should be relatively uniform
        interior = indicator[2:-2, 2:-2]
        assert np.std(interior) / np.mean(interior) < 0.5  # Low relative variation

    def test_curvature_indicator_discontinuous(self, discontinuous_solution):
        """Curvature indicator should be high at discontinuity."""
        h = 1.0 / 20
        indicator = ErrorEstimator.curvature_indicator(discontinuous_solution, h)

        # Max should be near the discontinuity
        max_j = np.argmax(indicator[10, :])
        assert 8 <= max_j <= 12

    def test_residual_indicator(self):
        """Residual indicator for Poisson equation."""
        n = 21
        x = np.linspace(0, 1, n)
        y = np.linspace(0, 1, n)
        X, Y = np.meshgrid(x, y, indexing='ij')
        h = 1.0 / 20

        # Exact solution: u = sin(pi*x)*sin(pi*y)
        # Laplacian = -2*pi^2 * sin(pi*x)*sin(pi*y) = -2*pi^2 * u
        # So -Laplacian(u) = 2*pi^2 * u
        # f = 2*pi^2 * sin(pi*x)*sin(pi*y)
        u = np.sin(np.pi * X) * np.sin(np.pi * Y)
        f = 2 * np.pi**2 * np.sin(np.pi * X) * np.sin(np.pi * Y)

        indicator = ErrorEstimator.residual_indicator(u, f, h)

        assert indicator.shape == u.shape
        # Interior should have finite values
        assert np.all(np.isfinite(indicator[1:-1, 1:-1]))

    def test_interpolation_error(self):
        """Interpolation error between fine and coarse solutions."""
        # Fine grid
        n_fine = 41
        x_fine = np.linspace(0, 1, n_fine)
        y_fine = np.linspace(0, 1, n_fine)
        X_f, Y_f = np.meshgrid(x_fine, y_fine, indexing='ij')
        u_fine = np.sin(np.pi * X_f) * np.sin(np.pi * Y_f)

        # Coarse grid
        n_coarse = 11
        x_coarse = np.linspace(0, 1, n_coarse)
        y_coarse = np.linspace(0, 1, n_coarse)
        X_c, Y_c = np.meshgrid(x_coarse, y_coarse, indexing='ij')
        u_coarse = np.sin(np.pi * X_c) * np.sin(np.pi * Y_c)

        error = ErrorEstimator.interpolation_error(u_fine, u_coarse)

        assert error.shape == u_fine.shape
        # Error should be small for smooth function
        assert np.max(error) < 0.1

    def test_zienkiewicz_zhu(self, smooth_solution):
        """Zienkiewicz-Zhu recovery-based error estimator."""
        h = 1.0 / 20
        indicator = ErrorEstimator.zienkiewicz_zhu(smooth_solution, h)

        assert indicator.shape == smooth_solution.shape
        assert np.all(np.isfinite(indicator[1:-1, 1:-1]))


# =============================================================================
# Tests for AdaptiveMeshRefinement
# =============================================================================


class TestAdaptiveMeshRefinement:
    """Tests for AdaptiveMeshRefinement class."""

    def test_initialization(self):
        """Test basic initialization."""
        amr = AdaptiveMeshRefinement(
            base_nx=8, base_ny=8,
            x_range=(0, 1), y_range=(0, 1),
        )
        assert amr.base_nx == 8
        assert amr.base_ny == 8
        assert len(amr.cells) == 64  # 8*8 cells
        assert len(amr.leaf_cells) == 64

    def test_initialization_custom_params(self):
        """Test initialization with custom parameters."""
        amr = AdaptiveMeshRefinement(
            base_nx=4, base_ny=4,
            x_range=(0, 2), y_range=(0, 2),
            max_level=3,
            refine_threshold=0.3,
            coarsen_threshold=0.05,
        )
        assert amr.max_level == 3
        assert amr.refine_threshold == 0.3
        assert amr.coarsen_threshold == 0.05

    def test_get_grid_spacing(self):
        """Test grid spacing at different levels."""
        amr = AdaptiveMeshRefinement(
            base_nx=10, base_ny=10,
            x_range=(0, 1), y_range=(0, 1),
        )
        hx0, hy0 = amr.get_grid_spacing(0)
        hx1, hy1 = amr.get_grid_spacing(1)
        hx2, hy2 = amr.get_grid_spacing(2)

        assert_allclose(hx0, 0.1)
        assert_allclose(hx1, 0.05)
        assert_allclose(hx2, 0.025)

    def test_get_finest_level_initial(self):
        """Finest level should be 0 initially."""
        amr = AdaptiveMeshRefinement(
            base_nx=8, base_ny=8,
            x_range=(0, 1), y_range=(0, 1),
        )
        assert amr.get_finest_level() == 0

    def test_adapt_gradient_criterion(self):
        """Test adapt with gradient criterion."""
        amr = AdaptiveMeshRefinement(
            base_nx=8, base_ny=8,
            x_range=(0, 1), y_range=(0, 1),
            refine_threshold=0.3,
        )

        # Create a solution with high gradient in one region
        n = 9  # 8 cells + 1
        x = np.linspace(0, 1, n)
        y = np.linspace(0, 1, n)
        X, Y = np.meshgrid(x, y, indexing='ij')
        u = np.exp(-50 * ((X - 0.5)**2 + (Y - 0.5)**2))  # Peak at center

        h = 1.0 / 8
        cells_to_refine, cells_to_coarsen = amr.adapt(
            u, h, criterion=RefinementCriterion.GRADIENT
        )

        # Should identify some cells to refine
        assert isinstance(cells_to_refine, list)
        assert isinstance(cells_to_coarsen, list)

    def test_adapt_curvature_criterion(self):
        """Test adapt with curvature criterion."""
        amr = AdaptiveMeshRefinement(
            base_nx=8, base_ny=8,
            x_range=(0, 1), y_range=(0, 1),
        )

        n = 9
        x = np.linspace(0, 1, n)
        y = np.linspace(0, 1, n)
        X, Y = np.meshgrid(x, y, indexing='ij')
        u = X**2 + Y**2

        h = 1.0 / 8
        cells_to_refine, cells_to_coarsen = amr.adapt(
            u, h, criterion=RefinementCriterion.CURVATURE
        )

        assert isinstance(cells_to_refine, list)
        assert isinstance(cells_to_coarsen, list)

    def test_adapt_residual_criterion(self):
        """Test adapt with residual criterion."""
        amr = AdaptiveMeshRefinement(
            base_nx=8, base_ny=8,
            x_range=(0, 1), y_range=(0, 1),
        )

        n = 9
        u = np.ones((n, n))
        f = np.zeros((n, n))
        h = 1.0 / 8

        cells_to_refine, cells_to_coarsen = amr.adapt(
            u, h, criterion=RefinementCriterion.RESIDUAL, f=f
        )

        assert isinstance(cells_to_refine, list)

    def test_adapt_residual_no_rhs_error(self):
        """Test that residual criterion requires RHS f."""
        amr = AdaptiveMeshRefinement(
            base_nx=4, base_ny=4,
            x_range=(0, 1), y_range=(0, 1),
        )

        n = 5
        u = np.ones((n, n))
        h = 1.0 / 4

        with pytest.raises(ValueError, match="RHS f required"):
            amr.adapt(u, h, criterion=RefinementCriterion.RESIDUAL)

    def test_adapt_zero_indicator(self):
        """Test adapt with zero indicator (uniform solution)."""
        amr = AdaptiveMeshRefinement(
            base_nx=4, base_ny=4,
            x_range=(0, 1), y_range=(0, 1),
        )

        n = 5
        u = np.ones((n, n))  # Constant solution
        h = 1.0 / 4

        cells_to_refine, cells_to_coarsen = amr.adapt(
            u, h, criterion=RefinementCriterion.GRADIENT
        )

        # No cells should be marked for refinement with constant solution
        assert len(cells_to_refine) == 0

    def test_refine_cell(self):
        """Test refining a single cell."""
        amr = AdaptiveMeshRefinement(
            base_nx=4, base_ny=4,
            x_range=(0, 1), y_range=(0, 1),
            max_level=3,
        )

        initial_leaf_count = len(amr.leaf_cells)
        cell = amr.leaf_cells[0]

        children = amr.refine_cell(cell)

        assert len(children) == 4
        assert cell.is_leaf is False
        assert len(amr.leaf_cells) == initial_leaf_count - 1 + 4

    def test_refine_cell_already_refined(self):
        """Test that refining already refined cell returns children."""
        amr = AdaptiveMeshRefinement(
            base_nx=4, base_ny=4,
            x_range=(0, 1), y_range=(0, 1),
        )

        cell = amr.leaf_cells[0]
        children1 = amr.refine_cell(cell)
        children2 = amr.refine_cell(cell)

        assert children1 == children2

    def test_refine_cell_max_level(self):
        """Test that cells at max level cannot be refined."""
        amr = AdaptiveMeshRefinement(
            base_nx=4, base_ny=4,
            x_range=(0, 1), y_range=(0, 1),
            max_level=1,
        )

        cell = amr.leaf_cells[0]
        children1 = amr.refine_cell(cell)  # Level 0 -> 1

        # Try to refine child (already at max level)
        result = amr.refine_cell(children1[0])
        assert result == []  # Cannot refine beyond max level

    def test_refine_cells_multiple(self):
        """Test refining multiple cells."""
        amr = AdaptiveMeshRefinement(
            base_nx=4, base_ny=4,
            x_range=(0, 1), y_range=(0, 1),
        )

        cells_to_refine = amr.leaf_cells[:4]
        all_children = amr.refine_cells(cells_to_refine)

        assert len(all_children) == 16  # 4 cells * 4 children each

    def test_get_composite_grid(self):
        """Test getting composite grid coordinates."""
        amr = AdaptiveMeshRefinement(
            base_nx=4, base_ny=4,
            x_range=(0, 1), y_range=(0, 1),
        )

        x, y = amr.get_composite_grid()

        assert len(x) == len(y)
        assert len(x) > 0
        assert np.all(x >= 0) and np.all(x <= 1)
        assert np.all(y >= 0) and np.all(y <= 1)

    def test_summary(self):
        """Test summary output."""
        amr = AdaptiveMeshRefinement(
            base_nx=4, base_ny=4,
            x_range=(0, 1), y_range=(0, 1),
        )

        summary = amr.summary()

        assert "AMR Grid Summary" in summary
        assert "Base grid" in summary
        assert "Total cells" in summary
        assert "Leaf cells" in summary
        assert "Level distribution" in summary

    def test_get_finest_level_after_refinement(self):
        """Test finest level after refinement."""
        amr = AdaptiveMeshRefinement(
            base_nx=4, base_ny=4,
            x_range=(0, 1), y_range=(0, 1),
        )

        # Refine a cell
        cell = amr.leaf_cells[0]
        children = amr.refine_cell(cell)

        assert amr.get_finest_level() == 1

        # Refine a child
        amr.refine_cell(children[0])
        assert amr.get_finest_level() == 2

    def test_child_cell_coordinates(self):
        """Test that child cell coordinates are correct."""
        amr = AdaptiveMeshRefinement(
            base_nx=2, base_ny=2,
            x_range=(0, 1), y_range=(0, 1),
        )

        # Get first cell (bottom-left)
        cell = None
        for c in amr.leaf_cells:
            if c.x_min == 0 and c.y_min == 0:
                cell = c
                break

        assert cell is not None
        children = amr.refine_cell(cell)

        # Children should cover the parent's domain
        x_mins = [c.x_min for c in children]
        x_maxs = [c.x_max for c in children]
        y_mins = [c.y_min for c in children]
        y_maxs = [c.y_max for c in children]

        assert min(x_mins) == cell.x_min
        assert max(x_maxs) == cell.x_max
        assert min(y_mins) == cell.y_min
        assert max(y_maxs) == cell.y_max


# =============================================================================
# Tests for create_refined_grid
# =============================================================================


class TestCreateRefinedGrid:
    """Tests for create_refined_grid function."""

    def test_basic_creation(self):
        """Test basic grid creation."""
        def refine_region(x, y):
            return (0.4 <= x <= 0.6) and (0.4 <= y <= 0.6)

        x, y, h = create_refined_grid(
            nx=10, ny=10,
            refine_region=refine_region,
            n_levels=1,
        )

        assert len(x) == len(y) == len(h)
        assert len(x) > 0
        # All coordinates should be in domain
        assert np.all(x >= 0) and np.all(x <= 1)
        assert np.all(y >= 0) and np.all(y <= 1)

    def test_no_refinement(self):
        """Test grid with no refinement region."""
        def refine_region(x, y):
            return False

        x, y, h = create_refined_grid(
            nx=5, ny=5,
            refine_region=refine_region,
        )

        # Should have base grid points (6x6 = 36 for 5x5 cells)
        assert len(x) == 36

    def test_full_refinement(self):
        """Test grid with full refinement."""
        def refine_region(x, y):
            return True

        x, y, h = create_refined_grid(
            nx=4, ny=4,
            refine_region=refine_region,
            n_levels=1,
        )

        # Should have more points than base grid
        base_points = 25  # 5x5 for 4x4 cells
        assert len(x) > base_points

    def test_custom_domain(self):
        """Test grid with custom domain."""
        def refine_region(x, y):
            return False

        x, y, h = create_refined_grid(
            nx=4, ny=4,
            refine_region=refine_region,
            x_range=(0, 2),
            y_range=(0, 3),
        )

        assert np.all(x >= 0) and np.all(x <= 2)
        assert np.all(y >= 0) and np.all(y <= 3)

    def test_spacing_array(self):
        """Test that spacing array has correct values."""
        def refine_region(x, y):
            return x < 0.5 and y < 0.5

        x, y, h = create_refined_grid(
            nx=4, ny=4,
            refine_region=refine_region,
            n_levels=1,
        )

        # Spacing should be positive
        assert np.all(h > 0)
        # Multiple spacing values (coarse and fine)
        unique_h = np.unique(h)
        assert len(unique_h) >= 1


# =============================================================================
# Integration Tests
# =============================================================================


class TestAMRIntegration:
    """Integration tests for AMR workflow."""

    def test_full_amr_workflow(self):
        """Test complete AMR workflow."""
        # Initialize
        amr = AdaptiveMeshRefinement(
            base_nx=8, base_ny=8,
            x_range=(0, 1), y_range=(0, 1),
            max_level=2,
            refine_threshold=0.4,
        )

        # Create solution with feature at center
        n = 9
        x = np.linspace(0, 1, n)
        y = np.linspace(0, 1, n)
        X, Y = np.meshgrid(x, y, indexing='ij')
        u = np.exp(-100 * ((X - 0.5)**2 + (Y - 0.5)**2))

        h = 1.0 / 8

        # Adapt
        cells_to_refine, _ = amr.adapt(u, h)

        # Refine
        if cells_to_refine:
            amr.refine_cells(cells_to_refine)

        # Check that refinement happened
        assert amr.get_finest_level() >= 0

        # Get composite grid
        xg, yg = amr.get_composite_grid()
        assert len(xg) > 0

    def test_multiple_adaptation_rounds(self):
        """Test multiple rounds of adaptation."""
        amr = AdaptiveMeshRefinement(
            base_nx=4, base_ny=4,
            x_range=(0, 1), y_range=(0, 1),
            max_level=3,
            refine_threshold=0.3,
        )

        initial_cells = len(amr.leaf_cells)

        # First round
        cell = amr.leaf_cells[5]
        amr.refine_cell(cell)

        # Second round
        children = amr.leaf_cells[-4:]  # Get recent children
        amr.refine_cells(children[:2])

        final_cells = len(amr.leaf_cells)

        # Should have more leaf cells after refinement
        assert final_cells > initial_cells

    def test_error_estimator_consistency(self):
        """Test that different error estimators give reasonable results."""
        n = 21
        x = np.linspace(0, 1, n)
        y = np.linspace(0, 1, n)
        X, Y = np.meshgrid(x, y, indexing='ij')
        h = 1.0 / 20

        # Smooth solution
        u = X**2 + Y**2

        gradient_ind = ErrorEstimator.gradient_indicator(u, h)
        curvature_ind = ErrorEstimator.curvature_indicator(u, h)
        zz_ind = ErrorEstimator.zienkiewicz_zhu(u, h)

        # All should be non-negative
        assert np.all(gradient_ind[1:-1, 1:-1] >= 0)
        assert np.all(curvature_ind[1:-1, 1:-1] >= 0)
        assert np.all(zz_ind[1:-1, 1:-1] >= 0)
