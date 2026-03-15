"""Tests for the auto-discovery registry."""

import pytest

from quantpricer.numerics.registry import (
    NumericsRegistry,
    MethodInfo,
    register_integrator,
    register_differentiator,
    get_available_integrators,
    get_available_differentiators,
    get_integrator_class,
    get_differentiator_class,
    get_integrator_info,
    get_differentiator_info,
    get_integrator_descriptions,
    get_differentiator_descriptions,
    registry_summary,
)
from quantpricer.numerics.integration import (
    get_integrator,
    GaussLegendreIntegrator,
    SimpsonIntegrator,
    AdaptiveIntegrator,
)
from quantpricer.numerics.differentiation import (
    get_differentiator,
    CentralDifference,
    ForwardDifference,
    ComplexStepDifferentiator,
)


class TestMethodInfo:
    """Tests for MethodInfo dataclass."""

    def test_create_minimal(self):
        """Test creating MethodInfo with minimal args."""
        info = MethodInfo(name="test", cls=object)
        assert info.name == "test"
        assert info.cls is object
        assert info.description == ""
        assert info.aliases == []
        assert info.category == ""
        assert info.default_kwargs == {}

    def test_create_full(self):
        """Test creating MethodInfo with all args."""
        info = MethodInfo(
            name="test",
            cls=object,
            description="A test method",
            aliases=["t", "tst"],
            category="testing",
            default_kwargs={"foo": 42},
        )
        assert info.name == "test"
        assert info.description == "A test method"
        assert info.aliases == ["t", "tst"]
        assert info.category == "testing"
        assert info.default_kwargs == {"foo": 42}


class TestNumericsRegistry:
    """Tests for NumericsRegistry class."""

    def test_register_integrator(self):
        """Test registering an integrator."""
        registry = NumericsRegistry()

        @registry.register_integrator(
            "test_int",
            description="Test integrator",
            aliases=["ti"],
            category="test",
        )
        class TestIntegrator:
            pass

        assert "test_int" in registry.get_available_integrators()
        assert registry.get_integrator_class("test_int") is TestIntegrator
        assert registry.get_integrator_class("ti") is TestIntegrator

    def test_register_differentiator(self):
        """Test registering a differentiator."""
        registry = NumericsRegistry()

        @registry.register_differentiator(
            "test_diff",
            description="Test differentiator",
            aliases=["td"],
            category="test",
        )
        class TestDifferentiator:
            pass

        assert "test_diff" in registry.get_available_differentiators()
        assert registry.get_differentiator_class("test_diff") is TestDifferentiator
        assert registry.get_differentiator_class("td") is TestDifferentiator

    def test_get_info(self):
        """Test getting method info."""
        registry = NumericsRegistry()

        @registry.register_integrator(
            "info_test",
            description="Info test",
            aliases=["it"],
            category="testing",
        )
        class InfoTestIntegrator:
            pass

        info = registry.get_integrator_info("info_test")
        assert info is not None
        assert info.name == "info_test"
        assert info.description == "Info test"
        assert info.aliases == ["it"]
        assert info.category == "testing"

        # Can also get via alias
        alias_info = registry.get_integrator_info("it")
        assert alias_info is info

    def test_get_unknown_returns_none(self):
        """Test that unknown methods return None."""
        registry = NumericsRegistry()
        assert registry.get_integrator_class("unknown") is None
        assert registry.get_differentiator_class("unknown") is None
        assert registry.get_integrator_info("unknown") is None
        assert registry.get_differentiator_info("unknown") is None

    def test_clear(self):
        """Test clearing the registry."""
        registry = NumericsRegistry()

        @registry.register_integrator("clear_test")
        class ClearTestIntegrator:
            pass

        assert len(registry.get_available_integrators()) > 0
        registry.clear()
        assert len(registry.get_available_integrators()) == 0
        assert len(registry.get_available_differentiators()) == 0

    def test_summary(self):
        """Test registry summary output."""
        registry = NumericsRegistry()

        @registry.register_integrator("summary_int", description="Summary test")
        class SummaryIntegrator:
            pass

        @registry.register_differentiator("summary_diff", description="Summary diff")
        class SummaryDifferentiator:
            pass

        summary = registry.summary()
        assert "summary_int" in summary
        assert "summary_diff" in summary
        assert "Integrators" in summary
        assert "Differentiators" in summary


class TestGlobalRegistryIntegrators:
    """Tests for integrators registered in the global registry."""

    def test_available_integrators(self):
        """Test that all expected integrators are registered."""
        available = get_available_integrators()
        expected = [
            "gauss_legendre",
            "simpson",
            "trapezoidal",
            "monte_carlo",
            "adaptive",
            "romberg",
            "gauss_kronrod",
            "composite",
        ]
        for name in expected:
            assert name in available, f"Expected integrator '{name}' not found"

    def test_get_integrator_class_by_name(self):
        """Test getting integrator class by primary name."""
        assert get_integrator_class("gauss_legendre") is GaussLegendreIntegrator
        assert get_integrator_class("simpson") is SimpsonIntegrator
        assert get_integrator_class("adaptive") is AdaptiveIntegrator

    def test_get_integrator_class_by_alias(self):
        """Test getting integrator class by alias."""
        # gauss_legendre has aliases ["gauss", "gl"]
        assert get_integrator_class("gauss") is GaussLegendreIntegrator
        assert get_integrator_class("gl") is GaussLegendreIntegrator

        # monte_carlo has alias ["mc"]
        from quantpricer.numerics.integration import MonteCarloIntegrator
        assert get_integrator_class("mc") is MonteCarloIntegrator

    def test_get_integrator_info(self):
        """Test getting integrator info."""
        info = get_integrator_info("gauss_legendre")
        assert info is not None
        assert info.name == "gauss_legendre"
        assert "gauss" in info.aliases or "gl" in info.aliases
        assert info.category == "quadrature"
        assert "Gauss-Legendre" in info.description

    def test_integrator_descriptions(self):
        """Test getting all integrator descriptions."""
        descriptions = get_integrator_descriptions()
        assert "gauss_legendre" in descriptions
        assert len(descriptions["gauss_legendre"]) > 0

    def test_factory_function_uses_registry(self):
        """Test that get_integrator uses the registry."""
        integrator = get_integrator("gauss_legendre", n_points=32)
        assert isinstance(integrator, GaussLegendreIntegrator)

        # Test with alias
        integrator2 = get_integrator("gl", n_points=32)
        assert isinstance(integrator2, GaussLegendreIntegrator)

    def test_factory_function_unknown_method(self):
        """Test that get_integrator raises for unknown methods."""
        with pytest.raises(ValueError) as exc_info:
            get_integrator("nonexistent")
        assert "nonexistent" in str(exc_info.value)


class TestGlobalRegistryDifferentiators:
    """Tests for differentiators registered in the global registry."""

    def test_available_differentiators(self):
        """Test that all expected differentiators are registered."""
        available = get_available_differentiators()
        expected = [
            "forward",
            "backward",
            "central",
            "high_order",
            "complex",
            "aad",
            "richardson",
            "adaptive",
        ]
        for name in expected:
            assert name in available, f"Expected differentiator '{name}' not found"

    def test_get_differentiator_class_by_name(self):
        """Test getting differentiator class by primary name."""
        assert get_differentiator_class("central") is CentralDifference
        assert get_differentiator_class("forward") is ForwardDifference
        assert get_differentiator_class("complex") is ComplexStepDifferentiator

    def test_get_differentiator_class_by_alias(self):
        """Test getting differentiator class by alias."""
        # forward has alias ["fwd"]
        assert get_differentiator_class("fwd") is ForwardDifference

        # complex has aliases ["complex_step", "cs"]
        assert get_differentiator_class("cs") is ComplexStepDifferentiator
        assert get_differentiator_class("complex_step") is ComplexStepDifferentiator

        # aad has aliases ["auto", "jax", "autodiff"]
        from quantpricer.numerics.differentiation import AADDifferentiator
        assert get_differentiator_class("auto") is AADDifferentiator
        assert get_differentiator_class("jax") is AADDifferentiator

    def test_get_differentiator_info(self):
        """Test getting differentiator info."""
        info = get_differentiator_info("central")
        assert info is not None
        assert info.name == "central"
        assert "center" in info.aliases or "symmetric" in info.aliases
        assert info.category == "finite_difference"

    def test_differentiator_descriptions(self):
        """Test getting all differentiator descriptions."""
        descriptions = get_differentiator_descriptions()
        assert "central" in descriptions
        assert "O(h" in descriptions["central"]  # Should mention accuracy

    def test_factory_function_uses_registry(self):
        """Test that get_differentiator uses the registry."""
        diff = get_differentiator("central", h=1e-6)
        assert isinstance(diff, CentralDifference)

        # Test with alias
        diff2 = get_differentiator("fwd", h=1e-6)
        assert isinstance(diff2, ForwardDifference)

    def test_factory_function_unknown_method(self):
        """Test that get_differentiator raises for unknown methods."""
        with pytest.raises(ValueError) as exc_info:
            get_differentiator("nonexistent")
        assert "nonexistent" in str(exc_info.value)


class TestRegistrySummary:
    """Tests for the registry summary function."""

    def test_summary_includes_all_methods(self):
        """Test that summary includes all registered methods."""
        summary = registry_summary()

        # Check for integrators
        assert "gauss_legendre" in summary
        assert "adaptive" in summary

        # Check for differentiators
        assert "central" in summary
        assert "complex" in summary

    def test_summary_format(self):
        """Test summary has expected format."""
        summary = registry_summary()
        assert "Registered Numerical Methods:" in summary
        assert "Integrators" in summary
        assert "Differentiators" in summary


class TestIntegrationWithNumericsConfig:
    """Test that registered methods work with NumericsConfig."""

    def test_integrator_integration_example(self):
        """Test using registered integrator for actual integration."""
        import numpy as np

        integrator = get_integrator("gauss_legendre", n_points=32)
        result = integrator.integrate(lambda x: x ** 2, 0, 1)
        assert abs(result.value - 1.0 / 3.0) < 1e-10

    def test_differentiator_integration_example(self):
        """Test using registered differentiator for actual differentiation."""
        import numpy as np

        diff = get_differentiator("central", h=1e-6)
        result = diff.derivative(np.sin, 0.0)
        assert abs(result - 1.0) < 1e-6  # cos(0) = 1

    def test_complex_step_accuracy(self):
        """Test that complex step achieves machine precision."""
        diff = get_differentiator("cs")  # Using alias
        result = diff.derivative(lambda x: x ** 3, 2.0)
        # Exact derivative of x^3 at x=2 is 3*4=12
        assert abs(result - 12.0) < 1e-12


# =============================================================================
# Additional Registry API Tests
# =============================================================================


class TestSolverRegistry:
    """Tests for solver registry API."""

    def test_get_solver_descriptions(self):
        """Test getting solver descriptions."""
        from quantpricer.numerics.registry import get_solver_descriptions

        descriptions = get_solver_descriptions()
        assert isinstance(descriptions, dict)

    def test_get_solver_info_unknown(self):
        """Test getting info for unknown solver returns None."""
        from quantpricer.numerics.registry import get_solver_info

        info = get_solver_info("nonexistent_solver_xyz")
        assert info is None


class TestOptimizerRegistry:
    """Tests for optimizer registry API."""

    def test_get_optimizer_descriptions(self):
        """Test getting optimizer descriptions."""
        from quantpricer.numerics.registry import get_optimizer_descriptions

        descriptions = get_optimizer_descriptions()
        assert isinstance(descriptions, dict)

    def test_get_optimizer_info_unknown(self):
        """Test getting info for unknown optimizer returns None."""
        from quantpricer.numerics.registry import get_optimizer_info

        info = get_optimizer_info("nonexistent_optimizer_xyz")
        assert info is None


class TestPathGeneratorRegistry:
    """Tests for path generator registry API."""

    def test_get_path_generator_descriptions(self):
        """Test getting path generator descriptions."""
        from quantpricer.numerics.registry import get_path_generator_descriptions

        descriptions = get_path_generator_descriptions()
        assert isinstance(descriptions, dict)

    def test_get_path_generator_info_unknown(self):
        """Test getting info for unknown path generator returns None."""
        from quantpricer.numerics.registry import get_path_generator_info

        info = get_path_generator_info("nonexistent_path_generator_xyz")
        assert info is None


class TestMCEngineRegistry:
    """Tests for MC engine registry API."""

    def test_get_mc_engine_descriptions(self):
        """Test getting MC engine descriptions."""
        from quantpricer.numerics.registry import get_mc_engine_descriptions

        descriptions = get_mc_engine_descriptions()
        assert isinstance(descriptions, dict)

    def test_get_mc_engine_info_unknown(self):
        """Test getting info for unknown MC engine returns None."""
        from quantpricer.numerics.registry import get_mc_engine_info

        info = get_mc_engine_info("nonexistent_mc_engine_xyz")
        assert info is None


class TestVarianceReductionRegistry:
    """Tests for variance reduction registry API."""

    def test_get_variance_reduction_descriptions(self):
        """Test getting variance reduction descriptions."""
        from quantpricer.numerics.registry import get_variance_reduction_descriptions

        descriptions = get_variance_reduction_descriptions()
        assert isinstance(descriptions, dict)

    def test_get_variance_reduction_info_unknown(self):
        """Test getting info for unknown variance reduction returns None."""
        from quantpricer.numerics.registry import get_variance_reduction_info

        info = get_variance_reduction_info("nonexistent_variance_reduction_xyz")
        assert info is None


class TestCopulaRegistry:
    """Tests for copula registry API."""

    def test_get_copula_descriptions(self):
        """Test getting copula descriptions."""
        from quantpricer.numerics.registry import get_copula_descriptions

        descriptions = get_copula_descriptions()
        assert isinstance(descriptions, dict)

    def test_get_copula_info_unknown(self):
        """Test getting info for unknown copula returns None."""
        from quantpricer.numerics.registry import get_copula_info

        info = get_copula_info("nonexistent_copula_xyz")
        assert info is None

    def test_get_copula_class_unknown(self):
        """Test getting class for unknown copula returns None."""
        from quantpricer.numerics.registry import get_copula_class

        cls = get_copula_class("nonexistent_copula_xyz")
        assert cls is None


class TestLinalgBackendRegistry:
    """Tests for linear algebra backend registry API."""

    def test_register_and_get_linalg_backend(self):
        """Test registering and retrieving linalg backend."""
        from quantpricer.numerics.registry import (
            register_linalg_backend,
            get_available_linalg_backends,
            get_linalg_backend_descriptions,
            get_linalg_backend_info,
            get_linalg_backend_class,
        )

        @register_linalg_backend(
            "test_linalg",
            description="Test linalg backend",
            aliases=["tla"],
        )
        class TestLinalgBackend:
            pass

        # Test all functions
        available = get_available_linalg_backends()
        assert "test_linalg" in available

        descriptions = get_linalg_backend_descriptions()
        assert isinstance(descriptions, dict)

        info = get_linalg_backend_info("test_linalg")
        assert info is not None
        assert info.name == "test_linalg"

        cls = get_linalg_backend_class("test_linalg")
        assert cls is TestLinalgBackend

    def test_get_linalg_backend_info_unknown(self):
        """Test getting info for unknown linalg backend returns None."""
        from quantpricer.numerics.registry import get_linalg_backend_info

        info = get_linalg_backend_info("nonexistent_linalg_xyz")
        assert info is None

    def test_get_linalg_backend_class_unknown(self):
        """Test getting class for unknown linalg backend returns None."""
        from quantpricer.numerics.registry import get_linalg_backend_class

        cls = get_linalg_backend_class("nonexistent_linalg_xyz")
        assert cls is None


class TestGlobalOptimizerRegistry:
    """Tests for global optimizer registry API."""

    def test_get_global_optimizer_descriptions(self):
        """Test getting global optimizer descriptions."""
        from quantpricer.numerics.registry import get_global_optimizer_descriptions

        descriptions = get_global_optimizer_descriptions()
        assert isinstance(descriptions, dict)

    def test_get_global_optimizer_info_unknown(self):
        """Test getting info for unknown global optimizer returns None."""
        from quantpricer.numerics.registry import get_global_optimizer_info

        info = get_global_optimizer_info("nonexistent_global_optimizer_xyz")
        assert info is None


class TestMultidimSolverRegistry:
    """Tests for multi-dimensional solver registry API."""

    def test_get_multidim_solver_descriptions(self):
        """Test getting multidim solver descriptions."""
        from quantpricer.numerics.registry import get_multidim_solver_descriptions

        descriptions = get_multidim_solver_descriptions()
        assert isinstance(descriptions, dict)

    def test_get_multidim_solver_info_unknown(self):
        """Test getting info for unknown multidim solver returns None."""
        from quantpricer.numerics.registry import get_multidim_solver_info

        info = get_multidim_solver_info("nonexistent_multidim_solver_xyz")
        assert info is None
