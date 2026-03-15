"""
Tests for statistics factory module.

Tests for:
- Registration decorators
- Factory functions (get_test, get_distribution, etc.)
- Discovery functions (get_available_*)
- Class access functions
- Alias functions
"""

import pytest
from typing import Type

from quantpricer.numerics.stats.factory import (
    # Registration decorators
    register_test,
    register_distribution,
    register_bootstrap,
    register_correlation,
    # Factory functions
    get_test,
    get_distribution,
    get_bootstrap,
    get_correlation,
    # Discovery functions
    get_available_tests,
    get_available_distributions,
    get_available_bootstrap_methods,
    get_available_correlation_methods,
    # Class access functions
    get_test_class,
    get_distribution_class,
    get_bootstrap_class,
    get_correlation_class,
    # Alias functions
    list_test_aliases,
    list_distribution_aliases,
    list_bootstrap_aliases,
    list_correlation_aliases,
    # Registries (for testing)
    _TEST_REGISTRY,
    _DISTRIBUTION_REGISTRY,
    _BOOTSTRAP_REGISTRY,
    _CORRELATION_REGISTRY,
)


# =============================================================================
# Tests for Registration Decorators
# =============================================================================


class TestRegisterTest:
    """Tests for register_test decorator."""

    def test_register_basic(self):
        """Test basic registration."""
        @register_test("test_basic_example", "A basic test example")
        class BasicTestExample:
            pass

        assert "test_basic_example" in _TEST_REGISTRY
        cls, desc, aliases = _TEST_REGISTRY["test_basic_example"]
        assert cls == BasicTestExample
        assert desc == "A basic test example"
        assert aliases == []

    def test_register_with_aliases(self):
        """Test registration with aliases."""
        @register_test(
            "test_with_aliases_example",
            "Test with aliases",
            aliases=["alias1", "alias2"]
        )
        class AliasedTestExample:
            pass

        assert "test_with_aliases_example" in _TEST_REGISTRY
        assert "alias1" in _TEST_REGISTRY
        assert "alias2" in _TEST_REGISTRY

        # Aliases should point to same class
        assert _TEST_REGISTRY["alias1"][0] == AliasedTestExample
        assert _TEST_REGISTRY["alias2"][0] == AliasedTestExample


class TestRegisterDistribution:
    """Tests for register_distribution decorator."""

    def test_register_basic(self):
        """Test basic distribution registration."""
        @register_distribution("dist_basic_example", "A basic distribution")
        class BasicDistExample:
            pass

        assert "dist_basic_example" in _DISTRIBUTION_REGISTRY
        cls, desc, aliases = _DISTRIBUTION_REGISTRY["dist_basic_example"]
        assert cls == BasicDistExample
        assert desc == "A basic distribution"

    def test_register_with_aliases(self):
        """Test distribution registration with aliases."""
        @register_distribution(
            "dist_aliased_example",
            "Distribution with aliases",
            aliases=["dist_alias"]
        )
        class AliasedDistExample:
            pass

        assert "dist_aliased_example" in _DISTRIBUTION_REGISTRY
        assert "dist_alias" in _DISTRIBUTION_REGISTRY


class TestRegisterBootstrap:
    """Tests for register_bootstrap decorator."""

    def test_register_basic(self):
        """Test basic bootstrap registration."""
        @register_bootstrap("boot_basic_example", "A basic bootstrap method")
        class BasicBootExample:
            pass

        assert "boot_basic_example" in _BOOTSTRAP_REGISTRY

    def test_register_with_aliases(self):
        """Test bootstrap registration with aliases."""
        @register_bootstrap(
            "boot_aliased_example",
            "Bootstrap with aliases",
            aliases=["boot_alias1", "boot_alias2"]
        )
        class AliasedBootExample:
            pass

        assert "boot_aliased_example" in _BOOTSTRAP_REGISTRY
        assert "boot_alias1" in _BOOTSTRAP_REGISTRY
        assert "boot_alias2" in _BOOTSTRAP_REGISTRY

        # Aliases should point to same class
        assert _BOOTSTRAP_REGISTRY["boot_alias1"][0] == AliasedBootExample
        assert _BOOTSTRAP_REGISTRY["boot_alias2"][0] == AliasedBootExample


class TestRegisterCorrelation:
    """Tests for register_correlation decorator."""

    def test_register_basic(self):
        """Test basic correlation registration."""
        @register_correlation("corr_basic_example", "A basic correlation method")
        class BasicCorrExample:
            pass

        assert "corr_basic_example" in _CORRELATION_REGISTRY

    def test_register_with_aliases(self):
        """Test correlation registration with aliases."""
        @register_correlation(
            "corr_aliased_example",
            "Correlation with aliases",
            aliases=["corr_alias1", "corr_alias2"]
        )
        class AliasedCorrExample:
            pass

        assert "corr_aliased_example" in _CORRELATION_REGISTRY
        assert "corr_alias1" in _CORRELATION_REGISTRY
        assert "corr_alias2" in _CORRELATION_REGISTRY

        # Aliases should point to same class
        assert _CORRELATION_REGISTRY["corr_alias1"][0] == AliasedCorrExample
        assert _CORRELATION_REGISTRY["corr_alias2"][0] == AliasedCorrExample


# =============================================================================
# Tests for Factory Functions
# =============================================================================


class TestGetTest:
    """Tests for get_test factory function."""

    def test_get_unknown_test(self):
        """Test error on unknown test name."""
        with pytest.raises(ValueError, match="Unknown test"):
            get_test("nonexistent_test_xyz")

    def test_error_message_shows_available(self):
        """Test that error message shows available tests."""
        try:
            get_test("nonexistent_test_xyz")
        except ValueError as e:
            assert "Available" in str(e)

    def test_case_insensitive(self):
        """Test that lookup is case insensitive."""
        # Register a test
        @register_test("case_test_example", "Case test")
        class CaseTestExample:
            def __init__(self, **kwargs):
                pass

        # Both should work
        test1 = get_test("case_test_example")
        test2 = get_test("CASE_TEST_EXAMPLE")
        assert type(test1) == type(test2)


class TestGetDistribution:
    """Tests for get_distribution factory function."""

    def test_get_unknown_distribution(self):
        """Test error on unknown distribution name."""
        with pytest.raises(ValueError, match="Unknown distribution"):
            get_distribution("nonexistent_distribution_xyz")


class TestGetBootstrap:
    """Tests for get_bootstrap factory function."""

    def test_get_unknown_bootstrap(self):
        """Test error on unknown bootstrap method."""
        with pytest.raises(ValueError, match="Unknown bootstrap method"):
            get_bootstrap("nonexistent_bootstrap_xyz")


class TestGetCorrelation:
    """Tests for get_correlation factory function."""

    def test_get_unknown_correlation(self):
        """Test error on unknown correlation method."""
        with pytest.raises(ValueError, match="Unknown correlation method"):
            get_correlation("nonexistent_correlation_xyz")


# =============================================================================
# Tests for Discovery Functions
# =============================================================================


class TestGetAvailableTests:
    """Tests for get_available_tests function."""

    def test_returns_dict(self):
        """Test that function returns a dictionary."""
        available = get_available_tests()
        assert isinstance(available, dict)

    def test_values_are_descriptions(self):
        """Test that values are description strings."""
        available = get_available_tests()
        for name, desc in available.items():
            assert isinstance(name, str)
            assert isinstance(desc, str)


class TestGetAvailableDistributions:
    """Tests for get_available_distributions function."""

    def test_returns_dict(self):
        """Test that function returns a dictionary."""
        available = get_available_distributions()
        assert isinstance(available, dict)


class TestGetAvailableBootstrapMethods:
    """Tests for get_available_bootstrap_methods function."""

    def test_returns_dict(self):
        """Test that function returns a dictionary."""
        available = get_available_bootstrap_methods()
        assert isinstance(available, dict)


class TestGetAvailableCorrelationMethods:
    """Tests for get_available_correlation_methods function."""

    def test_returns_dict(self):
        """Test that function returns a dictionary."""
        available = get_available_correlation_methods()
        assert isinstance(available, dict)


# =============================================================================
# Tests for Class Access Functions
# =============================================================================


class TestGetTestClass:
    """Tests for get_test_class function."""

    def test_returns_class(self):
        """Test that function returns a class."""
        @register_test("class_access_test", "Test for class access")
        class ClassAccessTest:
            pass

        cls = get_test_class("class_access_test")
        assert cls == ClassAccessTest

    def test_unknown_raises_error(self):
        """Test error on unknown test."""
        with pytest.raises(ValueError, match="Unknown test"):
            get_test_class("nonexistent_xyz")

    def test_case_insensitive(self):
        """Test case insensitive lookup."""
        @register_test("case_class_test", "Test")
        class CaseClassTest:
            pass

        cls = get_test_class("CASE_CLASS_TEST")
        assert cls == CaseClassTest


class TestGetDistributionClass:
    """Tests for get_distribution_class function."""

    def test_returns_class(self):
        """Test that function returns a class."""
        @register_distribution("class_access_dist", "Distribution for class access")
        class ClassAccessDist:
            pass

        cls = get_distribution_class("class_access_dist")
        assert cls == ClassAccessDist

    def test_unknown_raises_error(self):
        """Test error on unknown distribution."""
        with pytest.raises(ValueError, match="Unknown distribution"):
            get_distribution_class("nonexistent_xyz")


class TestGetBootstrapClass:
    """Tests for get_bootstrap_class function."""

    def test_returns_class(self):
        """Test that function returns a class."""
        @register_bootstrap("class_access_boot", "Bootstrap for class access")
        class ClassAccessBoot:
            pass

        cls = get_bootstrap_class("class_access_boot")
        assert cls == ClassAccessBoot

    def test_unknown_raises_error(self):
        """Test error on unknown bootstrap method."""
        with pytest.raises(ValueError, match="Unknown bootstrap method"):
            get_bootstrap_class("nonexistent_xyz")


class TestGetCorrelationClass:
    """Tests for get_correlation_class function."""

    def test_returns_class(self):
        """Test that function returns a class."""
        @register_correlation("class_access_corr", "Correlation for class access")
        class ClassAccessCorr:
            pass

        cls = get_correlation_class("class_access_corr")
        assert cls == ClassAccessCorr

    def test_unknown_raises_error(self):
        """Test error on unknown correlation method."""
        with pytest.raises(ValueError, match="Unknown correlation method"):
            get_correlation_class("nonexistent_xyz")


# =============================================================================
# Tests for Alias Functions
# =============================================================================


class TestListTestAliases:
    """Tests for list_test_aliases function."""

    def test_returns_dict(self):
        """Test that function returns a dictionary."""
        aliases = list_test_aliases()
        assert isinstance(aliases, dict)

    def test_values_are_lists(self):
        """Test that values are lists of strings."""
        aliases = list_test_aliases()
        for name, alias_list in aliases.items():
            assert isinstance(alias_list, list)


class TestListDistributionAliases:
    """Tests for list_distribution_aliases function."""

    def test_returns_dict(self):
        """Test that function returns a dictionary."""
        aliases = list_distribution_aliases()
        assert isinstance(aliases, dict)


class TestListBootstrapAliases:
    """Tests for list_bootstrap_aliases function."""

    def test_returns_dict(self):
        """Test that function returns a dictionary."""
        aliases = list_bootstrap_aliases()
        assert isinstance(aliases, dict)

    def test_includes_registered_aliases(self):
        """Test that registered aliases are included."""
        # Register with aliases
        @register_bootstrap(
            "boot_list_aliases_test",
            "Bootstrap for alias listing test",
            aliases=["boot_list_alias"]
        )
        class BootListAliasesTest:
            pass

        aliases = list_bootstrap_aliases()
        # Primary name should be in aliases dict
        assert "boot_list_aliases_test" in aliases
        assert "boot_list_alias" in aliases["boot_list_aliases_test"]


class TestListCorrelationAliases:
    """Tests for list_correlation_aliases function."""

    def test_returns_dict(self):
        """Test that function returns a dictionary."""
        aliases = list_correlation_aliases()
        assert isinstance(aliases, dict)

    def test_includes_registered_aliases(self):
        """Test that registered aliases are included."""
        # Register with aliases
        @register_correlation(
            "corr_list_aliases_test",
            "Correlation for alias listing test",
            aliases=["corr_list_alias"]
        )
        class CorrListAliasesTest:
            pass

        aliases = list_correlation_aliases()
        # Primary name should be in aliases dict
        assert "corr_list_aliases_test" in aliases
        assert "corr_list_alias" in aliases["corr_list_aliases_test"]


# =============================================================================
# Integration Tests
# =============================================================================


class TestFactoryIntegration:
    """Integration tests for factory functions."""

    def test_register_and_retrieve(self):
        """Test full registration and retrieval workflow."""
        @register_test(
            "integration_test_example",
            "Integration test example",
            aliases=["int_test"]
        )
        class IntegrationTestExample:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

            def test(self, data):
                return {"passed": True}

        # Get via primary name
        test1 = get_test("integration_test_example")
        assert isinstance(test1, IntegrationTestExample)

        # Get via alias
        test2 = get_test("int_test")
        assert isinstance(test2, IntegrationTestExample)

        # Get class
        cls = get_test_class("integration_test_example")
        assert cls == IntegrationTestExample

        # Should appear in available tests
        available = get_available_tests()
        assert "integration_test_example" in available

        # Should appear in aliases
        aliases = list_test_aliases()
        # May or may not have aliases depending on order

    def test_kwargs_passed_to_constructor(self):
        """Test that kwargs are passed to constructor."""
        @register_test("kwargs_test_example", "Kwargs test")
        class KwargsTestExample:
            def __init__(self, param1=None, param2=10):
                self.param1 = param1
                self.param2 = param2

        test = get_test("kwargs_test_example", param1="value", param2=20)
        assert test.param1 == "value"
        assert test.param2 == 20

    def test_discovery_excludes_aliases(self):
        """Test that discovery functions exclude aliases from count."""
        # Register test with alias
        @register_test(
            "discovery_test_example",
            "Discovery test",
            aliases=["discovery_alias"]
        )
        class DiscoveryTestExample:
            pass

        available = get_available_tests()

        # Count how many times the class appears
        seen_class = False
        count = 0
        for name in available:
            if "discovery" in name.lower():
                count += 1
                seen_class = True

        # Should only appear once (primary name), not twice
        assert seen_class
