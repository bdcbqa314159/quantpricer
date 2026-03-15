"""Tests for quantpricer.plugins module."""

import pytest
from unittest.mock import Mock, patch

from quantpricer.core.plugins import (
    PluginType,
    PluginInfo,
    PluginRegistry,
    get_registry,
    register_pricer,
    get_pricer,
    has_pricer,
    register_model,
    get_model,
    discover_plugins,
    list_plugins,
    pricer_for,
    model,
    PricerPlugin,
    ModelPlugin,
)


class TestPluginType:
    """Tests for PluginType enum."""

    def test_values(self):
        """Test enum values."""
        assert PluginType.PRICER.value == "pricer"
        assert PluginType.MODEL.value == "model"
        assert PluginType.CURVE.value == "curve"
        assert PluginType.INSTRUMENT.value == "instrument"
        assert PluginType.METHODOLOGY.value == "methodology"
        assert PluginType.SERIALIZER.value == "serializer"

    def test_is_string_enum(self):
        """Test that it's a string enum."""
        assert isinstance(PluginType.PRICER.value, str)


class TestPluginInfo:
    """Tests for PluginInfo dataclass."""

    def test_creation(self):
        """Test creating PluginInfo."""
        info = PluginInfo(
            name="TestPlugin",
            version="1.0.0",
            plugin_type=PluginType.PRICER,
        )

        assert info.name == "TestPlugin"
        assert info.version == "1.0.0"
        assert info.plugin_type == PluginType.PRICER
        assert info.target_type is None
        assert info.implementation is None
        assert info.metadata == {}

    def test_with_target_type(self):
        """Test with target type."""
        class MyInstrument:
            pass

        class MyPricer:
            pass

        info = PluginInfo(
            name="MyPricer",
            version="2.0.0",
            plugin_type=PluginType.PRICER,
            target_type=MyInstrument,
            implementation=MyPricer,
        )

        assert info.target_type == MyInstrument
        assert info.implementation == MyPricer

    def test_str_representation(self):
        """Test string representation."""
        info = PluginInfo(
            name="TestPlugin",
            version="1.0.0",
            plugin_type=PluginType.MODEL,
        )

        s = str(info)
        assert "TestPlugin" in s
        assert "1.0.0" in s
        assert "model" in s


class TestPluginRegistry:
    """Tests for PluginRegistry class."""

    def setup_method(self):
        """Reset singleton before each test."""
        PluginRegistry._instance = None
        self.registry = PluginRegistry()

    def teardown_method(self):
        """Clean up registry."""
        if self.registry:
            self.registry.clear()

    def test_singleton(self):
        """Test that PluginRegistry is a singleton."""
        reg1 = PluginRegistry()
        reg2 = PluginRegistry()
        assert reg1 is reg2

    def test_register_pricer(self):
        """Test registering a pricer."""
        class MyInstrument:
            pass

        class MyPricer:
            pass

        self.registry.register_pricer(MyInstrument, MyPricer)

        assert self.registry.has_pricer(MyInstrument)
        assert self.registry.get_pricer_class(MyInstrument) == MyPricer

    def test_register_pricer_duplicate_error(self):
        """Test error on duplicate registration."""
        class MyInstrument:
            pass

        class MyPricer1:
            pass

        class MyPricer2:
            pass

        self.registry.register_pricer(MyInstrument, MyPricer1)

        with pytest.raises(ValueError, match="already registered"):
            self.registry.register_pricer(MyInstrument, MyPricer2)

    def test_register_pricer_override(self):
        """Test overriding pricer registration."""
        class MyInstrument:
            pass

        class MyPricer1:
            pass

        class MyPricer2:
            pass

        self.registry.register_pricer(MyInstrument, MyPricer1)
        self.registry.register_pricer(MyInstrument, MyPricer2, override=True)

        assert self.registry.get_pricer_class(MyInstrument) == MyPricer2

    def test_get_pricer(self):
        """Test getting a pricer instance."""
        class MyInstrument:
            pass

        class MyPricer:
            def __init__(self, instrument):
                self.instrument = instrument
                self.initialized = True

        self.registry.register_pricer(MyInstrument, MyPricer)

        instrument = MyInstrument()
        pricer = self.registry.get_pricer(instrument)

        assert isinstance(pricer, MyPricer)
        assert pricer.initialized is True
        assert pricer.instrument is instrument

    def test_get_pricer_inheritance(self):
        """Test getting pricer for subclass."""
        class BaseInstrument:
            pass

        class ChildInstrument(BaseInstrument):
            pass

        class BasePricer:
            def __init__(self, instrument):
                self.instrument = instrument

        self.registry.register_pricer(BaseInstrument, BasePricer)

        child = ChildInstrument()
        pricer = self.registry.get_pricer(child)

        assert isinstance(pricer, BasePricer)
        assert pricer.instrument is child

    def test_get_pricer_not_found(self):
        """Test error when pricer not found."""
        class UnknownInstrument:
            pass

        instrument = UnknownInstrument()

        with pytest.raises(ValueError, match="No pricer registered"):
            self.registry.get_pricer(instrument)

    def test_has_pricer(self):
        """Test has_pricer method."""
        class MyInstrument:
            pass

        class MyPricer:
            pass

        assert not self.registry.has_pricer(MyInstrument)

        self.registry.register_pricer(MyInstrument, MyPricer)

        assert self.registry.has_pricer(MyInstrument)

    def test_register_model(self):
        """Test registering a model."""
        class MyModel:
            pass

        self.registry.register_model("my_model", MyModel)

        assert self.registry.get_model("my_model") == MyModel

    def test_register_model_duplicate_error(self):
        """Test error on duplicate model registration."""
        class Model1:
            pass

        class Model2:
            pass

        self.registry.register_model("test_model", Model1)

        with pytest.raises(ValueError, match="already registered"):
            self.registry.register_model("test_model", Model2)

    def test_register_model_override(self):
        """Test overriding model registration."""
        class Model1:
            pass

        class Model2:
            pass

        self.registry.register_model("test_model", Model1)
        self.registry.register_model("test_model", Model2, override=True)

        assert self.registry.get_model("test_model") == Model2

    def test_get_model_not_found(self):
        """Test get_model returns None when not found."""
        result = self.registry.get_model("nonexistent")
        assert result is None

    def test_register_curve(self):
        """Test registering a curve."""
        class MyCurve:
            pass

        self.registry.register_curve("my_curve", MyCurve)

        assert self.registry.get_curve("my_curve") == MyCurve

    def test_register_curve_duplicate_error(self):
        """Test error on duplicate curve registration."""
        class Curve1:
            pass

        class Curve2:
            pass

        self.registry.register_curve("test_curve", Curve1)

        with pytest.raises(ValueError, match="already registered"):
            self.registry.register_curve("test_curve", Curve2)

    def test_register_serializer(self):
        """Test registering a serializer."""
        class MyClass:
            pass

        def serializer(obj):
            return {"data": "serialized"}

        def deserializer(data):
            return MyClass()

        self.registry.register_serializer(MyClass, serializer, deserializer)

        result = self.registry.get_serializer(MyClass)
        assert result is not None
        assert result[0] == serializer
        assert result[1] == deserializer

    def test_register_serializer_duplicate_error(self):
        """Test error on duplicate serializer registration."""
        class MyClass:
            pass

        def serializer(obj):
            return {}

        def deserializer(data):
            return MyClass()

        self.registry.register_serializer(MyClass, serializer, deserializer)

        with pytest.raises(ValueError, match="already registered"):
            self.registry.register_serializer(MyClass, serializer, deserializer)

    def test_list_plugins(self):
        """Test listing all plugins."""
        class Inst1:
            pass

        class Pricer1:
            pass

        class Model1:
            pass

        self.registry.register_pricer(Inst1, Pricer1, name="pricer1")
        self.registry.register_model("model1", Model1)

        plugins = self.registry.list_plugins()
        assert len(plugins) >= 2

    def test_list_plugins_filtered(self):
        """Test listing plugins filtered by type."""
        class Inst1:
            pass

        class Pricer1:
            pass

        class Model1:
            pass

        self.registry.register_pricer(Inst1, Pricer1)
        self.registry.register_model("model1", Model1)

        pricer_plugins = self.registry.list_plugins(PluginType.PRICER)
        assert len(pricer_plugins) == 1
        assert pricer_plugins[0].plugin_type == PluginType.PRICER

    def test_list_pricers(self):
        """Test listing all pricers."""
        class Inst1:
            pass

        class Inst2:
            pass

        class Pricer1:
            pass

        class Pricer2:
            pass

        self.registry.register_pricer(Inst1, Pricer1)
        self.registry.register_pricer(Inst2, Pricer2)

        pricers = self.registry.list_pricers()
        assert "Inst1" in pricers
        assert "Inst2" in pricers
        assert pricers["Inst1"] == "Pricer1"
        assert pricers["Inst2"] == "Pricer2"

    def test_list_models(self):
        """Test listing all models."""
        class Model1:
            pass

        class Model2:
            pass

        self.registry.register_model("model1", Model1)
        self.registry.register_model("model2", Model2)

        models = self.registry.list_models()
        assert "model1" in models
        assert "model2" in models

    def test_clear(self):
        """Test clearing all registrations."""
        class Inst1:
            pass

        class Pricer1:
            pass

        self.registry.register_pricer(Inst1, Pricer1)
        self.registry.register_model("model1", Pricer1)

        self.registry.clear()

        assert not self.registry.has_pricer(Inst1)
        assert self.registry.get_model("model1") is None
        assert len(self.registry.list_plugins()) == 0


class TestGlobalFunctions:
    """Tests for global convenience functions."""

    def setup_method(self):
        """Reset registry before each test."""
        PluginRegistry._instance = None
        self.registry = get_registry()

    def teardown_method(self):
        """Clean up registry."""
        self.registry.clear()

    def test_get_registry(self):
        """Test get_registry returns the global registry."""
        reg = get_registry()
        assert isinstance(reg, PluginRegistry)

    def test_register_pricer_function(self):
        """Test register_pricer function."""
        class MyInstrument:
            pass

        class MyPricer:
            pass

        register_pricer(MyInstrument, MyPricer)

        assert has_pricer(MyInstrument)

    def test_get_pricer_function(self):
        """Test get_pricer function."""
        class MyInstrument:
            pass

        class MyPricer:
            def __init__(self, instrument):
                self.instrument = instrument

        register_pricer(MyInstrument, MyPricer)

        instrument = MyInstrument()
        pricer = get_pricer(instrument)
        assert isinstance(pricer, MyPricer)
        assert pricer.instrument is instrument

    def test_has_pricer_function(self):
        """Test has_pricer function."""
        class MyInstrument:
            pass

        assert not has_pricer(MyInstrument)

    def test_register_model_function(self):
        """Test register_model function."""
        class MyModel:
            pass

        register_model("my_model", MyModel)

        assert get_model("my_model") == MyModel

    def test_get_model_function(self):
        """Test get_model function."""
        result = get_model("nonexistent")
        assert result is None

    def test_list_plugins_function(self):
        """Test list_plugins function."""
        plugins = list_plugins()
        assert isinstance(plugins, list)


class TestPricerForDecorator:
    """Tests for @pricer_for decorator."""

    def setup_method(self):
        """Reset registry before each test."""
        PluginRegistry._instance = None
        self.registry = get_registry()

    def teardown_method(self):
        """Clean up registry."""
        self.registry.clear()

    def test_decorator_registers_pricer(self):
        """Test that decorator registers the pricer."""
        class MyInstrument:
            pass

        @pricer_for(MyInstrument)
        class MyPricer:
            def price(self, instrument, context):
                return {"npv": 100.0}

        assert has_pricer(MyInstrument)
        assert self.registry.get_pricer_class(MyInstrument) == MyPricer

    def test_decorator_with_custom_name(self):
        """Test decorator with custom name."""
        class MyInstrument:
            pass

        @pricer_for(MyInstrument, name="CustomPricer")
        class MyPricer:
            pass

        plugins = self.registry.list_plugins(PluginType.PRICER)
        assert any(p.name == "CustomPricer" for p in plugins)

    def test_decorator_with_version(self):
        """Test decorator with version."""
        class MyInstrument:
            pass

        @pricer_for(MyInstrument, version="2.0.0")
        class MyPricer:
            pass

        plugins = self.registry.list_plugins(PluginType.PRICER)
        assert any(p.version == "2.0.0" for p in plugins)


class TestModelDecorator:
    """Tests for @model decorator."""

    def setup_method(self):
        """Reset registry before each test."""
        PluginRegistry._instance = None
        self.registry = get_registry()

    def teardown_method(self):
        """Clean up registry."""
        self.registry.clear()

    def test_decorator_registers_model(self):
        """Test that decorator registers the model."""
        @model("test_model")
        class MyModel:
            def calibrate(self, data):
                pass

        assert get_model("test_model") == MyModel

    def test_decorator_with_version(self):
        """Test decorator with version."""
        @model("versioned_model", version="3.0.0")
        class MyModel:
            pass

        plugins = self.registry.list_plugins(PluginType.MODEL)
        assert any(p.version == "3.0.0" and p.name == "versioned_model" for p in plugins)


class TestPricerPlugin:
    """Tests for PricerPlugin base class."""

    def test_has_name_and_version(self):
        """Test that base class has name and version."""
        plugin = PricerPlugin()
        assert hasattr(plugin, 'name')
        assert hasattr(plugin, 'version')

    def test_price_not_implemented(self):
        """Test that price raises NotImplementedError."""
        plugin = PricerPlugin()

        with pytest.raises(NotImplementedError):
            plugin.price(Mock(), Mock())

    def test_validate_default(self):
        """Test that validate returns True by default."""
        plugin = PricerPlugin()
        result = plugin.validate(Mock())
        assert result is True

    def test_subclass_implementation(self):
        """Test that subclass can implement price."""
        class MyPricer(PricerPlugin):
            name = "MyPricer"
            version = "1.0.0"

            def price(self, instrument, context, **kwargs):
                return {"npv": 100.0}

        pricer = MyPricer()
        result = pricer.price(Mock(), Mock())
        assert result["npv"] == 100.0


class TestModelPlugin:
    """Tests for ModelPlugin base class."""

    def test_has_name_and_version(self):
        """Test that base class has name and version."""
        plugin = ModelPlugin()
        assert hasattr(plugin, 'name')
        assert hasattr(plugin, 'version')

    def test_calibrate_not_implemented(self):
        """Test that calibrate raises NotImplementedError."""
        plugin = ModelPlugin()

        with pytest.raises(NotImplementedError):
            plugin.calibrate(Mock())

    def test_subclass_implementation(self):
        """Test that subclass can implement calibrate."""
        class MyModel(ModelPlugin):
            name = "MyModel"
            version = "1.0.0"

            def calibrate(self, market_data, **kwargs):
                return {"alpha": 0.2}

        model = MyModel()
        result = model.calibrate(Mock())
        assert result["alpha"] == 0.2


class TestDiscoverPlugins:
    """Tests for discover_plugins function."""

    def setup_method(self):
        """Reset registry before each test."""
        PluginRegistry._instance = None
        self.registry = get_registry()

    def teardown_method(self):
        """Clean up registry."""
        self.registry.clear()

    def test_discover_with_no_plugins(self):
        """Test discover_plugins when no plugins installed."""
        # Use a group name that doesn't exist
        plugins = discover_plugins("nonexistent.plugins.group")
        assert isinstance(plugins, list)

    def test_discover_returns_list_for_unknown_group(self):
        """Test that discover returns empty list for unknown entry point group."""
        # Using a non-existent group should return empty list
        plugins = self.registry.discover_plugins("completely.fake.entry.point.group.12345")
        assert isinstance(plugins, list)
        assert len(plugins) == 0

    def test_discover_handles_import_error(self):
        """Test that import errors are handled gracefully and logged."""
        mock_ep = Mock()
        mock_ep.name = "failing_plugin"
        mock_ep.load.side_effect = ImportError("Missing dependency: some_module")

        with patch('importlib.metadata.entry_points', return_value=[mock_ep]):
            with patch('quantpricer.core.plugins.logger') as mock_logger:
                plugins = self.registry.discover_plugins("test.group")

        # Plugin should not be loaded
        assert len(plugins) == 0
        # Error should be logged with exc_info for traceback
        mock_logger.error.assert_called_once()
        call_args = mock_logger.error.call_args
        assert "failing_plugin" in call_args[0][0]
        assert call_args[1].get('exc_info') is True

    def test_discover_handles_general_exception(self):
        """Test that general exceptions are handled gracefully and logged."""
        mock_ep = Mock()
        mock_ep.name = "broken_plugin"
        mock_ep.load.side_effect = ValueError("Plugin initialization failed")

        with patch('importlib.metadata.entry_points', return_value=[mock_ep]):
            with patch('quantpricer.core.plugins.logger') as mock_logger:
                plugins = self.registry.discover_plugins("test.group")

        # Plugin should not be loaded
        assert len(plugins) == 0
        # Error should be logged with exc_info for traceback
        mock_logger.error.assert_called_once()
        call_args = mock_logger.error.call_args
        assert "broken_plugin" in call_args[0][0]
        assert call_args[1].get('exc_info') is True

    def test_discover_warns_non_callable(self):
        """Test that non-callable entry points are logged as warnings."""
        mock_ep = Mock()
        mock_ep.name = "non_callable_plugin"
        mock_ep.load.return_value = "not a function"  # String, not callable

        with patch('importlib.metadata.entry_points', return_value=[mock_ep]):
            with patch('quantpricer.core.plugins.logger') as mock_logger:
                plugins = self.registry.discover_plugins("test.group")

        # Plugin should not be loaded
        assert len(plugins) == 0
        # Warning should be logged
        mock_logger.warning.assert_called_once()
        call_args = mock_logger.warning.call_args
        assert "non_callable_plugin" in call_args[0][0]
        assert "not callable" in call_args[0][0]

    def test_discover_successful_plugin(self):
        """Test that successful plugin loading is logged."""
        def register_func(registry):
            pass  # Successful registration

        mock_ep = Mock()
        mock_ep.name = "good_plugin"
        mock_ep.load.return_value = register_func

        with patch('importlib.metadata.entry_points', return_value=[mock_ep]):
            with patch('quantpricer.core.plugins.logger') as mock_logger:
                plugins = self.registry.discover_plugins("test.group")

        # Plugin should be loaded
        assert len(plugins) == 1
        assert plugins[0].name == "good_plugin"
        # Info should be logged
        mock_logger.info.assert_called_once()
        call_args = mock_logger.info.call_args
        assert "good_plugin" in call_args[0][0]


class TestPluginDependencyResolution:
    """Tests for plugin dependency resolution."""

    def setup_method(self):
        """Reset singleton before each test."""
        PluginRegistry._instance = None
        self.registry = PluginRegistry()

    def teardown_method(self):
        """Clean up registry."""
        if self.registry:
            self.registry.clear()

    def test_resolve_load_order_simple(self):
        """Test resolving simple dependency chain."""
        specs = [
            {'name': 'plugin_b', 'dependencies': ['plugin_a']},
            {'name': 'plugin_a', 'dependencies': []},
        ]

        ordered = self.registry.resolve_load_order(specs)
        names = [p['name'] for p in ordered]

        assert names.index('plugin_a') < names.index('plugin_b')

    def test_resolve_load_order_complex(self):
        """Test resolving complex dependency graph."""
        specs = [
            {'name': 'plugin_c', 'dependencies': ['plugin_a', 'plugin_b']},
            {'name': 'plugin_b', 'dependencies': ['plugin_a']},
            {'name': 'plugin_a', 'dependencies': []},
        ]

        ordered = self.registry.resolve_load_order(specs)
        names = [p['name'] for p in ordered]

        # plugin_a must come before plugin_b and plugin_c
        assert names.index('plugin_a') < names.index('plugin_b')
        assert names.index('plugin_a') < names.index('plugin_c')
        # plugin_b must come before plugin_c
        assert names.index('plugin_b') < names.index('plugin_c')

    def test_resolve_load_order_no_dependencies(self):
        """Test resolving plugins with no dependencies."""
        specs = [
            {'name': 'plugin_a', 'dependencies': []},
            {'name': 'plugin_b', 'dependencies': []},
            {'name': 'plugin_c', 'dependencies': []},
        ]

        ordered = self.registry.resolve_load_order(specs)
        names = [p['name'] for p in ordered]

        # All plugins should be present (order doesn't matter)
        assert set(names) == {'plugin_a', 'plugin_b', 'plugin_c'}

    def test_resolve_load_order_circular_dependency(self):
        """Test that circular dependencies raise ValueError."""
        specs = [
            {'name': 'plugin_a', 'dependencies': ['plugin_b']},
            {'name': 'plugin_b', 'dependencies': ['plugin_a']},
        ]

        with pytest.raises(ValueError, match="Circular dependency"):
            self.registry.resolve_load_order(specs)

    def test_resolve_load_order_external_dependency(self):
        """Test that external dependencies are handled gracefully."""
        specs = [
            {'name': 'plugin_a', 'dependencies': ['external_plugin']},
        ]

        # Should not raise - external_plugin is not in our list
        ordered = self.registry.resolve_load_order(specs)
        assert len(ordered) == 1
        assert ordered[0]['name'] == 'plugin_a'

    def test_resolve_load_order_preserves_other_fields(self):
        """Test that other fields in specs are preserved."""
        specs = [
            {'name': 'plugin_a', 'dependencies': [], 'version': '1.0.0', 'path': '/some/path'},
        ]

        ordered = self.registry.resolve_load_order(specs)

        assert ordered[0]['version'] == '1.0.0'
        assert ordered[0]['path'] == '/some/path'

    def test_resolve_load_order_missing_dependencies_field(self):
        """Test plugins without dependencies field."""
        specs = [
            {'name': 'plugin_a'},  # No dependencies field
            {'name': 'plugin_b', 'dependencies': ['plugin_a']},
        ]

        ordered = self.registry.resolve_load_order(specs)
        names = [p['name'] for p in ordered]

        assert names.index('plugin_a') < names.index('plugin_b')

    def test_get_dependency_graph_empty(self):
        """Test dependency graph when no plugins registered."""
        graph = self.registry.get_dependency_graph()
        assert graph == {}

    def test_get_dependency_graph_with_plugins(self):
        """Test dependency graph with registered plugins."""
        class Inst1:
            pass

        class Pricer1:
            pass

        self.registry.register_pricer(
            Inst1, Pricer1, name="pricer1",
            dependencies=["base_pricer", "math_utils"]
        )

        graph = self.registry.get_dependency_graph()

        assert "pricer1" in graph
        assert "base_pricer" in graph["pricer1"]
        assert "math_utils" in graph["pricer1"]

    def test_plugin_info_dependencies_field(self):
        """Test PluginInfo includes dependencies in string representation."""
        info = PluginInfo(
            name="TestPlugin",
            version="1.0.0",
            plugin_type=PluginType.PRICER,
            dependencies=["dep1", "dep2"],
        )

        s = str(info)
        assert "deps=" in s
        assert "dep1" in s or "dep2" in s

    def test_plugin_info_no_dependencies(self):
        """Test PluginInfo string without dependencies."""
        info = PluginInfo(
            name="TestPlugin",
            version="1.0.0",
            plugin_type=PluginType.PRICER,
            dependencies=[],
        )

        s = str(info)
        assert "deps=" not in s


class TestPluginProtocolProperties:
    """Tests for Plugin protocol property stubs (lines 74, 79)."""

    def test_plugin_protocol_is_runtime_checkable(self):
        """Test that Plugin protocol can be checked at runtime."""
        from quantpricer.core.plugins import Plugin

        class MyPlugin:
            @property
            def name(self) -> str:
                return "test"

            @property
            def version(self) -> str:
                return "1.0"

        assert isinstance(MyPlugin(), Plugin)

    def test_plugin_protocol_rejects_non_conforming(self):
        """Test that non-conforming objects are not Plugin instances."""
        from quantpricer.core.plugins import Plugin

        class NotAPlugin:
            pass

        assert not isinstance(NotAPlugin(), Plugin)


class TestGetPricerBaseClassMatch:
    """Test get_pricer base class matching (line 206)."""

    def test_pricer_base_class_match(self):
        """Test that get_pricer matches via isinstance for base classes."""
        registry = get_registry()

        class BaseInstrument:
            pass

        class DerivedInstrument(BaseInstrument):
            pass

        class MockPricer:
            def __init__(self, instrument):
                self.instrument = instrument

        registry.register_pricer(BaseInstrument, MockPricer)

        derived = DerivedInstrument()
        pricer = registry.get_pricer(derived)
        assert isinstance(pricer, MockPricer)
        assert pricer.instrument is derived


class TestPricingConventions:
    """Tests for PricingConventions dataclass (line 59)."""

    def test_create_model(self):
        """Test PricingConventions.create_model() instantiates model."""
        from quantpricer.core.pricing_conventions import PricingConventions
        from quantpricer.core.enums import DayCountConvention, VolType

        class MockModel:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

        conv = PricingConventions(
            model_class=MockModel,
            vol_type=VolType.LOGNORMAL,
            day_count=DayCountConvention.ACT_360,
        )

        model = conv.create_model(forward=0.02, strike=0.025, vol=0.2, time=1.0)
        assert isinstance(model, MockModel)
        assert model.kwargs["forward"] == 0.02
        assert model.kwargs["strike"] == 0.025

    def test_pricing_conventions_frozen(self):
        """Test PricingConventions is immutable."""
        from quantpricer.core.pricing_conventions import PricingConventions
        from quantpricer.core.enums import DayCountConvention, VolType

        class MockModel:
            pass

        conv = PricingConventions(
            model_class=MockModel,
            vol_type=VolType.NORMAL,
            day_count=DayCountConvention.ACT_365,
            shift=0.03,
        )

        with pytest.raises(AttributeError):
            conv.shift = 0.05

    def test_pricing_conventions_default_shift(self):
        """Test PricingConventions default shift is 0.0."""
        from quantpricer.core.pricing_conventions import PricingConventions
        from quantpricer.core.enums import DayCountConvention, VolType

        class MockModel:
            pass

        conv = PricingConventions(
            model_class=MockModel,
            vol_type=VolType.LOGNORMAL,
            day_count=DayCountConvention.ACT_360,
        )
        assert conv.shift == 0.0


class TestPluginDiscoverPython39Fallback:
    """Tests for plugin discovery Python 3.9 fallback (lines 346-354)."""

    def test_entry_points_typeerror_fallback(self):
        """Test fallback when entry_points(group=...) raises TypeError (Python 3.9)."""
        from unittest.mock import patch, MagicMock
        from quantpricer.core.plugins import PluginRegistry

        registry = PluginRegistry()

        call_count = 0

        def mock_entry_points(**kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1 and 'group' in kwargs:
                raise TypeError("entry_points() got an unexpected keyword argument 'group'")
            # Python 3.9 path: return dict-like
            return {}

        with patch('importlib.metadata.entry_points', side_effect=mock_entry_points):
            result = registry.discover_plugins()
            assert result == []

    def test_entry_points_import_error_fallback(self):
        """Test fallback when importlib.metadata is not available (lines 352-354)."""
        from unittest.mock import patch
        from quantpricer.core.plugins import PluginRegistry
        import builtins

        registry = PluginRegistry()

        original_import = builtins.__import__

        def mock_import(name, *args, **kwargs):
            if name == "importlib.metadata":
                raise ImportError("No module named 'importlib.metadata'")
            return original_import(name, *args, **kwargs)

        with patch.object(builtins, '__import__', side_effect=mock_import):
            result = registry.discover_plugins()
            assert result == []


class TestGetPricerBaseClassIteration:
    """Test get_pricer iterating past non-matching base classes (206->205)."""

    def test_get_pricer_skips_non_matching_base(self):
        """When instrument doesn't match the first registered base class,
        the for loop continues to the next entry (branch 206->205)."""
        from quantpricer.core.plugins import PluginRegistry

        class Base1:
            pass

        class Base2:
            pass

        class MyInstrument(Base2):
            pass

        class Pricer1:
            def __init__(self, inst):
                self.inst = inst

        class Pricer2:
            def __init__(self, inst):
                self.inst = inst

        registry = PluginRegistry()
        registry.register_pricer(Base1, Pricer1)
        registry.register_pricer(Base2, Pricer2)

        instrument = MyInstrument()
        # type(instrument) is MyInstrument, not a direct key match
        # for loop: Base1 → isinstance fails (206->205), Base2 → isinstance succeeds
        pricer = registry.get_pricer(instrument)
        assert isinstance(pricer, Pricer2)
