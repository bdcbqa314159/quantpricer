"""
QuantPricer Plugin Architecture.

Provides extensibility through a plugin system that allows:
- Custom pricers for new instrument types
- Custom models (volatility, rate models)
- Custom curves (discount, credit, etc.)
- Custom instruments

Usage:
    # Register a custom pricer
    >>> from quantpricer.core.plugins import register_pricer, pricer_for
    >>>
    >>> @pricer_for(MyCustomInstrument)
    ... class MyCustomPricer:
    ...     def price(self, instrument, context):
    ...         ...

    # Discover plugins from entry points
    >>> from quantpricer.core.plugins import discover_plugins
    >>> discover_plugins()  # Loads all installed plugins

Entry Points:
    Plugins can be registered via setuptools entry points:

    [project.entry-points."quantpricer.plugins"]
    my_plugin = "my_package.plugin:register"
"""

from __future__ import annotations

import importlib
import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import (
    Any,
    Callable,
    Dict,
    List,
    Optional,
    Protocol,
    Type,
    TypeVar,
    runtime_checkable,
)

logger = logging.getLogger(__name__)

T = TypeVar('T')


# =============================================================================
# Plugin Types
# =============================================================================

class PluginType(str, Enum):
    """Types of plugins that can be registered."""
    PRICER = "pricer"
    MODEL = "model"
    CURVE = "curve"
    INSTRUMENT = "instrument"
    METHODOLOGY = "methodology"
    SERIALIZER = "serializer"


@runtime_checkable
class Plugin(Protocol):
    """Protocol for plugins."""

    @property
    def name(self) -> str:
        """Plugin name."""
        ...  # pragma: no cover

    @property
    def version(self) -> str:
        """Plugin version."""
        ...  # pragma: no cover


@dataclass
class PluginInfo:
    """Information about a registered plugin."""
    name: str
    version: str
    plugin_type: PluginType
    target_type: Optional[Type] = None
    implementation: Optional[Type] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    dependencies: List[str] = field(default_factory=list)

    def __str__(self) -> str:
        deps = f", deps={self.dependencies}" if self.dependencies else ""
        return f"{self.name} v{self.version} ({self.plugin_type.value}{deps})"


# =============================================================================
# Plugin Registry
# =============================================================================

class PluginRegistry:
    """
    Central registry for all QuantPricer plugins.

    Manages registration, discovery, and lookup of plugins.

    Example:
        >>> registry = PluginRegistry()
        >>> registry.register_pricer(MyInstrument, MyPricer)
        >>> pricer = registry.get_pricer(my_instrument)
    """

    _instance: Optional["PluginRegistry"] = None

    def __new__(cls) -> "PluginRegistry":
        """Singleton pattern."""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return

        self._pricers: Dict[Type, Type] = {}
        self._models: Dict[str, Type] = {}
        self._curves: Dict[str, Type] = {}
        self._instruments: Dict[str, Type] = {}
        self._methodologies: Dict[str, Type] = {}
        self._serializers: Dict[Type, tuple] = {}  # (serializer, deserializer)
        self._plugins: List[PluginInfo] = []
        self._initialized = True

    # -------------------------------------------------------------------------
    # Pricer Registration
    # -------------------------------------------------------------------------

    def register_pricer(
        self,
        instrument_type: Type,
        pricer_type: Type,
        *,
        name: Optional[str] = None,
        version: str = "1.0.0",
        override: bool = False,
        dependencies: Optional[List[str]] = None,
    ) -> None:
        """
        Register a pricer for an instrument type.

        Args:
            instrument_type: The instrument class this pricer handles.
            pricer_type: The pricer class.
            name: Optional plugin name (defaults to pricer class name).
            version: Plugin version.
            override: If True, override existing registration.
            dependencies: List of plugin names this pricer depends on.

        Raises:
            ValueError: If instrument already has a pricer and override=False.
        """
        if instrument_type in self._pricers and not override:
            existing = self._pricers[instrument_type]
            raise ValueError(
                f"Pricer already registered for {instrument_type.__name__}: "
                f"{existing.__name__}. Use override=True to replace."
            )

        self._pricers[instrument_type] = pricer_type

        plugin_name = name or pricer_type.__name__
        self._plugins.append(PluginInfo(
            name=plugin_name,
            version=version,
            plugin_type=PluginType.PRICER,
            target_type=instrument_type,
            implementation=pricer_type,
            dependencies=dependencies or [],
        ))

        logger.debug(f"Registered pricer {pricer_type.__name__} for {instrument_type.__name__}")

    def get_pricer(self, instrument: Any) -> Any:
        """
        Get a pricer instance for an instrument.

        Args:
            instrument: The instrument to price.

        Returns:
            Instantiated pricer.

        Raises:
            ValueError: If no pricer is registered for the instrument type.
        """
        instrument_type = type(instrument)

        # Direct match
        if instrument_type in self._pricers:
            return self._pricers[instrument_type](instrument)

        # Check base classes
        for registered_type, pricer_type in self._pricers.items():
            if isinstance(instrument, registered_type):
                return pricer_type(instrument)

        raise ValueError(
            f"No pricer registered for {instrument_type.__name__}. "
            f"Register one with register_pricer() or @pricer_for decorator."
        )

    def get_pricer_class(self, instrument_type: Type) -> Optional[Type]:
        """Get the pricer class for an instrument type (without instantiating)."""
        return self._pricers.get(instrument_type)

    def has_pricer(self, instrument_type: Type) -> bool:
        """Check if a pricer is registered for an instrument type."""
        return instrument_type in self._pricers

    # -------------------------------------------------------------------------
    # Model Registration
    # -------------------------------------------------------------------------

    def register_model(
        self,
        name: str,
        model_type: Type,
        *,
        version: str = "1.0.0",
        override: bool = False,
    ) -> None:
        """
        Register a pricing model.

        Args:
            name: Model identifier (e.g., "heston", "sabr").
            model_type: The model class.
            version: Plugin version.
            override: If True, override existing registration.
        """
        if name in self._models and not override:
            raise ValueError(f"Model '{name}' already registered.")

        self._models[name] = model_type
        self._plugins.append(PluginInfo(
            name=name,
            version=version,
            plugin_type=PluginType.MODEL,
            implementation=model_type,
        ))

        logger.debug(f"Registered model: {name}")

    def get_model(self, name: str) -> Optional[Type]:
        """Get a model class by name."""
        return self._models.get(name)

    # -------------------------------------------------------------------------
    # Curve Registration
    # -------------------------------------------------------------------------

    def register_curve(
        self,
        name: str,
        curve_type: Type,
        *,
        version: str = "1.0.0",
        override: bool = False,
    ) -> None:
        """Register a curve type."""
        if name in self._curves and not override:
            raise ValueError(f"Curve '{name}' already registered.")

        self._curves[name] = curve_type
        self._plugins.append(PluginInfo(
            name=name,
            version=version,
            plugin_type=PluginType.CURVE,
            implementation=curve_type,
        ))

        logger.debug(f"Registered curve: {name}")

    def get_curve(self, name: str) -> Optional[Type]:
        """Get a curve class by name."""
        return self._curves.get(name)

    # -------------------------------------------------------------------------
    # Serializer Registration
    # -------------------------------------------------------------------------

    def register_serializer(
        self,
        target_type: Type,
        serializer: Callable[[Any], Dict],
        deserializer: Callable[[Dict], Any],
        *,
        version: str = "1.0.0",
        override: bool = False,
    ) -> None:
        """
        Register custom serialization for a type.

        Args:
            target_type: The type to serialize.
            serializer: Function to convert object to dict.
            deserializer: Function to create object from dict.
        """
        if target_type in self._serializers and not override:
            raise ValueError(f"Serializer already registered for {target_type.__name__}")

        self._serializers[target_type] = (serializer, deserializer)
        self._plugins.append(PluginInfo(
            name=f"{target_type.__name__}Serializer",
            version=version,
            plugin_type=PluginType.SERIALIZER,
            target_type=target_type,
        ))

    def get_serializer(self, target_type: Type) -> Optional[tuple]:
        """Get serializer/deserializer for a type."""
        return self._serializers.get(target_type)

    # -------------------------------------------------------------------------
    # Plugin Discovery
    # -------------------------------------------------------------------------

    def discover_plugins(self, group: str = "quantpricer.plugins") -> List[PluginInfo]:
        """
        Discover and load plugins from entry points.

        Args:
            group: Entry point group name.

        Returns:
            List of discovered plugins.
        """
        discovered = []

        try:
            # Python 3.10+
            from importlib.metadata import entry_points
            eps = entry_points(group=group)
        except (ImportError, TypeError):
            # Python 3.9
            try:
                from importlib.metadata import entry_points
                all_eps = entry_points()
                eps = all_eps.get(group, [])
            except ImportError:
                logger.warning("importlib.metadata not available, skipping plugin discovery")
                return discovered

        for ep in eps:
            try:
                register_func = ep.load()
                if callable(register_func):
                    register_func(self)
                    logger.info(f"Loaded plugin: {ep.name}")
                    discovered.append(PluginInfo(
                        name=ep.name,
                        version="unknown",
                        plugin_type=PluginType.PRICER,  # Default
                    ))
                else:
                    logger.warning(
                        f"Plugin {ep.name} entry point is not callable: {type(register_func)}"
                    )
            except ImportError as e:
                logger.error(
                    f"Failed to import plugin {ep.name}: {e}. "
                    f"Check that all dependencies are installed.",
                    exc_info=True,
                )
            except Exception as e:
                logger.error(
                    f"Failed to load plugin {ep.name}: {e}",
                    exc_info=True,
                )

        return discovered

    # -------------------------------------------------------------------------
    # Introspection
    # -------------------------------------------------------------------------

    def list_plugins(self, plugin_type: Optional[PluginType] = None) -> List[PluginInfo]:
        """List all registered plugins, optionally filtered by type."""
        if plugin_type is None:
            return list(self._plugins)
        return [p for p in self._plugins if p.plugin_type == plugin_type]

    def list_pricers(self) -> Dict[str, str]:
        """List all registered pricers as {instrument: pricer} mapping."""
        return {
            inst.__name__: pricer.__name__
            for inst, pricer in self._pricers.items()
        }

    def list_models(self) -> List[str]:
        """List all registered model names."""
        return list(self._models.keys())

    def clear(self) -> None:
        """Clear all registrations (mainly for testing)."""
        self._pricers.clear()
        self._models.clear()
        self._curves.clear()
        self._instruments.clear()
        self._methodologies.clear()
        self._serializers.clear()
        self._plugins.clear()

    # -------------------------------------------------------------------------
    # Dependency Resolution
    # -------------------------------------------------------------------------

    def resolve_load_order(
        self,
        plugin_specs: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """
        Resolve plugin load order based on dependencies.

        Uses topological sort to order plugins so dependencies are loaded first.

        Args:
            plugin_specs: List of plugin specifications, each containing:
                - 'name': Plugin name (required)
                - 'dependencies': List of plugin names this depends on (optional)
                - Other fields passed through unchanged

        Returns:
            List of plugin specs in dependency order (dependencies first)

        Raises:
            ValueError: If circular dependencies detected

        Example:
            >>> specs = [
            ...     {'name': 'plugin_b', 'dependencies': ['plugin_a']},
            ...     {'name': 'plugin_a', 'dependencies': []},
            ...     {'name': 'plugin_c', 'dependencies': ['plugin_a', 'plugin_b']},
            ... ]
            >>> ordered = registry.resolve_load_order(specs)
            >>> [p['name'] for p in ordered]
            ['plugin_a', 'plugin_b', 'plugin_c']
        """
        # Build dependency graph
        name_to_spec = {spec['name']: spec for spec in plugin_specs}
        all_names = set(name_to_spec.keys())

        # Kahn's algorithm for topological sort
        # Count incoming edges (dependencies)
        in_degree = {name: 0 for name in all_names}
        dependents = {name: [] for name in all_names}  # name -> list of plugins that depend on it

        for spec in plugin_specs:
            name = spec['name']
            deps = spec.get('dependencies', [])
            for dep in deps:
                if dep in all_names:
                    in_degree[name] += 1
                    dependents[dep].append(name)
                else:
                    # Dependency not in our list - assume it's already loaded
                    logger.debug(f"Plugin {name} depends on {dep} (external)")

        # Start with plugins that have no dependencies
        queue = [name for name, degree in in_degree.items() if degree == 0]
        result = []

        while queue:
            # Get next plugin with no unresolved dependencies
            current = queue.pop(0)
            result.append(name_to_spec[current])

            # Reduce in-degree for dependents
            for dependent in dependents[current]:
                in_degree[dependent] -= 1
                if in_degree[dependent] == 0:
                    queue.append(dependent)

        # Check for circular dependencies
        if len(result) != len(plugin_specs):
            remaining = [name for name, degree in in_degree.items() if degree > 0]
            raise ValueError(
                f"Circular dependency detected among plugins: {remaining}"
            )

        return result

    def get_dependency_graph(self) -> Dict[str, List[str]]:
        """
        Get the dependency graph for registered plugins.

        Returns:
            Dict mapping plugin name to list of its dependencies
        """
        return {
            plugin.name: plugin.dependencies
            for plugin in self._plugins
        }


# =============================================================================
# Global Registry Instance
# =============================================================================

_registry = PluginRegistry()


def get_registry() -> PluginRegistry:
    """Get the global plugin registry."""
    return _registry


# =============================================================================
# Convenience Functions
# =============================================================================

def register_pricer(
    instrument_type: Type,
    pricer_type: Type,
    **kwargs,
) -> None:
    """Register a pricer for an instrument type."""
    _registry.register_pricer(instrument_type, pricer_type, **kwargs)


def get_pricer(instrument: Any) -> Any:
    """Get a pricer instance for an instrument."""
    return _registry.get_pricer(instrument)


def has_pricer(instrument_type: Type) -> bool:
    """Check if a pricer is registered for an instrument type."""
    return _registry.has_pricer(instrument_type)


def register_model(name: str, model_type: Type, **kwargs) -> None:
    """Register a pricing model."""
    _registry.register_model(name, model_type, **kwargs)


def get_model(name: str) -> Optional[Type]:
    """Get a model class by name."""
    return _registry.get_model(name)


def discover_plugins(group: str = "quantpricer.plugins") -> List[PluginInfo]:
    """Discover and load plugins from entry points."""
    return _registry.discover_plugins(group)


def list_plugins(plugin_type: Optional[PluginType] = None) -> List[PluginInfo]:
    """List all registered plugins."""
    return _registry.list_plugins(plugin_type)


# =============================================================================
# Decorators
# =============================================================================

def pricer_for(
    instrument_type: Type,
    *,
    name: Optional[str] = None,
    version: str = "1.0.0",
) -> Callable[[Type], Type]:
    """
    Decorator to register a pricer for an instrument type.

    Example:
        >>> @pricer_for(MyInstrument)
        ... class MyInstrumentPricer:
        ...     def price(self, instrument, context):
        ...         return PricingResult(npv=100.0)
    """
    def decorator(pricer_class: Type) -> Type:
        _registry.register_pricer(
            instrument_type,
            pricer_class,
            name=name,
            version=version,
        )
        return pricer_class
    return decorator


def model(
    name: str,
    *,
    version: str = "1.0.0",
) -> Callable[[Type], Type]:
    """
    Decorator to register a pricing model.

    Example:
        >>> @model("my_vol_model")
        ... class MyVolModel:
        ...     def implied_vol(self, strike, expiry):
        ...         ...
    """
    def decorator(model_class: Type) -> Type:
        _registry.register_model(name, model_class, version=version)
        return model_class
    return decorator


# =============================================================================
# Plugin Base Classes
# =============================================================================

class PricerPlugin:
    """
    Base class for pricer plugins.

    Provides common functionality for custom pricers.
    """

    name: str = "BasePricerPlugin"
    version: str = "1.0.0"

    def price(self, instrument: Any, context: Any, **kwargs) -> Any:
        """Price an instrument. Override in subclass."""
        raise NotImplementedError("Subclass must implement price()")

    def validate(self, instrument: Any) -> bool:
        """Validate that this pricer can handle the instrument."""
        return True


class ModelPlugin:
    """
    Base class for model plugins.

    Provides common functionality for custom models.
    """

    name: str = "BaseModelPlugin"
    version: str = "1.0.0"

    def calibrate(self, market_data: Any, **kwargs) -> Any:
        """Calibrate the model. Override in subclass."""
        raise NotImplementedError("Subclass must implement calibrate()")


# =============================================================================
# Exports
# =============================================================================

__all__ = [
    # Types
    "PluginType",
    "Plugin",
    "PluginInfo",
    # Registry
    "PluginRegistry",
    "get_registry",
    # Functions
    "register_pricer",
    "get_pricer",
    "has_pricer",
    "register_model",
    "get_model",
    "discover_plugins",
    "list_plugins",
    # Decorators
    "pricer_for",
    "model",
    # Base classes
    "PricerPlugin",
    "ModelPlugin",
]
