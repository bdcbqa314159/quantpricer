"""
Core registry classes for numerical methods.

Provides MethodInfo dataclass and NumericsRegistry class.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Type, TypeVar

T = TypeVar("T")


@dataclass
class MethodInfo:
    """
    Metadata about a registered numerical method.

    Attributes:
        name: Method identifier (e.g., "gauss_legendre")
        cls: The implementation class
        description: Human-readable description
        aliases: Alternative names for this method
        category: Optional category (e.g., "quadrature", "finite_difference")
        default_kwargs: Default constructor arguments
    """

    name: str
    cls: Type
    description: str = ""
    aliases: List[str] = field(default_factory=list)
    category: str = ""
    default_kwargs: Dict[str, Any] = field(default_factory=dict)


class NumericsRegistry:
    """
    Central registry for numerical methods.

    Maintains separate registries for integrators, differentiators,
    solvers, optimizers, and Monte Carlo components,
    supporting decorator-based registration and discovery.
    """

    def __init__(self):
        # Numerical methods
        self._integrators: Dict[str, MethodInfo] = {}
        self._differentiators: Dict[str, MethodInfo] = {}
        self._solvers: Dict[str, MethodInfo] = {}
        self._optimizers: Dict[str, MethodInfo] = {}
        self._integrator_aliases: Dict[str, str] = {}
        self._differentiator_aliases: Dict[str, str] = {}
        self._solver_aliases: Dict[str, str] = {}
        self._optimizer_aliases: Dict[str, str] = {}
        # Monte Carlo components
        self._path_generators: Dict[str, MethodInfo] = {}
        self._mc_engines: Dict[str, MethodInfo] = {}
        self._variance_reductions: Dict[str, MethodInfo] = {}
        self._path_generator_aliases: Dict[str, str] = {}
        self._mc_engine_aliases: Dict[str, str] = {}
        self._variance_reduction_aliases: Dict[str, str] = {}
        # Copula models for credit simulation
        self._copulas: Dict[str, MethodInfo] = {}
        self._copula_aliases: Dict[str, str] = {}
        # Linear algebra backends
        self._linalg_backends: Dict[str, MethodInfo] = {}
        self._linalg_backend_aliases: Dict[str, str] = {}
        # Multi-dimensional solvers
        self._multidim_solvers: Dict[str, MethodInfo] = {}
        self._multidim_solver_aliases: Dict[str, str] = {}
        # Global optimizers
        self._global_optimizers: Dict[str, MethodInfo] = {}
        self._global_optimizer_aliases: Dict[str, str] = {}

    # -------------------------------------------------------------------------
    # Generic registration helper
    # -------------------------------------------------------------------------

    def _register(
        self,
        registry: Dict[str, MethodInfo],
        aliases_dict: Dict[str, str],
        name: str,
        description: str,
        aliases: Optional[List[str]],
        category: str,
        default_kwargs: Dict[str, Any],
    ) -> Callable[[Type[T]], Type[T]]:
        """Generic registration decorator factory."""
        aliases = aliases or []

        def decorator(cls: Type[T]) -> Type[T]:
            info = MethodInfo(
                name=name,
                cls=cls,
                description=description or cls.__doc__ or "",
                aliases=aliases,
                category=category,
                default_kwargs=default_kwargs,
            )
            registry[name] = info
            for alias in aliases:
                aliases_dict[alias] = name
            return cls

        return decorator

    def _get_class(
        self,
        registry: Dict[str, MethodInfo],
        aliases_dict: Dict[str, str],
        name: str,
    ) -> Optional[Type]:
        """Generic class lookup by name or alias."""
        if name in registry:
            return registry[name].cls
        if name in aliases_dict:
            return registry[aliases_dict[name]].cls
        return None

    def _get_info(
        self,
        registry: Dict[str, MethodInfo],
        aliases_dict: Dict[str, str],
        name: str,
    ) -> Optional[MethodInfo]:
        """Generic info lookup by name or alias."""
        if name in registry:
            return registry[name]
        if name in aliases_dict:
            return registry[aliases_dict[name]]
        return None

    # -------------------------------------------------------------------------
    # Integrator Registration
    # -------------------------------------------------------------------------

    def register_integrator(
        self,
        name: str,
        description: str = "",
        aliases: Optional[List[str]] = None,
        category: str = "",
        **default_kwargs,
    ) -> Callable[[Type[T]], Type[T]]:
        """Decorator to register an integrator implementation."""
        return self._register(
            self._integrators,
            self._integrator_aliases,
            name,
            description,
            aliases,
            category,
            default_kwargs,
        )

    def get_integrator_class(self, name: str) -> Optional[Type]:
        """Get integrator class by name or alias."""
        return self._get_class(self._integrators, self._integrator_aliases, name)

    def get_integrator_info(self, name: str) -> Optional[MethodInfo]:
        """Get full info about an integrator."""
        return self._get_info(self._integrators, self._integrator_aliases, name)

    def get_available_integrators(self) -> List[str]:
        """Return list of all registered integrator names."""
        return sorted(self._integrators.keys())

    def get_integrator_descriptions(self) -> Dict[str, str]:
        """Return descriptions for all integrators."""
        return {name: info.description for name, info in self._integrators.items()}

    # -------------------------------------------------------------------------
    # Differentiator Registration
    # -------------------------------------------------------------------------

    def register_differentiator(
        self,
        name: str,
        description: str = "",
        aliases: Optional[List[str]] = None,
        category: str = "",
        **default_kwargs,
    ) -> Callable[[Type[T]], Type[T]]:
        """Decorator to register a differentiator implementation."""
        return self._register(
            self._differentiators,
            self._differentiator_aliases,
            name,
            description,
            aliases,
            category,
            default_kwargs,
        )

    def get_differentiator_class(self, name: str) -> Optional[Type]:
        """Get differentiator class by name or alias."""
        return self._get_class(self._differentiators, self._differentiator_aliases, name)

    def get_differentiator_info(self, name: str) -> Optional[MethodInfo]:
        """Get full info about a differentiator."""
        return self._get_info(self._differentiators, self._differentiator_aliases, name)

    def get_available_differentiators(self) -> List[str]:
        """Return list of all registered differentiator names."""
        return sorted(self._differentiators.keys())

    def get_differentiator_descriptions(self) -> Dict[str, str]:
        """Return descriptions for all differentiators."""
        return {name: info.description for name, info in self._differentiators.items()}

    # -------------------------------------------------------------------------
    # Solver Registration
    # -------------------------------------------------------------------------

    def register_solver(
        self,
        name: str,
        description: str = "",
        aliases: Optional[List[str]] = None,
        category: str = "",
        **default_kwargs,
    ) -> Callable[[Type[T]], Type[T]]:
        """Decorator to register a solver implementation."""
        return self._register(
            self._solvers,
            self._solver_aliases,
            name,
            description,
            aliases,
            category,
            default_kwargs,
        )

    def get_solver_class(self, name: str) -> Optional[Type]:
        """Get solver class by name or alias."""
        return self._get_class(self._solvers, self._solver_aliases, name)

    def get_solver_info(self, name: str) -> Optional[MethodInfo]:
        """Get full info about a solver."""
        return self._get_info(self._solvers, self._solver_aliases, name)

    def get_available_solvers(self) -> List[str]:
        """Return list of all registered solver names."""
        return sorted(self._solvers.keys())

    def get_solver_descriptions(self) -> Dict[str, str]:
        """Return descriptions for all solvers."""
        return {name: info.description for name, info in self._solvers.items()}

    # -------------------------------------------------------------------------
    # Optimizer Registration
    # -------------------------------------------------------------------------

    def register_optimizer(
        self,
        name: str,
        description: str = "",
        aliases: Optional[List[str]] = None,
        category: str = "",
        **default_kwargs,
    ) -> Callable[[Type[T]], Type[T]]:
        """Decorator to register an optimizer implementation."""
        return self._register(
            self._optimizers,
            self._optimizer_aliases,
            name,
            description,
            aliases,
            category,
            default_kwargs,
        )

    def get_optimizer_class(self, name: str) -> Optional[Type]:
        """Get optimizer class by name or alias."""
        return self._get_class(self._optimizers, self._optimizer_aliases, name)

    def get_optimizer_info(self, name: str) -> Optional[MethodInfo]:
        """Get full info about an optimizer."""
        return self._get_info(self._optimizers, self._optimizer_aliases, name)

    def get_available_optimizers(self) -> List[str]:
        """Return list of all registered optimizer names."""
        return sorted(self._optimizers.keys())

    def get_optimizer_descriptions(self) -> Dict[str, str]:
        """Return descriptions for all optimizers."""
        return {name: info.description for name, info in self._optimizers.items()}

    # -------------------------------------------------------------------------
    # Path Generator Registration
    # -------------------------------------------------------------------------

    def register_path_generator(
        self,
        name: str,
        description: str = "",
        aliases: Optional[List[str]] = None,
        category: str = "",
        **default_kwargs,
    ) -> Callable[[Type[T]], Type[T]]:
        """Decorator to register a path generator implementation."""
        return self._register(
            self._path_generators,
            self._path_generator_aliases,
            name,
            description,
            aliases,
            category,
            default_kwargs,
        )

    def get_path_generator_class(self, name: str) -> Optional[Type]:
        """Get path generator class by name or alias."""
        return self._get_class(self._path_generators, self._path_generator_aliases, name)

    def get_path_generator_info(self, name: str) -> Optional[MethodInfo]:
        """Get full info about a path generator."""
        return self._get_info(self._path_generators, self._path_generator_aliases, name)

    def get_available_path_generators(self) -> List[str]:
        """Return list of all registered path generator names."""
        return sorted(self._path_generators.keys())

    def get_path_generator_descriptions(self) -> Dict[str, str]:
        """Return descriptions for all path generators."""
        return {name: info.description for name, info in self._path_generators.items()}

    # -------------------------------------------------------------------------
    # MC Engine Registration
    # -------------------------------------------------------------------------

    def register_mc_engine(
        self,
        name: str,
        description: str = "",
        aliases: Optional[List[str]] = None,
        category: str = "",
        **default_kwargs,
    ) -> Callable[[Type[T]], Type[T]]:
        """Decorator to register an MC engine implementation."""
        return self._register(
            self._mc_engines,
            self._mc_engine_aliases,
            name,
            description,
            aliases,
            category,
            default_kwargs,
        )

    def get_mc_engine_class(self, name: str) -> Optional[Type]:
        """Get MC engine class by name or alias."""
        return self._get_class(self._mc_engines, self._mc_engine_aliases, name)

    def get_mc_engine_info(self, name: str) -> Optional[MethodInfo]:
        """Get full info about an MC engine."""
        return self._get_info(self._mc_engines, self._mc_engine_aliases, name)

    def get_available_mc_engines(self) -> List[str]:
        """Return list of all registered MC engine names."""
        return sorted(self._mc_engines.keys())

    def get_mc_engine_descriptions(self) -> Dict[str, str]:
        """Return descriptions for all MC engines."""
        return {name: info.description for name, info in self._mc_engines.items()}

    # -------------------------------------------------------------------------
    # Variance Reduction Registration
    # -------------------------------------------------------------------------

    def register_variance_reduction(
        self,
        name: str,
        description: str = "",
        aliases: Optional[List[str]] = None,
        category: str = "",
        **default_kwargs,
    ) -> Callable[[Type[T]], Type[T]]:
        """Decorator to register a variance reduction implementation."""
        return self._register(
            self._variance_reductions,
            self._variance_reduction_aliases,
            name,
            description,
            aliases,
            category,
            default_kwargs,
        )

    def get_variance_reduction_class(self, name: str) -> Optional[Type]:
        """Get variance reduction class by name or alias."""
        return self._get_class(
            self._variance_reductions, self._variance_reduction_aliases, name
        )

    def get_variance_reduction_info(self, name: str) -> Optional[MethodInfo]:
        """Get full info about a variance reduction technique."""
        return self._get_info(
            self._variance_reductions, self._variance_reduction_aliases, name
        )

    def get_available_variance_reductions(self) -> List[str]:
        """Return list of all registered variance reduction techniques."""
        return sorted(self._variance_reductions.keys())

    def get_variance_reduction_descriptions(self) -> Dict[str, str]:
        """Return descriptions for all variance reduction techniques."""
        return {
            name: info.description for name, info in self._variance_reductions.items()
        }

    # -------------------------------------------------------------------------
    # Copula Registration
    # -------------------------------------------------------------------------

    def register_copula(
        self,
        name: str,
        description: str = "",
        aliases: Optional[List[str]] = None,
        category: str = "",
        **default_kwargs,
    ) -> Callable[[Type[T]], Type[T]]:
        """Decorator to register a copula implementation."""
        return self._register(
            self._copulas,
            self._copula_aliases,
            name,
            description,
            aliases,
            category,
            default_kwargs,
        )

    def get_copula_class(self, name: str) -> Optional[Type]:
        """Get copula class by name or alias."""
        return self._get_class(self._copulas, self._copula_aliases, name)

    def get_copula_info(self, name: str) -> Optional[MethodInfo]:
        """Get full info about a copula."""
        return self._get_info(self._copulas, self._copula_aliases, name)

    def get_available_copulas(self) -> List[str]:
        """Return list of all registered copula names."""
        return sorted(self._copulas.keys())

    def get_copula_descriptions(self) -> Dict[str, str]:
        """Return descriptions for all copulas."""
        return {name: info.description for name, info in self._copulas.items()}

    # -------------------------------------------------------------------------
    # Linear Algebra Backend Registration
    # -------------------------------------------------------------------------

    def register_linalg_backend(
        self,
        name: str,
        description: str = "",
        aliases: Optional[List[str]] = None,
        category: str = "",
        **default_kwargs,
    ) -> Callable[[Type[T]], Type[T]]:
        """Decorator to register a linear algebra backend implementation."""
        return self._register(
            self._linalg_backends,
            self._linalg_backend_aliases,
            name,
            description,
            aliases,
            category,
            default_kwargs,
        )

    def get_linalg_backend_class(self, name: str) -> Optional[Type]:
        """Get linear algebra backend class by name or alias."""
        return self._get_class(self._linalg_backends, self._linalg_backend_aliases, name)

    def get_linalg_backend_info(self, name: str) -> Optional[MethodInfo]:
        """Get full info about a linear algebra backend."""
        return self._get_info(self._linalg_backends, self._linalg_backend_aliases, name)

    def get_available_linalg_backends(self) -> List[str]:
        """Return list of all registered linear algebra backend names."""
        return sorted(self._linalg_backends.keys())

    def get_linalg_backend_descriptions(self) -> Dict[str, str]:
        """Return descriptions for all linear algebra backends."""
        return {name: info.description for name, info in self._linalg_backends.items()}

    # -------------------------------------------------------------------------
    # Multi-Dimensional Solver Registration
    # -------------------------------------------------------------------------

    def register_multidim_solver(
        self,
        name: str,
        description: str = "",
        aliases: Optional[List[str]] = None,
        category: str = "",
        **default_kwargs,
    ) -> Callable[[Type[T]], Type[T]]:
        """Decorator to register a multi-dimensional solver implementation."""
        return self._register(
            self._multidim_solvers,
            self._multidim_solver_aliases,
            name,
            description,
            aliases,
            category,
            default_kwargs,
        )

    def get_multidim_solver_class(self, name: str) -> Optional[Type]:
        """Get multi-dimensional solver class by name or alias."""
        return self._get_class(self._multidim_solvers, self._multidim_solver_aliases, name)

    def get_multidim_solver_info(self, name: str) -> Optional[MethodInfo]:
        """Get full info about a multi-dimensional solver."""
        return self._get_info(self._multidim_solvers, self._multidim_solver_aliases, name)

    def get_available_multidim_solvers(self) -> List[str]:
        """Return list of all registered multi-dimensional solver names."""
        return sorted(self._multidim_solvers.keys())

    def get_multidim_solver_descriptions(self) -> Dict[str, str]:
        """Return descriptions for all multi-dimensional solvers."""
        return {name: info.description for name, info in self._multidim_solvers.items()}

    # -------------------------------------------------------------------------
    # Global Optimizer Registration
    # -------------------------------------------------------------------------

    def register_global_optimizer(
        self,
        name: str,
        description: str = "",
        aliases: Optional[List[str]] = None,
        category: str = "",
        **default_kwargs,
    ) -> Callable[[Type[T]], Type[T]]:
        """Decorator to register a global optimizer implementation."""
        return self._register(
            self._global_optimizers,
            self._global_optimizer_aliases,
            name,
            description,
            aliases,
            category,
            default_kwargs,
        )

    def get_global_optimizer_class(self, name: str) -> Optional[Type]:
        """Get global optimizer class by name or alias."""
        return self._get_class(self._global_optimizers, self._global_optimizer_aliases, name)

    def get_global_optimizer_info(self, name: str) -> Optional[MethodInfo]:
        """Get full info about a global optimizer."""
        return self._get_info(self._global_optimizers, self._global_optimizer_aliases, name)

    def get_available_global_optimizers(self) -> List[str]:
        """Return list of all registered global optimizer names."""
        return sorted(self._global_optimizers.keys())

    def get_global_optimizer_descriptions(self) -> Dict[str, str]:
        """Return descriptions for all global optimizers."""
        return {name: info.description for name, info in self._global_optimizers.items()}

    # -------------------------------------------------------------------------
    # Utility Methods
    # -------------------------------------------------------------------------

    def clear(self):
        """Clear all registrations (mainly for testing)."""
        self._integrators.clear()
        self._differentiators.clear()
        self._solvers.clear()
        self._optimizers.clear()
        self._integrator_aliases.clear()
        self._differentiator_aliases.clear()
        self._solver_aliases.clear()
        self._optimizer_aliases.clear()
        self._path_generators.clear()
        self._mc_engines.clear()
        self._variance_reductions.clear()
        self._path_generator_aliases.clear()
        self._mc_engine_aliases.clear()
        self._variance_reduction_aliases.clear()
        self._copulas.clear()
        self._copula_aliases.clear()
        self._linalg_backends.clear()
        self._linalg_backend_aliases.clear()
        self._multidim_solvers.clear()
        self._multidim_solver_aliases.clear()
        self._global_optimizers.clear()
        self._global_optimizer_aliases.clear()

    def summary(self) -> str:
        """Return a summary of registered methods."""
        sections = [
            ("Integrators", self._integrators),
            ("Differentiators", self._differentiators),
            ("Solvers", self._solvers),
            ("Multi-Dim Solvers", self._multidim_solvers),
            ("Optimizers", self._optimizers),
            ("Global Optimizers", self._global_optimizers),
            ("Path Generators", self._path_generators),
            ("MC Engines", self._mc_engines),
            ("Variance Reduction", self._variance_reductions),
            ("Copulas", self._copulas),
            ("Linear Algebra Backends", self._linalg_backends),
        ]

        lines = ["Registered Numerical Methods:", ""]

        for section_name, registry in sections:
            lines.append(f"{section_name} ({len(registry)}):")
            for name, info in sorted(registry.items()):
                aliases_str = (
                    f" (aliases: {', '.join(info.aliases)})" if info.aliases else ""
                )
                lines.append(f"  - {name}{aliases_str}")
                if info.description:
                    lines.append(f"      {info.description[:60]}...")
            lines.append("")

        return "\n".join(lines)
