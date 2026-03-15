"""
Core AAD (Adjoint Algorithmic Differentiation) Infrastructure.

Provides the fundamental building blocks for automatic differentiation
using JAX, enabling efficient computation of sensitivities (Greeks)
for derivatives pricing and XVA calculations.

Key Concepts:
- Forward mode: Compute directional derivative (tangent)
- Reverse mode (adjoint): Compute gradient (all sensitivities at once)
- JIT compilation: Accelerate repeated computations
- VMAP: Vectorize across scenarios

The adjoint mode is O(1) in the number of outputs and O(n) in inputs,
making it ideal for pricing (1 output, many inputs/sensitivities).

References:
    - Griewank & Walther (2008). "Evaluating Derivatives"
    - Baydin et al. (2018). "Automatic Differentiation in Machine Learning"
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
import warnings

import numpy as np

# JAX imports with graceful fallback
try:
    import jax
    # Enable 64-bit floats in JAX (must be done before creating arrays)
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from jax import grad, jit, vmap, jacfwd, jacrev, hessian
    from jax import devices, default_backend
    from jax.tree_util import tree_map
    JAX_AVAILABLE = True
except ImportError:
    JAX_AVAILABLE = False
    jnp = np  # Fallback to numpy
    warnings.warn(
        "JAX not available. AAD functionality will be limited. "
        "Install with: pip install jax jaxlib"
    )


class AADMode(Enum):
    """Mode for automatic differentiation."""
    FORWARD = "forward"   # Forward mode (tangent)
    REVERSE = "reverse"   # Reverse mode (adjoint) - default for Greeks
    MIXED = "mixed"       # Mixed mode for Hessians


@dataclass
class AADConfig:
    """
    Configuration for AAD computation.
    """
    use_jit: bool = True
    use_vmap: bool = True
    checkpoint_memory: bool = False
    float_dtype: str = "float64"
    mode: AADMode = AADMode.REVERSE
    verify_gradients: bool = False
    finite_diff_eps: float = 1e-7

    def __post_init__(self):
        """Validate configuration."""
        if self.float_dtype not in ("float32", "float64"):
            raise ValueError(f"float_dtype must be 'float32' or 'float64', got {self.float_dtype}")

    @property
    def dtype(self):
        """Get JAX/numpy dtype."""
        if JAX_AVAILABLE:
            return jnp.float64 if self.float_dtype == "float64" else jnp.float32
        return np.float64 if self.float_dtype == "float64" else np.float32


@dataclass
class DifferentiableValue:
    """
    Wrapper for values that track sensitivities.

    Encapsulates both the computed value and its sensitivities
    with respect to various inputs.

    Example:
        >>> result = DifferentiableValue(
        ...     value=10.5,
        ...     sensitivities={'spot': 0.65, 'vol': 25.3, 'rate': -8.2}
        ... )
        >>> print(f"Value: {result.value}, Delta: {result.sensitivities['spot']}")
    """
    value: Union[float, np.ndarray]
    sensitivities: Dict[str, Union[float, np.ndarray]] = field(default_factory=dict)
    computation_time: Optional[float] = None
    memory_used_mb: Optional[float] = None

    def __repr__(self) -> str:
        sens_str = ", ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}=array"
                            for k, v in list(self.sensitivities.items())[:3])
        if len(self.sensitivities) > 3:
            sens_str += ", ..."
        return f"DifferentiableValue(value={self.value:.4f}, sensitivities={{{sens_str}}})"

    def get_sensitivity(self, name: str) -> Union[float, np.ndarray]:
        """Get sensitivity by name with helpful error."""
        if name not in self.sensitivities:
            available = list(self.sensitivities.keys())
            raise KeyError(f"Sensitivity '{name}' not found. Available: {available}")
        return self.sensitivities[name]

    @property
    def delta(self) -> Optional[float]:
        """Get delta (spot sensitivity) if available."""
        for name in ['spot', 'S', 'price', 'delta']:
            if name in self.sensitivities:
                return self.sensitivities[name]
        return None

    @property
    def vega(self) -> Optional[float]:
        """Get vega (volatility sensitivity) if available."""
        for name in ['vol', 'sigma', 'volatility', 'vega']:
            if name in self.sensitivities:
                return self.sensitivities[name]
        return None

    @property
    def rho(self) -> Optional[float]:
        """Get rho (rate sensitivity) if available."""
        for name in ['rate', 'r', 'rho']:
            if name in self.sensitivities:
                return self.sensitivities[name]
        return None


@dataclass
class SensitivityResult:
    """
    Complete sensitivity result with first and second order Greeks.
    """
    value: float
    first_order: Dict[str, float] = field(default_factory=dict)
    second_order: Dict[str, float] = field(default_factory=dict)
    cross_sensitivities: Dict[Tuple[str, str], float] = field(default_factory=dict)

    def __repr__(self) -> str:
        return (f"SensitivityResult(value={self.value:.4f}, "
                f"first_order={len(self.first_order)} Greeks, "
                f"second_order={len(self.second_order)} Greeks)")


def get_compute_device() -> str:
    """
    Get available compute device (CPU/GPU).

    Returns:
        Device string ("cpu" or "gpu")
    """
    if not JAX_AVAILABLE:
        return "cpu"

    backend = default_backend()
    return backend


def is_gpu_available() -> bool:
    """Check if GPU is available for computation."""
    if not JAX_AVAILABLE:
        return False

    try:
        gpu_devices = devices('gpu')
        return len(gpu_devices) > 0
    except RuntimeError:
        return False


def make_differentiable(
    func: Optional[Callable] = None,
    config: Optional[AADConfig] = None,
) -> Callable:
    """
    Decorator to make any pricing function AAD-enabled.

    Applies JIT compilation and prepares the function for
    automatic differentiation.

    Args:
        func: Function to wrap (if used as @make_differentiable)
        config: AAD configuration

    Returns:
        Wrapped function ready for AAD

    Example:
        >>> @make_differentiable
        ... def price_option(S, K, r, sigma, T):
        ...     # Black-Scholes formula
        ...     ...
        ...     return price
        >>>
        >>> # Or with config
        >>> @make_differentiable(config=AADConfig(use_jit=False))
        ... def price_option(S, K, r, sigma, T):
        ...     ...
    """
    if config is None:
        config = AADConfig()

    def decorator(fn: Callable) -> Callable:
        if not JAX_AVAILABLE:
            return fn

        wrapped = fn
        if config.use_jit:
            wrapped = jit(fn)

        # Store config on function for later use
        wrapped._aad_config = config
        wrapped._original_func = fn

        return wrapped

    if func is not None:
        return decorator(func)
    return decorator


def compute_sensitivities(
    pricing_func: Callable,
    inputs: Dict[str, float],
    input_names: Optional[List[str]] = None,
    config: Optional[AADConfig] = None,
) -> Dict[str, float]:
    """
    Compute all sensitivities in a single backward pass.

    This is the main entry point for computing Greeks via AAD.
    All sensitivities are computed simultaneously at roughly
    3-5x the cost of a single forward evaluation.

    Args:
        pricing_func: Function that returns a scalar price
        inputs: Dictionary of input values
        input_names: Names of inputs to differentiate (default: all)
        config: AAD configuration

    Returns:
        Dictionary mapping input names to their sensitivities

    Example:
        >>> def black_scholes(S, K, r, sigma, T):
        ...     # ... implementation ...
        ...     return price
        >>>
        >>> greeks = compute_sensitivities(
        ...     black_scholes,
        ...     inputs={'S': 100, 'K': 100, 'r': 0.05, 'sigma': 0.2, 'T': 1.0},
        ... )
        >>> print(f"Delta: {greeks['S']:.4f}")
    """
    if not JAX_AVAILABLE:
        raise RuntimeError("JAX not available. Install with: pip install jax jaxlib")

    if config is None:
        config = AADConfig()

    if input_names is None:
        input_names = list(inputs.keys())

    # Convert inputs to JAX arrays with correct dtype
    jax_inputs = {k: jnp.array(v, dtype=config.dtype) for k, v in inputs.items()}

    # Create wrapper that takes positional args
    def wrapper(*args):
        kwargs = dict(zip(input_names, args))
        # Fill in any missing inputs
        for k, v in jax_inputs.items():
            if k not in kwargs:
                kwargs[k] = v
        return pricing_func(**kwargs)

    # Get indices for differentiation
    argnums = list(range(len(input_names)))

    # Compute gradients using reverse mode (adjoint)
    if config.mode == AADMode.REVERSE:
        grad_func = grad(wrapper, argnums=argnums)
    elif config.mode == AADMode.FORWARD:
        # Forward mode - less efficient for many inputs
        grad_func = lambda *args: tuple(
            jacfwd(wrapper, argnums=i)(*args) for i in argnums
        )
    else:
        grad_func = grad(wrapper, argnums=argnums)

    if config.use_jit:
        grad_func = jit(grad_func)

    # Compute sensitivities
    input_values = [jax_inputs[name] for name in input_names]
    grads = grad_func(*input_values)

    # Handle single vs multiple outputs
    # JAX grad with single argnum returns a scalar, not a tuple
    if len(input_names) == 1 and not isinstance(grads, tuple):
        grads = (grads,)

    # Build result dictionary
    sensitivities = {}
    for name, g in zip(input_names, grads):
        # Handle JAX arrays that may be 0-d
        if hasattr(g, 'item'):
            sensitivities[name] = float(g.item())
        else:
            sensitivities[name] = float(g)

    return sensitivities


def compute_second_order_sensitivities(
    pricing_func: Callable,
    inputs: Dict[str, float],
    input_names: Optional[List[str]] = None,
    config: Optional[AADConfig] = None,
) -> SensitivityResult:
    """
    Compute first and second order sensitivities.

    Uses Hessian computation for second-order Greeks like
    gamma, vanna, volga, etc.

    Args:
        pricing_func: Function that returns a scalar price
        inputs: Dictionary of input values
        input_names: Names of inputs to differentiate
        config: AAD configuration

    Returns:
        SensitivityResult with value, first_order, second_order, and cross_sensitivities

    Example:
        >>> result = compute_second_order_sensitivities(
        ...     black_scholes,
        ...     inputs={'S': 100, 'K': 100, 'r': 0.05, 'sigma': 0.2, 'T': 1.0},
        ... )
        >>> print(f"Gamma: {result.second_order.get('S_S', 0):.6f}")
        >>> print(f"Vanna: {result.cross_sensitivities.get(('S', 'sigma'), 0):.6f}")
    """
    if not JAX_AVAILABLE:
        raise RuntimeError("JAX not available. Install with: pip install jax jaxlib")

    if config is None:
        config = AADConfig()

    if input_names is None:
        input_names = list(inputs.keys())

    # Convert inputs to JAX arrays
    jax_inputs = {k: jnp.array(v, dtype=config.dtype) for k, v in inputs.items()}

    # Create wrapper that takes positional args
    def wrapper(*args):
        kwargs = dict(zip(input_names, args))
        for k, v in jax_inputs.items():
            if k not in kwargs:
                kwargs[k] = v
        return pricing_func(**kwargs)

    # Compute value
    input_values = [jax_inputs[name] for name in input_names]
    value = float(wrapper(*input_values))

    # Compute first-order sensitivities
    argnums = list(range(len(input_names)))
    grad_func = grad(wrapper, argnums=argnums)
    if config.use_jit:
        grad_func = jit(grad_func)

    grads = grad_func(*input_values)
    if len(input_names) == 1 and not isinstance(grads, tuple):
        grads = (grads,)

    def safe_float(g):
        if hasattr(g, 'item'):
            return float(g.item())
        return float(g)

    first_order = {name: safe_float(g) for name, g in zip(input_names, grads)}

    # Compute Hessian for second-order sensitivities
    hess_func = hessian(wrapper, argnums=argnums)
    if config.use_jit:
        hess_func = jit(hess_func)

    hess = hess_func(*input_values)

    # Extract second-order and cross sensitivities
    second_order = {}
    cross_sensitivities = {}

    n = len(input_names)

    def extract_hessian_value(hess, i, j, n):
        """Extract value from hessian structure, handling JAX return types."""
        try:
            if n == 1:
                # Single input: hessian returns ((val,),) structure or nested tuple
                if isinstance(hess, tuple):
                    inner = hess[0] if len(hess) > 0 else hess
                    if isinstance(inner, tuple) and len(inner) > 0:
                        val = inner[0]
                    else:
                        val = inner
                elif hasattr(hess, 'shape') and len(hess.shape) == 0:
                    # Scalar array
                    val = hess
                elif hasattr(hess, '__getitem__'):
                    # Try to index if possible
                    val = hess[0][0] if hasattr(hess[0], '__getitem__') else hess[0]
                else:
                    val = hess
            else:
                val = hess[i][j]
            # Handle JAX arrays
            if hasattr(val, 'item'):
                return float(val.item())
            return float(val)
        except (IndexError, TypeError) as e:
            # If structure is unexpected, return NaN with warning
            import warnings
            warnings.warn(
                f"Could not extract Hessian value at ({i}, {j}): {e}. Returning NaN.",
                RuntimeWarning,
                stacklevel=3,
            )
            return float('nan')

    for i in range(n):
        for j in range(n):
            name_i = input_names[i]
            name_j = input_names[j]

            h_val = extract_hessian_value(hess, i, j, n)

            if i == j:
                # Diagonal: second-order (gamma-like)
                second_order[f"{name_i}_{name_j}"] = h_val
            elif i < j:
                # Off-diagonal: cross-sensitivity (vanna-like)
                cross_sensitivities[(name_i, name_j)] = h_val

    return SensitivityResult(
        value=value,
        first_order=first_order,
        second_order=second_order,
        cross_sensitivities=cross_sensitivities,
    )


def batch_compute_sensitivities(
    pricing_func: Callable,
    batch_inputs: List[Dict[str, float]],
    input_names: Optional[List[str]] = None,
    config: Optional[AADConfig] = None,
) -> List[Dict[str, float]]:
    """
    Compute sensitivities for multiple scenarios efficiently.

    Uses VMAP for vectorization when possible.

    Args:
        pricing_func: Function that returns a scalar price
        batch_inputs: List of input dictionaries
        input_names: Names of inputs to differentiate
        config: AAD configuration

    Returns:
        List of sensitivity dictionaries

    Example:
        >>> scenarios = [
        ...     {'S': 100, 'sigma': 0.2},
        ...     {'S': 105, 'sigma': 0.25},
        ...     {'S': 95, 'sigma': 0.15},
        ... ]
        >>> all_greeks = batch_compute_sensitivities(
        ...     pricing_func,
        ...     batch_inputs=scenarios,
        ...     input_names=['S', 'sigma'],
        ... )
    """
    if not JAX_AVAILABLE:
        raise RuntimeError("JAX not available.")

    if config is None:
        config = AADConfig()

    if not batch_inputs:
        return []

    if input_names is None:
        input_names = list(batch_inputs[0].keys())

    if config.use_vmap:
        # Vectorized computation
        def wrapper(*args):
            kwargs = dict(zip(input_names, args))
            return pricing_func(**kwargs)

        # Create batched gradient function
        grad_func = grad(wrapper, argnums=list(range(len(input_names))))

        # Stack inputs
        batched = {name: jnp.array([d[name] for d in batch_inputs], dtype=config.dtype)
                   for name in input_names}

        # Apply vmap
        vmap_grad = vmap(grad_func)
        if config.use_jit:
            vmap_grad = jit(vmap_grad)

        # Compute
        input_arrays = [batched[name] for name in input_names]
        grads = vmap_grad(*input_arrays)

        # Unpack results
        results = []
        n_scenarios = len(batch_inputs)

        def safe_float(g):
            if hasattr(g, 'item'):
                return float(g.item())
            return float(g)

        for i in range(n_scenarios):
            sens = {}
            for j, name in enumerate(input_names):
                try:
                    if len(input_names) == 1:
                        # Single input case: grads may be 1D array or nested
                        if isinstance(grads, tuple):
                            sens[name] = safe_float(grads[0][i])
                        elif hasattr(grads, 'ndim') and grads.ndim == 1:
                            sens[name] = safe_float(grads[i])
                        elif hasattr(grads, 'ndim') and grads.ndim == 2:
                            sens[name] = safe_float(grads[0][i])
                        else:
                            sens[name] = safe_float(grads[i])
                    else:
                        sens[name] = safe_float(grads[j][i])
                except (IndexError, TypeError) as e:
                    import warnings
                    warnings.warn(
                        f"Could not extract gradient for {name} at scenario {i}: {e}",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                    sens[name] = float('nan')
            results.append(sens)

        return results
    else:
        # Sequential computation
        return [
            compute_sensitivities(pricing_func, inputs, input_names, config)
            for inputs in batch_inputs
        ]


def value_and_grad(
    pricing_func: Callable,
    inputs: Dict[str, float],
    input_names: Optional[List[str]] = None,
    config: Optional[AADConfig] = None,
) -> Tuple[float, Dict[str, float]]:
    """
    Compute both value and sensitivities in one pass.

    More efficient than computing separately.

    Args:
        pricing_func: Function that returns a scalar price
        inputs: Dictionary of input values
        input_names: Names of inputs to differentiate
        config: AAD configuration

    Returns:
        Tuple of (value, sensitivities_dict)
    """
    if not JAX_AVAILABLE:
        raise RuntimeError("JAX not available.")

    if config is None:
        config = AADConfig()

    if input_names is None:
        input_names = list(inputs.keys())

    jax_inputs = {k: jnp.array(v, dtype=config.dtype) for k, v in inputs.items()}

    def wrapper(*args):
        kwargs = dict(zip(input_names, args))
        for k, v in jax_inputs.items():
            if k not in kwargs:
                kwargs[k] = v
        return pricing_func(**kwargs)

    argnums = list(range(len(input_names)))
    vag_func = jax.value_and_grad(wrapper, argnums=argnums)

    if config.use_jit:
        vag_func = jit(vag_func)

    input_values = [jax_inputs[name] for name in input_names]
    value, grads = vag_func(*input_values)

    if len(input_names) == 1 and not isinstance(grads, tuple):
        grads = (grads,)

    def safe_float(g):
        if hasattr(g, 'item'):
            return float(g.item())
        return float(g)

    sensitivities = {name: safe_float(g) for name, g in zip(input_names, grads)}

    return float(value.item() if hasattr(value, 'item') else value), sensitivities
