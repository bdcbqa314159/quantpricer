"""
Parallel Monte Carlo execution.

Provides parallelization strategies for Monte Carlo simulation:
- ProcessPoolExecutor for CPU parallelism
- Batch processing for memory efficiency
- Optional JAX/GPU acceleration (when available)

The parallel engine distributes paths across workers while maintaining
reproducibility through careful seed management.

Example:
    >>> from quantpricer.numerics.monte_carlo.parallel import ParallelMCEngine
    >>>
    >>> engine = ParallelMCEngine(n_workers=4)
    >>> result = engine.price(payoff, path_generator, T=1.0, discount_factor=0.95)
"""

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple, TYPE_CHECKING
import multiprocessing as mp
import os

import numpy as np

if TYPE_CHECKING:
    from quantpricer.numerics.monte_carlo.protocols import PathGenerator
    from quantpricer.numerics.monte_carlo.results import MonteCarloResult
    from quantpricer.numerics.monte_carlo.config import MonteCarloConfig


@dataclass
class ParallelConfig:
    """
    Configuration for parallel Monte Carlo.

    Attributes:
        n_workers: Number of parallel workers (None = auto-detect)
        batch_size: Paths per batch (for memory management)
        use_threads: Use threads instead of processes (for I/O bound)
        chunk_size: Paths per worker per chunk
        seed: Base random seed for reproducibility
    """

    n_workers: Optional[int] = None
    batch_size: int = 50000
    use_threads: bool = False
    chunk_size: Optional[int] = None
    seed: Optional[int] = None

    def __post_init__(self):
        if self.n_workers is None:
            self.n_workers = max(1, mp.cpu_count() - 1)
        if self.chunk_size is None:
            self.chunk_size = max(1000, self.batch_size // self.n_workers)


@dataclass
class BatchResult:
    """Result from a single batch computation."""

    payoffs: np.ndarray
    n_paths: int
    batch_id: int


def _worker_price_batch(
    batch_id: int,
    n_paths: int,
    seed: int,
    path_gen_params: Dict[str, Any],
    T: float,
    n_steps: int,
    antithetic: bool,
    payoff_serialized: bytes,
) -> Tuple[int, float, float, int]:
    """
    Worker function for parallel pricing.

    This function runs in a separate process.

    Args:
        batch_id: Batch identifier
        n_paths: Number of paths for this batch
        seed: Random seed for this batch
        path_gen_params: Parameters to reconstruct path generator
        T: Time horizon
        n_steps: Number of steps
        antithetic: Use antithetic variates
        payoff_serialized: Pickled payoff function

    Returns:
        Tuple of (batch_id, sum_payoffs, sum_sq_payoffs, n_paths)
    """
    import pickle

    from quantpricer.numerics.monte_carlo.factory import get_path_generator

    # Reconstruct components
    rng = np.random.default_rng(seed)
    path_gen = get_path_generator(**path_gen_params)
    payoff = pickle.loads(payoff_serialized)

    # Generate paths and compute payoffs
    paths = path_gen.generate(T, n_paths, n_steps, rng, antithetic)
    payoffs = payoff(paths)

    return batch_id, float(np.sum(payoffs)), float(np.sum(payoffs**2)), n_paths


def _worker_price_terminal_batch(
    batch_id: int,
    n_paths: int,
    seed: int,
    path_gen_params: Dict[str, Any],
    T: float,
    antithetic: bool,
    payoff_serialized: bytes,
) -> Tuple[int, float, float, int]:
    """
    Worker function for parallel terminal-value pricing.

    More efficient for European options since we only generate terminal values.
    """
    import pickle

    from quantpricer.numerics.monte_carlo.factory import get_path_generator

    rng = np.random.default_rng(seed)
    path_gen = get_path_generator(**path_gen_params)
    payoff = pickle.loads(payoff_serialized)

    terminals = path_gen.generate_terminal(T, n_paths, rng, antithetic)
    payoffs = payoff(terminals)

    return batch_id, float(np.sum(payoffs)), float(np.sum(payoffs**2)), n_paths


class ParallelMCEngine:
    """
    Parallel Monte Carlo pricing engine.

    Distributes simulation across multiple CPU cores for faster execution.
    Maintains reproducibility through deterministic seed allocation.

    Example:
        >>> engine = ParallelMCEngine(n_workers=4)
        >>> result = engine.price(
        ...     payoff=lambda paths: np.maximum(paths.terminal_values - 100, 0),
        ...     path_generator=gbm_gen,
        ...     T=1.0,
        ...     discount_factor=0.95,
        ... )
    """

    def __init__(self, config: Optional[ParallelConfig] = None):
        """
        Initialize parallel engine.

        Args:
            config: Parallel configuration (uses defaults if None)
        """
        self.config = config or ParallelConfig()
        self._executor = None

    @property
    def n_workers(self) -> int:
        """Number of workers."""
        return self.config.n_workers

    def _get_executor(self):
        """Get or create executor."""
        if self._executor is None:
            if self.config.use_threads:
                self._executor = ThreadPoolExecutor(max_workers=self.config.n_workers)
            else:
                self._executor = ProcessPoolExecutor(max_workers=self.config.n_workers)
        return self._executor

    def price(
        self,
        payoff: Callable,
        path_generator: "PathGenerator",
        T: float,
        discount_factor: float,
        n_paths: Optional[int] = None,
        n_steps: int = 252,
        antithetic: bool = True,
    ) -> "MonteCarloResult":
        """
        Price derivative using parallel Monte Carlo.

        Args:
            payoff: Function mapping SimulationPaths -> payoffs
            path_generator: Path generator
            T: Time to maturity
            discount_factor: Discount factor
            n_paths: Total number of paths (default: from batch_size)
            n_steps: Time steps per path
            antithetic: Use antithetic variates

        Returns:
            MonteCarloResult with price and statistics
        """
        from quantpricer.numerics.monte_carlo.results import MonteCarloResult
        import pickle

        if n_paths is None:
            n_paths = self.config.batch_size

        # Serialize payoff for worker processes
        payoff_serialized = pickle.dumps(payoff)

        # Get path generator parameters for reconstruction
        path_gen_params = self._extract_generator_params(path_generator)

        # Split into batches
        batch_size = self.config.chunk_size
        n_batches = (n_paths + batch_size - 1) // batch_size

        # Generate seeds for each batch
        base_seed = self.config.seed or np.random.default_rng().integers(0, 2**31)
        seeds = [base_seed + i * 1000 for i in range(n_batches)]

        # Prepare batch arguments
        batch_args = []
        remaining = n_paths
        for i in range(n_batches):
            batch_n = min(batch_size, remaining)
            batch_args.append((
                i,
                batch_n,
                seeds[i],
                path_gen_params,
                T,
                n_steps,
                antithetic,
                payoff_serialized,
            ))
            remaining -= batch_n

        # Execute in parallel with exception handling
        executor = self._get_executor()
        futures = [
            executor.submit(_worker_price_batch, *args)
            for args in batch_args
        ]

        results = []
        errors = []
        for i, future in enumerate(futures):
            try:
                results.append(future.result())
            except Exception as e:
                errors.append(f"Batch {i} failed: {e}")

        if errors:
            raise RuntimeError(
                f"Parallel MC failed with {len(errors)} batch errors:\n"
                + "\n".join(errors[:5])  # Show first 5 errors
            )

        # Aggregate results
        total_sum = sum(r[1] for r in results)
        total_sum_sq = sum(r[2] for r in results)
        total_n = sum(r[3] for r in results)

        # Guard against division by zero when all batches fail
        if total_n == 0:
            raise ValueError("No successful simulation paths were generated")

        mean = total_sum / total_n
        # Clamp variance to 0 to handle floating-point precision errors
        var = max(0.0, (total_sum_sq / total_n) - mean**2)
        std_error = np.sqrt(var / total_n) if var > 0 else 0.0

        value = discount_factor * mean

        return MonteCarloResult(
            value=value,
            std_error=discount_factor * std_error,
            n_paths=total_n,
            confidence_interval=(
                value - 1.96 * discount_factor * std_error,
                value + 1.96 * discount_factor * std_error,
            ),
        )

    def price_terminal(
        self,
        payoff: Callable[[np.ndarray], np.ndarray],
        path_generator: "PathGenerator",
        T: float,
        discount_factor: float,
        n_paths: Optional[int] = None,
        antithetic: bool = True,
    ) -> "MonteCarloResult":
        """
        Price path-independent derivative using parallel MC.

        More efficient for European options since only terminal values
        are generated.

        Args:
            payoff: Function mapping terminal values -> payoffs
            path_generator: Path generator
            T: Time to maturity
            discount_factor: Discount factor
            n_paths: Total number of paths
            antithetic: Use antithetic variates

        Returns:
            MonteCarloResult with price and statistics
        """
        from quantpricer.numerics.monte_carlo.results import MonteCarloResult
        import pickle

        if n_paths is None:
            n_paths = self.config.batch_size

        payoff_serialized = pickle.dumps(payoff)
        path_gen_params = self._extract_generator_params(path_generator)

        batch_size = self.config.chunk_size
        n_batches = (n_paths + batch_size - 1) // batch_size

        base_seed = self.config.seed or np.random.default_rng().integers(0, 2**31)
        seeds = [base_seed + i * 1000 for i in range(n_batches)]

        batch_args = []
        remaining = n_paths
        for i in range(n_batches):
            batch_n = min(batch_size, remaining)
            batch_args.append((
                i,
                batch_n,
                seeds[i],
                path_gen_params,
                T,
                antithetic,
                payoff_serialized,
            ))
            remaining -= batch_n

        # Execute in parallel with exception handling
        executor = self._get_executor()
        futures = [
            executor.submit(_worker_price_terminal_batch, *args)
            for args in batch_args
        ]

        results = []
        errors = []
        for i, future in enumerate(futures):
            try:
                results.append(future.result())
            except Exception as e:
                errors.append(f"Batch {i} failed: {e}")

        if errors:
            raise RuntimeError(
                f"Parallel MC failed with {len(errors)} batch errors:\n"
                + "\n".join(errors[:5])  # Show first 5 errors
            )

        total_sum = sum(r[1] for r in results)
        total_sum_sq = sum(r[2] for r in results)
        total_n = sum(r[3] for r in results)

        # Guard against division by zero when all batches fail
        if total_n == 0:
            raise ValueError("No successful simulation paths were generated")

        mean = total_sum / total_n
        # Clamp variance to 0 to handle floating-point precision errors
        var = max(0.0, (total_sum_sq / total_n) - mean**2)
        std_error = np.sqrt(var / total_n) if var > 0 else 0.0

        value = discount_factor * mean

        return MonteCarloResult(
            value=value,
            std_error=discount_factor * std_error,
            n_paths=total_n,
            confidence_interval=(
                value - 1.96 * discount_factor * std_error,
                value + 1.96 * discount_factor * std_error,
            ),
        )

    def _extract_generator_params(self, path_generator: "PathGenerator") -> Dict[str, Any]:
        """Extract parameters needed to reconstruct path generator.

        Uses get_params() if available (preferred), otherwise falls back to
        attribute inspection.
        """
        # Preferred: use get_params() method if available
        if hasattr(path_generator, "get_params") and callable(path_generator.get_params):
            params = path_generator.get_params()
            params["dynamics"] = path_generator.dynamics_type
            return params

        # Fallback: inspect attributes
        dynamics = path_generator.dynamics_type
        params = {"dynamics": dynamics, "spot": path_generator.spot}

        # Try to get model-specific parameters
        # Check both private (_attr) and public (attr) attributes
        for attr in ["r", "q", "sigma", "v0", "kappa", "theta", "xi", "rho"]:
            # First check public attribute
            if hasattr(path_generator, attr):
                val = getattr(path_generator, attr)
                # Only include if it's a numeric value (not a method)
                if isinstance(val, (int, float, np.number)):
                    params[attr] = val
            # Then check private attribute
            elif hasattr(path_generator, f"_{attr}"):
                val = getattr(path_generator, f"_{attr}")
                if isinstance(val, (int, float, np.number)):
                    params[attr] = val

        return params

    def close(self):
        """Shutdown the executor."""
        if self._executor is not None:
            self._executor.shutdown(wait=True)
            self._executor = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


class BatchProcessor:
    """
    Batch processor for memory-efficient Monte Carlo.

    Processes paths in batches to avoid memory exhaustion with
    large simulations.

    Example:
        >>> processor = BatchProcessor(batch_size=10000)
        >>> for batch_result in processor.process_batches(
        ...     payoff, path_generator, T, n_paths=1000000
        ... ):
        ...     # Process each batch
        ...     pass
    """

    def __init__(self, batch_size: int = 10000, seed: Optional[int] = None):
        """
        Initialize batch processor.

        Args:
            batch_size: Paths per batch
            seed: Random seed
        """
        self.batch_size = batch_size
        self.seed = seed

    def process_batches(
        self,
        payoff: Callable,
        path_generator: "PathGenerator",
        T: float,
        n_paths: int,
        n_steps: int = 252,
        antithetic: bool = True,
    ):
        """
        Generate payoffs in batches.

        Yields BatchResult for each batch, allowing streaming processing
        of large simulations.

        Args:
            payoff: Payoff function
            path_generator: Path generator
            T: Time horizon
            n_paths: Total paths to simulate
            n_steps: Steps per path
            antithetic: Use antithetic variates

        Yields:
            BatchResult with payoffs for each batch
        """
        rng = np.random.default_rng(self.seed)

        n_batches = (n_paths + self.batch_size - 1) // self.batch_size
        remaining = n_paths

        for batch_id in range(n_batches):
            batch_n = min(self.batch_size, remaining)

            paths = path_generator.generate(T, batch_n, n_steps, rng, antithetic)
            payoffs = payoff(paths)

            yield BatchResult(
                payoffs=payoffs,
                n_paths=batch_n,
                batch_id=batch_id,
            )

            remaining -= batch_n

    def compute_price(
        self,
        payoff: Callable,
        path_generator: "PathGenerator",
        T: float,
        discount_factor: float,
        n_paths: int,
        n_steps: int = 252,
        antithetic: bool = True,
    ) -> "MonteCarloResult":
        """
        Compute price using batch processing.

        Memory-efficient alternative to loading all paths at once.

        Args:
            payoff: Payoff function
            path_generator: Path generator
            T: Time horizon
            discount_factor: Discount factor
            n_paths: Total paths
            n_steps: Steps per path
            antithetic: Use antithetic variates

        Returns:
            MonteCarloResult with aggregated statistics
        """
        from quantpricer.numerics.monte_carlo.results import MonteCarloResult

        total_sum = 0.0
        total_sum_sq = 0.0
        total_n = 0

        for batch in self.process_batches(
            payoff, path_generator, T, n_paths, n_steps, antithetic
        ):
            total_sum += np.sum(batch.payoffs)
            total_sum_sq += np.sum(batch.payoffs**2)
            total_n += batch.n_paths

        mean = total_sum / total_n
        # Clamp variance to 0 to handle floating-point precision errors
        var = max(0.0, (total_sum_sq / total_n) - mean**2)
        std_error = np.sqrt(var / total_n) if var > 0 else 0.0

        value = discount_factor * mean

        return MonteCarloResult(
            value=value,
            std_error=discount_factor * std_error,
            n_paths=total_n,
            confidence_interval=(
                value - 1.96 * discount_factor * std_error,
                value + 1.96 * discount_factor * std_error,
            ),
        )


# Optional JAX acceleration
_JAX_AVAILABLE = False
try:
    import jax
    import jax.numpy as jnp
    _JAX_AVAILABLE = True
except ImportError:
    pass


def jax_available() -> bool:
    """Check if JAX is available for GPU acceleration."""
    return _JAX_AVAILABLE


if _JAX_AVAILABLE:
    @jax.jit
    def _jax_gbm_terminal(
        spot: float,
        r: float,
        q: float,
        sigma: float,
        T: float,
        Z: jnp.ndarray,
    ) -> jnp.ndarray:
        """JIT-compiled GBM terminal value computation."""
        drift = (r - q - 0.5 * sigma**2) * T
        diffusion = sigma * jnp.sqrt(T) * Z
        return spot * jnp.exp(drift + diffusion)

    @jax.jit
    def _jax_call_payoff(ST: jnp.ndarray, K: float) -> jnp.ndarray:
        """JIT-compiled call payoff."""
        return jnp.maximum(ST - K, 0)

    class JAXMCEngine:
        """
        JAX-accelerated Monte Carlo engine.

        Uses JAX for GPU acceleration when available.
        Falls back to CPU JAX if no GPU.

        Example:
            >>> engine = JAXMCEngine()
            >>> price = engine.price_european_call(
            ...     spot=100, r=0.05, sigma=0.2, T=1.0, K=100, n_paths=1000000
            ... )
        """

        def __init__(self, seed: int = 42):
            """
            Initialize JAX engine.

            Args:
                seed: Random seed
            """
            self.key = jax.random.PRNGKey(seed)

        def price_european_call(
            self,
            spot: float,
            r: float,
            sigma: float,
            T: float,
            K: float,
            n_paths: int = 100000,
            q: float = 0.0,
        ) -> Tuple[float, float]:
            """
            Price European call using JAX-accelerated MC.

            Args:
                spot: Initial spot price
                r: Risk-free rate
                sigma: Volatility
                T: Time to maturity
                K: Strike
                n_paths: Number of paths
                q: Dividend yield

            Returns:
                Tuple of (price, std_error)
            """
            # Generate random numbers
            self.key, subkey = jax.random.split(self.key)
            Z = jax.random.normal(subkey, shape=(n_paths,))

            # Compute terminal values
            ST = _jax_gbm_terminal(spot, r, q, sigma, T, Z)

            # Compute payoffs
            payoffs = _jax_call_payoff(ST, K)

            # Discount and compute statistics
            df = jnp.exp(-r * T)
            discounted = df * payoffs

            mean = jnp.mean(discounted)
            std = jnp.std(discounted)
            std_error = std / jnp.sqrt(n_paths)

            return float(mean), float(std_error)

        def price_european_put(
            self,
            spot: float,
            r: float,
            sigma: float,
            T: float,
            K: float,
            n_paths: int = 100000,
            q: float = 0.0,
        ) -> Tuple[float, float]:
            """
            Price European put using JAX-accelerated MC.

            Returns:
                Tuple of (price, std_error)
            """
            self.key, subkey = jax.random.split(self.key)
            Z = jax.random.normal(subkey, shape=(n_paths,))

            ST = _jax_gbm_terminal(spot, r, q, sigma, T, Z)
            payoffs = jnp.maximum(K - ST, 0)

            df = jnp.exp(-r * T)
            discounted = df * payoffs

            mean = jnp.mean(discounted)
            std = jnp.std(discounted)
            std_error = std / jnp.sqrt(n_paths)

            return float(mean), float(std_error)
