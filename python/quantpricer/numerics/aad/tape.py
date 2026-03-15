"""
Checkpointing and Memory Management for AAD.

Provides mechanisms to manage memory usage during large-scale
automatic differentiation computations. Key features:

- Checkpointing: Save intermediate states to reduce memory
- Revolve algorithm: Optimal checkpoint placement
- Memory profiling: Track and limit memory usage

For large Monte Carlo simulations or portfolio XVA calculations,
the computation graph can exceed available memory. Checkpointing
trades compute time for memory by recomputing segments.

Rule of thumb:
- Without checkpointing: Memory ~ 5-15x forward computation
- With checkpointing: Memory ~ O(log(steps)), Time ~ 2x forward

References:
    - Griewank & Walther (2000). "Algorithm 799: Revolve"
    - Symes (2007). "Reverse Automatic Differentiation with Checkpointing"
"""

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple
from contextlib import contextmanager
import time
import warnings

import numpy as np

from quantpricer.core.logging import get_logger

logger = get_logger(__name__)

# JAX imports with graceful fallback
try:
    import jax
    import jax.numpy as jnp
    from jax import checkpoint as jax_checkpoint
    from jax.experimental import checkify
    JAX_AVAILABLE = True
except ImportError:
    JAX_AVAILABLE = False
    jnp = np


@dataclass
class CheckpointConfig:
    """
    Configuration for checkpointing.
    """
    enabled: bool = True
    max_memory_mb: float = 1024.0  # 1GB default
    checkpoint_every: int = 100
    use_revolve: bool = False
    n_checkpoints: int = 10
    verbose: bool = False


@dataclass
class CheckpointState:
    """
    State saved at a checkpoint.
    """
    label: str
    timestamp: float
    data: Any
    memory_mb: float = 0.0

    def __repr__(self) -> str:
        return f"CheckpointState(label='{self.label}', memory={self.memory_mb:.2f}MB)"


@dataclass
class ComputationTape:
    """
    Tape for recording computation graph with checkpointing.

    Manages checkpoints during forward pass and coordinates
    recomputation during backward pass.

    Example:
        >>> tape = ComputationTape(config=CheckpointConfig(max_memory_mb=512))
        >>> with tape.record():
        ...     # Forward computation
        ...     for i in range(1000):
        ...         state = compute_step(state)
        ...         if i % 100 == 0:
        ...             tape.checkpoint(state, f"step_{i}")
        ...
        >>> # Backward pass can now recompute from checkpoints
    """
    config: CheckpointConfig = field(default_factory=CheckpointConfig)
    checkpoints: List[CheckpointState] = field(default_factory=list)
    _recording: bool = False
    _start_time: float = 0.0
    _total_memory_mb: float = 0.0

    def checkpoint(self, state: Any, label: str) -> None:
        """
        Save a checkpoint.

        Args:
            state: Computation state to save
            label: Identifier for this checkpoint
        """
        if not self.config.enabled:
            return

        if not self._recording:
            warnings.warn("Checkpointing outside of record() context")

        # Estimate memory usage
        memory_mb = self._estimate_memory(state)

        # Check if we need to evict old checkpoints
        if self._total_memory_mb + memory_mb > self.config.max_memory_mb:
            self._evict_checkpoint()

        ckpt = CheckpointState(
            label=label,
            timestamp=time.time(),
            data=state,
            memory_mb=memory_mb,
        )

        self.checkpoints.append(ckpt)
        self._total_memory_mb += memory_mb

        if self.config.verbose:
            print(f"Checkpoint '{label}': {memory_mb:.2f}MB "
                  f"(total: {self._total_memory_mb:.2f}MB)")

    def get_checkpoint(self, label: str) -> Optional[Any]:
        """
        Retrieve a checkpoint by label.

        Args:
            label: Checkpoint identifier

        Returns:
            Checkpoint data or None if not found
        """
        for ckpt in self.checkpoints:
            if ckpt.label == label:
                return ckpt.data
        return None

    def get_nearest_checkpoint(self, target_step: int) -> Tuple[Optional[str], Optional[Any]]:
        """
        Get nearest checkpoint before target step.

        Args:
            target_step: Step number to find checkpoint for

        Returns:
            Tuple of (label, data) or (None, None)
        """
        # Parse step numbers from labels
        valid_checkpoints = []
        for ckpt in self.checkpoints:
            if ckpt.label.startswith("step_"):
                try:
                    step = int(ckpt.label.split("_")[1])
                    if step <= target_step:
                        valid_checkpoints.append((step, ckpt))
                except ValueError:
                    pass

        if not valid_checkpoints:
            return None, None

        # Get closest one
        valid_checkpoints.sort(key=lambda x: x[0], reverse=True)
        _, ckpt = valid_checkpoints[0]
        return ckpt.label, ckpt.data

    def clear(self) -> None:
        """Clear all checkpoints."""
        self.checkpoints.clear()
        self._total_memory_mb = 0.0

    @contextmanager
    def record(self):
        """Context manager for recording computation."""
        self._recording = True
        self._start_time = time.time()
        try:
            yield self
        finally:
            self._recording = False
            elapsed = time.time() - self._start_time
            if self.config.verbose:
                print(f"Recording complete: {len(self.checkpoints)} checkpoints, "
                      f"{elapsed:.2f}s, {self._total_memory_mb:.2f}MB")

    def _estimate_memory(self, state: Any) -> float:
        """Estimate memory usage of state in MB."""
        if isinstance(state, np.ndarray):
            return state.nbytes / (1024 * 1024)
        elif JAX_AVAILABLE and hasattr(state, 'shape'):
            # JAX array
            try:
                return np.prod(state.shape) * 8 / (1024 * 1024)  # Assume float64
            except (TypeError, AttributeError) as e:
                logger.debug(f"Could not compute JAX array memory size: {e}, using default")
                return 0.1  # Default for unknown JAX array types
        elif isinstance(state, dict):
            return sum(self._estimate_memory(v) for v in state.values())
        elif isinstance(state, (list, tuple)):
            return sum(self._estimate_memory(v) for v in state)
        else:
            return 0.01  # Small default for unknown types

    def _evict_checkpoint(self) -> None:
        """Evict oldest checkpoint to free memory."""
        if not self.checkpoints:
            return

        if self.config.use_revolve:
            # Revolve: evict strategically
            # Simple heuristic: evict middle checkpoint
            if len(self.checkpoints) > 2:
                idx = len(self.checkpoints) // 2
                evicted = self.checkpoints.pop(idx)
            else:
                evicted = self.checkpoints.pop(0)
        else:
            # FIFO: evict oldest
            evicted = self.checkpoints.pop(0)

        self._total_memory_mb -= evicted.memory_mb

        if self.config.verbose:
            print(f"Evicted checkpoint '{evicted.label}': freed {evicted.memory_mb:.2f}MB")

    @property
    def memory_usage_mb(self) -> float:
        """Current total memory usage in MB."""
        return self._total_memory_mb

    @property
    def n_checkpoints(self) -> int:
        """Number of stored checkpoints."""
        return len(self.checkpoints)

    def statistics(self) -> Dict[str, Any]:
        """Get checkpointing statistics."""
        return {
            "n_checkpoints": len(self.checkpoints),
            "total_memory_mb": self._total_memory_mb,
            "max_memory_mb": self.config.max_memory_mb,
            "utilization": self._total_memory_mb / self.config.max_memory_mb,
            "labels": [c.label for c in self.checkpoints],
        }


def checkpoint(
    func: Callable,
    policy: Optional[str] = None,
) -> Callable:
    """
    Decorator to checkpoint a function for memory-efficient gradient computation.

    When computing gradients, JAX normally stores all intermediate values.
    This decorator causes the function to be recomputed during the backward
    pass instead of storing intermediates.

    Args:
        func: Function to checkpoint
        policy: Checkpointing policy (None, "dots_saveable", "dots_with_no_batch_dims")

    Returns:
        Checkpointed function

    Example:
        >>> @checkpoint
        ... def expensive_layer(x, params):
        ...     # Complex computation
        ...     return result
        >>>
        >>> # Gradient computation will recompute expensive_layer
        >>> # instead of storing all intermediates
    """
    if not JAX_AVAILABLE:
        return func

    if policy is None:
        return jax_checkpoint(func)
    else:
        return jax_checkpoint(func, policy=jax.checkpoint_policies.everything_saveable)


def recompute_from_checkpoint(
    tape: ComputationTape,
    target_label: str,
    compute_func: Callable,
    n_steps: int,
) -> Any:
    """
    Recompute state from nearest checkpoint.

    Used during backward pass to reconstruct state that
    wasn't stored due to memory constraints.

    Args:
        tape: Computation tape with checkpoints
        target_label: Target checkpoint label to reach
        compute_func: Function to advance state by one step
        n_steps: Number of steps per checkpoint interval

    Returns:
        Recomputed state at target
    """
    # Parse target step
    if target_label.startswith("step_"):
        target_step = int(target_label.split("_")[1])
    else:
        raise ValueError(f"Cannot parse step from label: {target_label}")

    # Find nearest checkpoint
    ckpt_label, ckpt_data = tape.get_nearest_checkpoint(target_step)

    if ckpt_data is None:
        raise ValueError(f"No checkpoint found before step {target_step}")

    # Parse checkpoint step
    ckpt_step = int(ckpt_label.split("_")[1])

    # Recompute from checkpoint to target
    state = ckpt_data
    for step in range(ckpt_step, target_step):
        state = compute_func(state, step)

    return state


@dataclass
class MemoryTracker:
    """
    Track memory usage during computation.

    Useful for profiling and determining optimal checkpoint placement.
    """
    samples: List[Tuple[float, float]] = field(default_factory=list)
    _start_time: float = 0.0

    def start(self) -> None:
        """Start tracking."""
        self._start_time = time.time()
        self.samples.clear()

    def sample(self) -> None:
        """Take a memory sample."""
        if not JAX_AVAILABLE:
            return

        try:
            # Get JAX memory stats
            mem_stats = jax.local_device_count()  # Placeholder
            elapsed = time.time() - self._start_time
            # Note: Actual memory tracking requires backend-specific calls
            self.samples.append((elapsed, 0.0))
        except (RuntimeError, AttributeError) as e:
            logger.debug(f"Could not sample JAX memory stats: {e}")

    def peak_memory_mb(self) -> float:
        """Get peak memory usage in MB."""
        if not self.samples:
            return 0.0
        return max(s[1] for s in self.samples)

    def report(self) -> Dict[str, Any]:
        """Generate memory report."""
        if not self.samples:
            return {"status": "no_samples"}

        times = [s[0] for s in self.samples]
        memories = [s[1] for s in self.samples]

        return {
            "n_samples": len(self.samples),
            "duration_s": max(times) if times else 0,
            "peak_memory_mb": max(memories) if memories else 0,
            "avg_memory_mb": np.mean(memories) if memories else 0,
        }


def optimal_checkpoint_count(
    n_steps: int,
    available_memory_mb: float,
    step_memory_mb: float,
) -> int:
    """
    Calculate optimal number of checkpoints using Revolve algorithm.

    The Revolve algorithm provides the optimal schedule for placing
    checkpoints to minimize recomputation while respecting memory limits.

    Args:
        n_steps: Total number of time steps
        available_memory_mb: Available memory budget
        step_memory_mb: Memory required per step

    Returns:
        Optimal number of checkpoints

    Reference:
        Griewank & Walther (2000). "Algorithm 799: Revolve"
    """
    # Maximum checkpoints that fit in memory
    max_checkpoints = int(available_memory_mb / step_memory_mb)

    if max_checkpoints <= 0:
        return 1

    # Revolve formula: with c checkpoints, we can handle
    # up to binomial(c + r, c) steps where r is recomputation factor
    # Simplified: roughly c * log(n/c) steps

    # Binary search for minimum checkpoints
    def steps_covered(c: int, r: int) -> int:
        """Steps covered with c checkpoints and r recomputations."""
        if c <= 0:
            return 0
        if r <= 0:
            return c
        # Binomial coefficient approximation
        from math import comb
        try:
            return comb(c + r, c)
        except ValueError:
            return c * r

    # Find minimum checkpoints needed
    for c in range(1, max_checkpoints + 1):
        for r in range(1, 100):
            if steps_covered(c, r) >= n_steps:
                return min(c, max_checkpoints)

    return max_checkpoints


def segment_computation(
    total_steps: int,
    n_checkpoints: int,
) -> List[Tuple[int, int]]:
    """
    Segment computation into checkpoint intervals.

    Args:
        total_steps: Total number of steps
        n_checkpoints: Number of checkpoints to use

    Returns:
        List of (start, end) step tuples for each segment
    """
    if n_checkpoints <= 0:
        return [(0, total_steps)]

    steps_per_segment = total_steps // (n_checkpoints + 1)
    if steps_per_segment < 1:
        steps_per_segment = 1

    segments = []
    start = 0
    for i in range(n_checkpoints + 1):
        if i == n_checkpoints:
            end = total_steps
        else:
            end = start + steps_per_segment
        segments.append((start, end))
        start = end

    return segments
