"""Helpers for the programs that JAX makes of a waveform."""

from collections.abc import Callable
from functools import wraps

import jax
import jax.numpy as jnp
from jax.core import Tracer


def trace_once[**P, R](function: Callable[P, R]) -> Callable[P, R]:
    """Trace a function only once for each shape of its inputs, where a program uses it many times.

    Outside a program it runs as it is. There, ``jax.jit`` alone would compile it on its own, and
    once more for each derivative, and the many small programs can exhaust the memory map of a process.

    Args:
        function: A pure function of arrays and numbers.

    Returns:
        Callable: The function with the same inputs and results.
    """
    compiled = jax.jit(function)

    @wraps(function)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        # Within a program, a new array is a part of the program and has no value yet.
        in_a_program = isinstance(jnp.zeros(()), Tracer)
        return (compiled if in_a_program else function)(*args, **kwargs)

    return wrapper
