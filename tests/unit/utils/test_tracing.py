"""Tests for functions that are traced once."""

import jax
import jax.numpy as jnp
import pytest

from ripplegw.utils.tracing import trace_once


@pytest.fixture
def counted():
    """Return a function that counts how often it runs in Python, and the counter."""
    runs = []

    @trace_once
    def function(x, scale=2.0):
        runs.append(x)
        return scale * jnp.sin(x) ** 2

    return function, runs


def test_a_program_traces_it_once(counted):
    function, runs = counted
    result = jax.jit(lambda x: function(x) + function(x + 1) + function(x + 2))(0.3)
    assert len(runs) == 1
    expected = sum(2 * jnp.sin(0.3 + i) ** 2 for i in range(3))
    assert jnp.allclose(result, expected, rtol=1e-14, atol=0.0)


def test_derivatives_in_a_program_use_the_same_trace(counted):
    function, runs = counted

    @jax.jit
    def slopes(x):
        return jax.grad(function)(x) + jax.vmap(jax.grad(function))(jnp.stack([x, x]))

    expected = 4 * 2 * jnp.sin(0.3) * jnp.cos(0.3)
    assert jnp.allclose(slopes(0.3), expected, rtol=1e-14, atol=0.0)
    assert len(runs) == 1


@pytest.mark.parametrize("change", [lambda f: f, jax.grad, jax.vmap])
def test_it_runs_as_it_is_outside_a_program(counted, change):
    function, runs = counted
    x = jnp.arange(3.0) if change is jax.vmap else 0.3
    for _ in range(2):
        change(function)(x)
    assert len(runs) == 2
