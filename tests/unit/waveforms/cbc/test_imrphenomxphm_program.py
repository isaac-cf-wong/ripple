"""The program that JAX makes of IMRPhenomXPHM."""

import jax
import jax.numpy as jnp

from ripplegw.waveforms.cbc.IMRPhenomX.IMRPhenomXPHM import IMRPhenomXPHM


def test_repeated_parts_are_traced_once():
    """A program that repeats the phase of the 22 mode for each use has over 300,000 lines."""
    params = dict.fromkeys(("s1_x", "s1_y", "s1_z", "s2_x", "s2_y", "s2_z"), 0.1)
    params |= {"M_c": 30.0, "eta": 0.24, "d_L": 1e3, "phase_c": 0.0, "iota": 1.0}
    frequency = jnp.linspace(20.0, 1024.0, 32)
    program = jax.jit(IMRPhenomXPHM(f_ref=20.0).__call__).lower(frequency, params)
    assert program.as_text().count("\n") < 100_000
