"""Tests of the arrangement of generated code for a GPU, with the code compiled for the CPU."""

import ctypes
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from ripplegw.waveforms.cbc.IMRPhenomX import gpu_source, lane_source
from tests.unit.waveforms.cbc.test_lane_source import (
    BINARY,
    FREQUENCIES,
    POINTS,
    UNARY,
    _portable,
    modes,
    twist,
)

pytestmark = pytest.mark.skipif(shutil.which("c++") is None, reason="needs a compiler")

# What the CUDA compiler provides.
CUDA = """
#include <cmath>
#include <cstdint>
#include <cstring>
#define __device__
#define __forceinline__ inline
#define __noinline__ __attribute__((noinline))
#define LANES_TOGETHER 1
inline void sincos(double x, double* s, double* c) { *s = std::sin(x); *c = std::cos(x); }
inline long long __double_as_longlong(double x) { long long y; std::memcpy(&y, &x, 8); return y; }
inline double __longlong_as_double(long long x) { double y; std::memcpy(&y, &x, 8); return y; }
#include "lanes_cuda.h"
"""
CALL = """
extern "C" void evaluate(const double* point, const double* f, int count, double* out) {
  using namespace lanes;
  double held[setup_held + 1], kept[First::size + Second::size];
  for (double& x : held) x = NAN;
  // A worker that needs a value of another one in the same phase finds none, in one of the two orders.
  for (int phase = 0; phase < setup_phases; ++phase)
    for (int k = 0; k < setup_workers; ++k) setup_part(phase, ORDER, point, held, kept);
  for (int n = 0; n < count; ++n, out += First::outputs + Second::outputs) {
    First::step(f[n], kept, out);
    Second::step(f[n], kept + First::size, out + First::outputs);
  }
}
"""


def _library(code, folder, name):
    path = folder / f"{name}.cc"
    path.write_text(CUDA + code)
    include = Path(lane_source.__file__).parent
    subprocess.run(
        ["c++", "-std=c++17", "-O0", "-shared", "-fPIC", f"-I{include}"]
        + [str(path), "-o", str(folder / f"{name}.so")],
        check=True,
    )
    return ctypes.CDLL(str(folder / f"{name}.so"))


def _address(x):
    return x.ctypes.data_as(ctypes.c_void_p)


def test_phases_give_the_values_of_ripple(tmp_path):
    """The workers share the setup of two functions, in any order within a phase."""
    size = POINTS.shape[1]
    plain = lane_source.source(modes, size, "First") + lane_source.source(
        twist, size, "Second"
    )
    code = gpu_source.source(plain, workers=8)
    assert len(re.findall("cbrt", code)) < len(re.findall("cbrt", plain)) / 2
    expected = np.concatenate([_portable(modes), _portable(twist)], axis=-1)
    values = []
    for name, order in (("up", "k"), ("down", "setup_workers - 1 - k")):
        library = _library(
            f"namespace lanes {{\n{code}}}\n" + CALL.replace("ORDER", order),
            tmp_path,
            name,
        )
        found = np.empty_like(expected)
        for point, out in zip(POINTS, found, strict=True):
            point = np.ascontiguousarray(point)
            library.evaluate(
                _address(point), _address(FREQUENCIES), len(FREQUENCIES), _address(out)
            )
        values.append(found)
    np.testing.assert_array_equal(values[0], values[1])
    # The modes and the twist have different sizes.
    for part in (slice(0, 10), slice(10, None)):
        largest = np.abs(expected[..., part]).max(axis=(1, 2), keepdims=True)
        assert np.max(np.abs(values[0] - expected)[..., part] / largest) < 1e-6


def test_repeated_expressions_are_computed_once():
    """The order of a sum does not matter, and a sine is computed with its cosine."""
    code = """static void setup(const lanes::V* point, lanes::V* kept) {
    const V v1 = point[0];
    const V v2 = point[1];
    const V v3 = v1 + v2;
    const V v4 = v2 + v1;
    const V v5 = v1 - v2;
    const V v6 = v2 - v1;
    const V v7 = sin(v3);
    const V v8 = cos(v4);
    kept[0] = v8;
  }"""
    lines = [x.strip() for x in gpu_source.tidy(code).splitlines()]
    assert "const V v4 = v2 + v1;" not in lines
    assert "const V v6 = v2 - v1;" in lines
    assert lines.count("V sin_v3, cos_v3; sincos(v3, sin_v3, cos_v3);") == 1
    assert lines[-3:-1] == ["const V v8 = cos_v3;", "kept[0] = v8;"]


def test_functions_of_one_number(tmp_path):
    """The functions of lanes_cuda.h agree with numpy and scipy."""
    calls = [f"out[{i}] = {name}(a[{i}]);" for i, name in enumerate(UNARY)]
    calls += [
        f"out[{len(UNARY) + i}] = {name}(a[{len(UNARY) + i}], b[{i}]);"
        for i, name in enumerate(BINARY)
    ]
    library = _library(
        'extern "C" void evaluate(const double* a, const double* b, double* out) {\n'
        "using namespace lanes;\n" + "\n".join(calls).replace("= ", "= lanes::") + "}",
        tmp_path,
        "functions",
    )
    rng = np.random.default_rng(1)
    for _ in range(500):
        a = [rng.uniform(low, high) for _, low, high in UNARY.values()]
        a = np.array(a + [rng.uniform(*x) for _, x, _ in BINARY.values()])
        b = np.array([rng.uniform(*x) for _, _, x in BINARY.values()])
        out = np.empty(len(a))
        library.evaluate(_address(a), _address(b), _address(out))
        expected = [f(x) for (f, *_), x in zip(UNARY.values(), a, strict=False)]
        expected += [
            f(x, y)
            for (f, *_), x, y in zip(BINARY.values(), a[len(UNARY) :], b, strict=True)
        ]
        np.testing.assert_allclose(out, expected, rtol=2e-12, atol=0.0)


def test_linear_systems(tmp_path):
    """A system that needs its rows exchanged is solved as by numpy."""
    library = _library(
        'extern "C" void evaluate(const double* a, const double* b, double* out) '
        "{ lanes::solve<4>(a, b, out); }",
        tmp_path,
        "solve",
    )
    rng = np.random.default_rng(2)
    matrix, right = rng.normal(size=(4, 4)), rng.normal(size=4)
    matrix[0, 0] = 0.0
    out = np.empty(4)
    library.evaluate(_address(matrix), _address(right), _address(out))
    np.testing.assert_allclose(out, np.linalg.solve(matrix, right), rtol=1e-11, atol=0)
