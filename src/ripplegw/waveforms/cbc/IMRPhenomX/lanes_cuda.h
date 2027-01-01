// Double precision arithmetic under the names of lanes.h, so that the generated IMRPhenomX kernels run on a GPU.
// Every thread has one point, so a value is one number here.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>

namespace lanes {
#define LANES __device__ __forceinline__
typedef double V;
// A mask holds all ones or zero, as in lanes.h. A comparison of two numbers becomes one.
struct M {
  int64_t x;
  M() = default;
  LANES M(bool on) : x(on ? -1 : 0) {}
  LANES M(int64_t x) : x(x) {}
};
LANES M operator&(M a, M b) { return M(a.x & b.x); }
LANES M operator|(M a, M b) { return M(a.x | b.x); }
LANES M operator~(M a) { return M(~a.x); }
LANES M operator>>(M a, int n) { return M(a.x >> n); }
LANES M operator==(M a, M b) { return M(a.x == b.x); }
LANES M operator!=(M a, M b) { return M(a.x != b.x); }
LANES M operator<(M a, int b) { return M(a.x < int64_t(b)); }

LANES V all(double x) { return x; }
LANES M bits(V x) { return M(int64_t(__double_as_longlong(x))); }
LANES V real(M m) { return __longlong_as_double(m.x); }
LANES V pick(M m, V a, V b) { return m.x ? a : b; }
LANES V abs(V x) { return ::fabs(x); }
LANES V sqrt(V x) { return ::sqrt(x); }
// Both return NaN when an argument is NaN, as XLA does.
LANES V max(V a, V b) { return a > b || a != a ? a : b; }
LANES V min(V a, V b) { return a < b || a != a ? a : b; }
LANES V rem(V a, V b) { return ::fmod(a, b); }
LANES V sign(V x) { return x > 0 ? 1.0 : x < 0 ? -1.0 : x; }
LANES V sin(V x) { return ::sin(x); }
LANES V cos(V x) { return ::cos(x); }
LANES void sincos(V x, V& s, V& c) { ::sincos(x, &s, &c); }
LANES V tan(V x) { return ::tan(x); }
LANES V atan(V x) { return ::atan(x); }
LANES V atan2(V y, V x) { return ::atan2(y, x); }
LANES V asin(V x) { return ::asin(x); }
LANES V acos(V x) { return ::acos(x); }
LANES V exp(V x) { return ::exp(x); }
LANES V log(V x) { return ::log(x); }
LANES V pow(V x, V y) { return ::pow(x, y); }
LANES V cbrt(V x) { return ::cbrt(x); }
LANES V tanh(V x) { return ::tanh(x); }
LANES V atanh(V x) { return ::atanh(x); }

// Incomplete elliptic integral of the first kind for any amplitude, by the arithmetic-geometric mean.
LANES V ellint_F(V phi, V k) {
  double a = 1.0, b = ::sqrt((1.0 - k) * (1.0 + k)), t = phi, scale = 1.0;
  for (int n = 0; n < 40 && ::fabs(a - b) > 1e-16 * a; ++n) {
    const double turn = ::floor(t / M_PI + 0.5);
    t += turn * M_PI + ::atan(b / a * ::tan(t));
    const double mean = 0.5 * (a + b);
    b = ::sqrt(a * b);
    a = mean;
    scale *= 2.0;
  }
  return t / (scale * a);
}

// Solve a small dense system by elimination with partial pivoting.
template <int N>
__device__ __noinline__ void solve(const V* matrix, const V* right, V* out) {
  double a[N][N + 1];
  for (int i = 0; i < N; ++i) {
    for (int j = 0; j < N; ++j) a[i][j] = matrix[i * N + j];
    a[i][N] = right[i];
  }
  for (int c = 0; c < N; ++c) {
    int best = c;
    for (int r = c + 1; r < N; ++r) if (::fabs(a[r][c]) > ::fabs(a[best][c])) best = r;
    if (best != c) for (int j = c; j <= N; ++j) { const double x = a[c][j]; a[c][j] = a[best][j]; a[best][j] = x; }
    for (int r = c + 1; r < N; ++r) {
      const double factor = a[r][c] / a[c][c];
      for (int j = c + 1; j <= N; ++j) a[r][j] -= factor * a[c][j];
    }
  }
  for (int i = N - 1; i >= 0; --i) {
    double x = a[i][N];
    for (int j = i + 1; j < N; ++j) x -= a[i][j] * out[j];
    out[i] = x / a[i][i];
  }
}
#undef LANES
}  // namespace lanes
