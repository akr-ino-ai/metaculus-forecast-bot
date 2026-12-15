"""
Recipe "t4-v1": turns six declared percentiles into a Metaculus CDF.

Pure computation (numpy only, no network). Used by the secondary bot, which posts
the same model answer as the main bot but with this curve shape. The steps are
fixed in the design (08-実装設計, section A and H); do not tune them after
looking at results.
"""
from __future__ import annotations

import math

import numpy as np

RECIPE_VERSION = "t4-v1"
LEVELS = (0.1, 0.2, 0.4, 0.6, 0.8, 0.9)
MIN_OUTSIDE = 0.02

_LEVEL_TOL = 1e-9
_EDGE_TOL = 1e-6  # relative to the question width
_MIN_STEP = 1e-6  # relative to the question width
_MIN_INSIDE = 0.05  # 1 - L - H must stay at least this large


class CurveNotSupported(ValueError):
    """The input is outside what this recipe handles."""


# ---------------------------------------------------------------- Student t, 4 df
def _t4_cdf(x):
    x = np.clip(np.asarray(x, dtype=float), -1e8, 1e8)
    s = 1.0 + x * x / 4.0
    return 0.5 + 0.375 * x / np.sqrt(s) * (1.0 - x * x / (12.0 * s))


def _t4_ppf(p):
    p = np.asarray(p, dtype=float)
    alpha = 4.0 * p * (1.0 - p)
    root = np.sqrt(alpha)
    q = np.cos(np.arccos(root) / 3.0) / root
    x = np.sign(p - 0.5) * 2.0 * np.sqrt(np.maximum(q - 1.0, 0.0))
    for _ in range(2):  # Newton polish
        pdf = 0.375 * (1.0 + x * x / 4.0) ** -2.5
        x = x - (_t4_cdf(x) - p) / pdf
    return x


_Z = [float(_t4_ppf(p)) for p in LEVELS]


# ---------------------------------------------------------------- input checks
def _check_input(percentiles, lower_bound, upper_bound, zero_point, cdf_size):
    if zero_point is not None:
        raise CurveNotSupported("log scale")
    if isinstance(cdf_size, bool) or not isinstance(cdf_size, (int, np.integer)) or cdf_size < 3:
        raise CurveNotSupported("cdf_size")
    bounds = (lower_bound, upper_bound)
    if not all(isinstance(b, (int, float, np.integer, np.floating)) and math.isfinite(b)
               for b in bounds):
        raise CurveNotSupported("bounds")
    if not float(upper_bound) > float(lower_bound):
        raise CurveNotSupported("bounds order")
    pairs = sorted(((float(p), float(v)) for p, v in percentiles), key=lambda pv: pv[0])
    if len(pairs) != len(LEVELS):
        raise CurveNotSupported("levels")
    if any(abs(p - lv) > _LEVEL_TOL for (p, _), lv in zip(pairs, LEVELS)):
        raise CurveNotSupported("levels")
    values = [v for _, v in pairs]
    if not all(math.isfinite(v) for v in values):
        raise CurveNotSupported("non-finite value")
    if any(b < a for a, b in zip(values, values[1:])):
        raise CurveNotSupported("values decrease")
    return values


def _normalize(values, lower, upper, closed_lower, closed_upper):
    """Map values to [0, 1] units of the question width; snap and spread them."""
    width = upper - lower
    tol = _EDGE_TOL * width
    snapped = []
    for v in values:
        if closed_lower and v < lower:
            if lower - v > tol:
                raise CurveNotSupported("below the closed lower bound")
            v = lower
        if closed_upper and v > upper:
            if v - upper > tol:
                raise CurveNotSupported("above the closed upper bound")
            v = upper
        snapped.append(v)
    u = [(v - lower) / width for v in snapped]
    for i in range(1, len(u)):
        u[i] = max(u[i], u[i - 1] + _MIN_STEP)
    return u


# ---------------------------------------------------------------- the curve in unit coordinates
def _make_cdf(x):
    """F(t) for strictly increasing x: PCHIP in z (t4 quantile) space, linear z tails."""
    z = _Z
    h = [x[i + 1] - x[i] for i in range(5)]
    dl = [(z[i + 1] - z[i]) / h[i] for i in range(5)]
    m = [dl[0]] + [0.0] * 4 + [dl[4]]
    for k in range(1, 5):  # Fritsch-Butland
        w1 = 2 * h[k] + h[k - 1]
        w2 = h[k] + 2 * h[k - 1]
        m[k] = (w1 + w2) / (w1 / dl[k - 1] + w2 / dl[k])
    med = (x[2] + x[3]) / 2.0
    s_lo = min(dl[0], (0.0 - z[0]) / (med - x[0]))
    s_hi = min(dl[4], (z[5] - 0.0) / (x[5] - med))
    xs = np.array(x)
    zs, hs, ms = np.array(z), np.array(h), np.array(m)

    def cdf(t):
        t = np.asarray(t, dtype=float)
        i = np.searchsorted(xs[1:5], t, side="left")
        s = np.clip((t - xs[i]) / hs[i], 0.0, 1.0)
        zz = ((1 + 2 * s) * (1 - s) ** 2 * zs[i] + s * (1 - s) ** 2 * hs[i] * ms[i]
              + s * s * (3 - 2 * s) * zs[i + 1] + s * s * (s - 1) * hs[i] * ms[i + 1])
        zz = np.where(t < xs[0], zs[0] + s_lo * (t - xs[0]), zz)
        zz = np.where(t > xs[5], zs[5] + s_hi * (t - xs[5]), zz)
        return _t4_cdf(zz)

    return cdf


def _raw_both_open(x, grid):
    cdf = _make_cdf(x)
    f_lo, f_hi = float(cdf(0.0)), float(cdf(1.0))
    low, high = max(f_lo, MIN_OUTSIDE), max(1.0 - f_hi, MIN_OUTSIDE)
    inside = 1.0 - low - high
    if inside < _MIN_INSIDE:
        raise CurveNotSupported("almost all mass outside the range")
    return low + (cdf(grid) - f_lo) * inside / (f_hi - f_lo)


def _lower_line(cdf, x0, t):
    """F with a straight 0 -> 0.1 line from the closed lower bound up to P10."""
    if x0 <= 0.0:
        return cdf(t)
    return np.where(t < x0, 0.1 * t / x0, cdf(t))


def _raw_lower_closed(x, grid):
    cdf = _make_cdf(x)
    f = _lower_line(cdf, x[0], grid)
    f_hi = float(_lower_line(cdf, x[0], np.array(1.0)))
    if f_hi < _MIN_INSIDE:
        raise CurveNotSupported("almost all mass above the range")
    if x[5] < 1.0 and f_hi > 0.9:
        high = max(1.0 - f_hi, MIN_OUTSIDE)
        shrunk = 0.9 + (f - 0.9) * (0.1 - high) / (f_hi - 0.9)
        f = np.where(grid > x[5], shrunk, f)
    f = np.array(f, dtype=float)
    f[0] = 0.0
    return f


def _raw_both_closed(x, grid):
    cdf = _make_cdf(x)
    f = cdf(grid)
    if x[0] > 0.0:
        f = np.where(grid < x[0], 0.1 * grid / x[0], f)
    if x[5] < 1.0:
        f = np.where(grid > x[5], 0.9 + 0.1 * (grid - x[5]) / (1.0 - x[5]), f)
    f = np.array(f, dtype=float)
    f[0], f[-1] = 0.0, 1.0
    return f


# ---------------------------------------------------------------- public entry
def build_curve(percentiles, *, lower_bound, upper_bound, open_lower_bound,
                open_upper_bound, zero_point, cdf_size) -> list[float]:
    values = _check_input(percentiles, lower_bound, upper_bound, zero_point, cdf_size)
    lower, upper = float(lower_bound), float(upper_bound)
    n = int(cdf_size)

    # Upper closed and lower open is the mirror image of lower closed and upper open.
    mirrored = (not open_upper_bound) and bool(open_lower_bound)
    if mirrored:
        values = [-v for v in reversed(values)]
        lower, upper = -upper, -lower
        open_l, open_u = open_upper_bound, open_lower_bound
    else:
        open_l, open_u = bool(open_lower_bound), bool(open_upper_bound)

    x = _normalize(values, lower, upper, not open_l, not open_u)
    grid = np.arange(n) / (n - 1)
    if open_l and open_u:
        raw = _raw_both_open(x, grid)
    elif open_u:
        raw = _raw_lower_closed(x, grid)
    else:
        raw = _raw_both_closed(x, grid)
    raw = [float(v) for v in raw]
    if mirrored:
        raw = [1.0 - v for v in reversed(raw)]

    return _standardize_and_check(raw, bool(open_lower_bound), bool(open_upper_bound), n,
                                  float(lower_bound), float(upper_bound))


def _standardize_and_check(raw, open_lower, open_upper, n, lower, upper):
    from forecasting_tools import NumericDistribution

    # The standardizer reads only the open flags and the length; skip field validation.
    dist = NumericDistribution.model_construct(
        declared_percentiles=[], open_lower_bound=open_lower, open_upper_bound=open_upper,
        lower_bound=lower, upper_bound=upper, zero_point=None, cdf_size=n,
        standardize_cdf=True, strict_validation=False, is_date=False,
    )
    cdf = dist._standardize_cdf(list(raw))

    if len(cdf) != n:
        raise ValueError("curve length")
    arr = np.array(cdf, dtype=float)
    if not np.all(np.isfinite(arr)) or arr.min() < 0.0 or arr.max() > 1.0:
        raise ValueError("curve values")
    steps = np.diff(arr)
    if steps.min() < 0.01 / (n - 1) - 1e-9:
        raise ValueError("curve step too small")
    if steps.max() > 0.2 * 200 / (n - 1) + 1e-9:
        raise ValueError("curve step too large")
    if not open_lower and abs(arr[0]) > 1e-9:
        raise ValueError("closed lower end")
    if not open_upper and abs(arr[-1] - 1.0) > 1e-9:
        raise ValueError("closed upper end")
    return cdf
