"""
Offline test for curve_recipe.build_curve (design 08, section A and F).
No network, no model. Pure numpy math plus the library's private standardizer.

Run from the repo root:  python tools/test_curve_recipe.py

What the numbers rest on
- The t4 anchors (P90 = 1.5332, P95 = 2.1318, P97.5 = 2.7764, P99 = 3.7469) are the
  standard Student t table values for 4 degrees of freedom.
- "Reference" below is a second, plain implementation of steps 3 to 7 of the recipe
  (hand-written PCHIP with the Fritsch-Butland slopes and secant end slopes). For
  inputs where the library's standardizer does not cap any bin, the standardizer is an
  affine map, so build_curve's output can be turned back into the raw curve and
  compared with the reference.
- Mirror test: standardizer weights are symmetric under (F, location) -> (1-F, 1-location),
  so a mirrored question must give the mirrored curve. The only asymmetry left is the
  library's bisection, which stops at hi - lo < 2e-5 on a scale factor, so a cumulative
  error of 2e-5 at most; the tolerance used is 1e-4. Inputs with tied values are left
  out of the mirror test because the 1e-6 * width shift goes forward and mirrors backwards.
"""
import math
import os
import sys
from datetime import datetime, timezone
from importlib import metadata

sys.path.insert(0, os.getcwd())
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

import numpy as np  # noqa: E402

import curve_recipe as cr  # noqa: E402

failures = []


def check(name, cond):
    print(("PASS " if cond else "FAIL ") + name)
    if not cond:
        failures.append(name)


def raises(exc, fn, *a, **kw):
    try:
        fn(*a, **kw)
    except exc:
        return True
    except Exception as e:  # wrong type
        print("   (raised %s: %s)" % (type(e).__name__, e))
        return False
    return False


def build(vals, lo, hi, open_lo, open_hi, n, levels=cr.LEVELS, zero_point=None):
    return cr.build_curve(
        [(p, v) for p, v in zip(levels, vals)],
        lower_bound=lo,
        upper_bound=hi,
        open_lower_bound=open_lo,
        open_upper_bound=open_hi,
        zero_point=zero_point,
        cdf_size=n,
    )


def pmf_cap(n):
    # Metaculus limit (library: get_max_pmf_value(n, include_wiggle_room=False)).
    return 0.2 * 200 / (n - 1)


def valid(cdf, n, open_lo, open_hi):
    """Step 10 checks, written independently of the implementation."""
    if not (isinstance(cdf, list) and len(cdf) == n):
        return False
    if not all(isinstance(v, float) and math.isfinite(v) and 0 <= v <= 1 for v in cdf):
        return False
    d = np.diff(cdf)
    if d.min() < 0.01 / (n - 1) - 1e-9:
        return False
    if d.max() > pmf_cap(n) + 1e-9:
        return False
    if not open_lo and abs(cdf[0]) > 1e-9:
        return False
    if not open_hi and abs(cdf[-1] - 1) > 1e-9:
        return False
    if open_lo and cdf[0] < cr.MIN_OUTSIDE - 1e-9:
        return False
    if open_hi and 1 - cdf[-1] < cr.MIN_OUTSIDE - 1e-9:
        return False
    return True


# ---------------------------------------------------------------- reference
def t4_cdf_ref(x):
    s = 1 + x * x / 4
    return 0.5 + 0.375 * x / math.sqrt(s) * (1 - x * x / (12 * s))


def t4_ppf_ref(p):
    lo, hi = -60.0, 60.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if t4_cdf_ref(mid) < p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def make_F(xs):
    z = [t4_ppf_ref(p) for p in cr.LEVELS]
    h = [xs[i + 1] - xs[i] for i in range(5)]
    dl = [(z[i + 1] - z[i]) / h[i] for i in range(5)]
    m = [0.0] * 6
    for k in range(1, 5):
        w1 = 2 * h[k] + h[k - 1]
        w2 = h[k] + 2 * h[k - 1]
        m[k] = (w1 + w2) / (w1 / dl[k - 1] + w2 / dl[k])
    m[0], m[5] = dl[0], dl[4]
    med = (xs[2] + xs[3]) / 2
    s_lo = min(dl[0], (0 - z[0]) / (med - xs[0]))
    s_hi = min(dl[4], (z[5] - 0) / (xs[5] - med))

    def F(t):
        if t < xs[0]:
            return t4_cdf_ref(z[0] + s_lo * (t - xs[0]))
        if t > xs[5]:
            return t4_cdf_ref(z[5] + s_hi * (t - xs[5]))
        i = 0
        while i < 4 and t > xs[i + 1]:
            i += 1
        s = (t - xs[i]) / h[i]
        zz = ((1 + 2 * s) * (1 - s) ** 2 * z[i] + s * (1 - s) ** 2 * h[i] * m[i]
              + s * s * (3 - 2 * s) * z[i + 1] + s * s * (s - 1) * h[i] * m[i + 1])
        return t4_cdf_ref(zz)

    return F


def reference_pre(vals, lo, hi, open_lo, open_hi, n):
    """Raw curve before the library standardizer (steps 3 to 7, strictly increasing inputs)."""
    xs = list(vals)
    grid = [lo + (hi - lo) * i / (n - 1) for i in range(n)]
    F = make_F(xs)
    if open_lo and open_hi:
        Fl, Fh = F(lo), F(hi)
        L, H = max(Fl, 0.02), max(1 - Fh, 0.02)
        return [L + (F(t) - Fl) * (1 - L - H) / (Fh - Fl) for t in grid]
    if (not open_lo) and open_hi:
        def G(t):
            return 0.1 * (t - lo) / (xs[0] - lo) if t < xs[0] else F(t)
        out = [G(t) for t in grid]
        Fh = G(hi)
        if xs[5] < hi:
            H = max(1 - Fh, 0.02)
            out = [0.9 + (f - 0.9) * (0.1 - H) / (Fh - 0.9) if t > xs[5] else f
                   for f, t in zip(out, grid)]
        out[0] = 0.0
        return out
    if not open_lo and not open_hi:
        out = []
        for t in grid:
            if t < xs[0]:
                out.append(0.1 * (t - lo) / (xs[0] - lo))
            elif t > xs[5]:
                out.append(0.9 + 0.1 * (t - xs[5]) / (hi - xs[5]))
            else:
                out.append(F(t))
        out[0], out[-1] = 0.0, 1.0
        return out
    raise AssertionError("not used")


def unstandardize(cdf, open_lo, open_hi):
    n = len(cdf)
    res = []
    for i, v in enumerate(cdf):
        loc = i / (n - 1)
        if open_lo and open_hi:
            res.append((v - 0.01 * loc - 0.001) / 0.988)
        elif open_lo:
            res.append((v - 0.01 * loc - 0.001) / 0.989)
        elif open_hi:
            res.append((v - 0.01 * loc) / 0.989)
        else:
            res.append((v - 0.01 * loc) / 0.99)
    return res


def mirror(case):
    vals, lo, hi, open_lo, open_hi, n = case
    return ([-v for v in reversed(vals)], -hi, -lo, open_hi, open_lo, n)


def interp_at(cdf, lo, hi, x):
    grid = np.linspace(lo, hi, len(cdf))
    return float(np.interp(x, grid, cdf))


# ---------------------------------------------------------------- 0. contract
check("RECIPE_VERSION is t4-v1", cr.RECIPE_VERSION == "t4-v1")
check("LEVELS", tuple(cr.LEVELS) == (0.1, 0.2, 0.4, 0.6, 0.8, 0.9))
check("MIN_OUTSIDE is 0.02", cr.MIN_OUTSIDE == 0.02)
check("CurveNotSupported is a ValueError", issubclass(cr.CurveNotSupported, ValueError))

lib_version = metadata.version("forecasting_tools")
check("forecasting_tools is 0.3.5 (the recipe calls its private _standardize_cdf)",
      lib_version == "0.3.5")
from forecasting_tools import NumericDistribution  # noqa: E402

check("NumericDistribution._standardize_cdf exists",
      callable(getattr(NumericDistribution, "_standardize_cdf", None)))

# ---------------------------------------------------------------- 1. t4 cdf / ppf
check("t4 cdf(0) = 0.5", abs(cr._t4_cdf(0.0) - 0.5) < 1e-12)
check("t4 cdf(1.5332) = 0.90 (table: P90 = 1.5332)", abs(float(cr._t4_cdf(1.5332)) - 0.90) < 2e-5)
check("t4 cdf(2.1318) = 0.95", abs(float(cr._t4_cdf(2.1318)) - 0.95) < 2e-5)
check("t4 cdf(2.7764) = 0.975", abs(float(cr._t4_cdf(2.7764)) - 0.975) < 2e-5)
check("t4 cdf(3.7469) = 0.99 (table: P99 = 3.7469)", abs(float(cr._t4_cdf(3.7469)) - 0.99) < 2e-5)
check("t4 ppf(0.9) = 1.5332", abs(float(cr._t4_ppf(0.9)) - 1.5332) < 1e-4)
check("t4 ppf(0.95) = 2.1318", abs(float(cr._t4_ppf(0.95)) - 2.1318) < 1e-4)
check("t4 ppf(0.975) = 2.7764", abs(float(cr._t4_ppf(0.975)) - 2.7764) < 1e-4)
check("t4 ppf(0.99) = 3.7469", abs(float(cr._t4_ppf(0.99)) - 3.7469) < 1e-4)
check("t4 ppf(0.5) = 0", abs(float(cr._t4_ppf(0.5))) < 1e-9)
check("t4 cdf is odd around 0.5",
      all(abs(float(cr._t4_cdf(-x)) - (1 - float(cr._t4_cdf(x)))) < 1e-12 for x in (0.3, 1.1, 2.5, 7.0)))
check("t4 ppf(cdf(x)) round trip",
      all(abs(float(cr._t4_ppf(float(cr._t4_cdf(x)))) - x) < 1e-7 for x in (-6, -2.2, -0.4, 0.9, 3.3, 8)))
check("t4 ppf is odd", all(abs(float(cr._t4_ppf(p)) + float(cr._t4_ppf(1 - p))) < 1e-9
                           for p in (0.1, 0.2, 0.4, 0.01)))
check("t4 cdf is increasing", all(cr._t4_cdf(a) < cr._t4_cdf(b) for a, b in
                                  zip(np.linspace(-8, 7.9, 60), np.linspace(-7.9, 8, 60))))
check("t4 cdf has heavier tails than the normal at x = 4",
      1 - float(cr._t4_cdf(4.0)) > 1 - 0.5 * (1 + math.erf(4 / math.sqrt(2))))

# ---------------------------------------------------------------- 2. real examples
# Each case: (values, lower, upper, open_lower, open_upper, cdf_size)
EX_NUM201 = ([0, 0.1, 1.3, 4.0, 9.8, 15.5], 0, 40, False, True, 201)
# The design lists "lower 0, upper 9, 10 points" for the second discrete example, but with those
# literal numbers the first four bins are 0.397/0.199/0.175/0.091. The stated bins 0.230, 0.276,
# 0.186, 0.132 are reproduced (max error 0.0004) by bins centred on integers: lower -0.5,
# upper 8.5, 10 points. The test uses the reproducing range and keeps the literal one for
# the generic checks only. (Reported to the PM.)
EX_DISC10 = ([0, 0.4, 1, 2, 3.2, 4.6], -0.5, 8.5, False, True, 10)
EX_DISC10_LITERAL = ([0, 0.4, 1, 2, 3.2, 4.6], 0, 9, False, True, 10)
EX_DISC14 = ([2, 2.5, 3, 3.3, 3.5, 4], 0, 6.5, False, True, 14)
EX_DISC9 = ([30.7, 31.2, 32.0, 32.7, 33.3, 34.0], 27.5, 35.5, True, True, 9)
# Synthetic: both sides open, 201 points, wide.
SYN_OPEN_WIDE = ([20, 28, 41, 55, 69, 80], 0, 100, True, True, 201)
# Synthetic: both open, but the percentiles spill over the bounds (L, H above 0.02).
SYN_OPEN_SPILL = ([20, 28, 41, 55, 69, 80], 30, 70, True, True, 201)
SYN_UPPER_CLOSED = ([2, 6, 11, 16, 24, 31], 0, 40, True, False, 201)
SYN_BOTH_CLOSED = ([5, 12, 30, 50, 70, 90], 0, 100, False, False, 201)

CASES = {
    "numeric201 lower closed, P10 = lower": EX_NUM201,
    "discrete10 (-0.5..8.5) P10 = lower": EX_DISC10,
    "discrete10 literal 0..9": EX_DISC10_LITERAL,
    "discrete14 lower closed, P10 > lower": EX_DISC14,
    "discrete9 both open": EX_DISC9,
    "synthetic both open 201": SYN_OPEN_WIDE,
    "synthetic both open, spilling over the bounds": SYN_OPEN_SPILL,
    "synthetic upper closed 201": SYN_UPPER_CLOSED,
    "synthetic both closed 201": SYN_BOTH_CLOSED,
}
OUT = {}
for name, case in CASES.items():
    vals, lo, hi, ol, oh, n = case
    out = build(*case)
    OUT[name] = out
    check(f"[{name}] valid curve (length, range, steps, ends, outside >= 2%)", valid(out, n, ol, oh))
    check(f"[{name}] deterministic and does not touch its input",
          build(*case) == out)

out = OUT["numeric201 lower closed, P10 = lower"]
check("numeric201: P10 = lower puts more than 10% in the first bin", out[1] - out[0] > 0.10)
check("numeric201: first bin is 0.19 +- 0.01 (the library cap for 201 points)",
      abs((out[1] - out[0]) - 0.19) < 0.01)
check("numeric201: lower end is exactly 0", out[0] == 0.0 or abs(out[0]) < 1e-12)
check("numeric201: upper outside probability above 2%", 1 - out[-1] >= 0.02)

out = OUT["discrete10 (-0.5..8.5) P10 = lower"]
want = [0.230, 0.276, 0.186, 0.132]
got = list(np.diff(out)[:4])
check("discrete10: first four bins are 0.230 0.276 0.186 0.132 +- 0.01 (got %s)"
      % [round(g, 3) for g in got], all(abs(g - w) <= 0.01 for g, w in zip(got, want)))
check("discrete10: P10 = lower gives more than 10% in the first bin", out[1] - out[0] > 0.10)

out = OUT["discrete14 lower closed, P10 > lower"]
check("discrete14: closed lower end is 0", abs(out[0]) < 1e-12)
check("discrete14: straight line below P10 (value at 1.0 is about 0.05)",
      abs(interp_at(out, 0, 6.5, 1.0) - 0.05) < 0.01)
check("discrete14: cdf is about 0.1 at P10 = 2", abs(interp_at(out, 0, 6.5, 2.0) - 0.1) < 0.02)

out = OUT["discrete9 both open"]
check("discrete9: both outside probabilities are at least 2%", out[0] >= 0.02 and 1 - out[-1] >= 0.02)

# Declared values land near their levels where the standardizer does not cap a bin.
# Shift budget: the standardizer moves F by at most 0.011 * F + 0.01, so 0.03 for 201 points;
# coarse grids add the error of reading a curve between two grid points (0.06).
for name, tol in [("synthetic both open 201", 0.03), ("synthetic upper closed 201", 0.03),
                  ("synthetic both closed 201", 0.03), ("discrete14 lower closed, P10 > lower", 0.06)]:
    vals, lo, hi, ol, oh, n = CASES[name]
    out = OUT[name]
    errs = [abs(interp_at(out, lo, hi, v) - p) for p, v in zip(cr.LEVELS, vals)
            if lo < v < hi and p not in (0.1, 0.9)]
    check(f"[{name}] P20..P80 values sit near their levels (max error %.3f <= %.2f)"
          % (max(errs), tol), max(errs) <= tol)

# ---------------------------------------------------------------- 3. raw curve against the reference
def forward(raw, ol, oh):
    """The standardizer's affine map (valid while no bin is capped)."""
    n = len(raw)
    k = 0.988 if (ol and oh) else 0.989 if (ol or oh) else 0.99
    c = 0.001 if ol else 0.0
    return [k * v + 0.01 * i / (n - 1) + c for i, v in enumerate(raw)]


UNCAPPED = ["discrete10 (-0.5..8.5) P10 = lower", "discrete14 lower closed, P10 > lower",
            "discrete9 both open", "synthetic both open 201",
            "synthetic both open, spilling over the bounds", "synthetic both closed 201"]
for name in UNCAPPED:
    vals, lo, hi, ol, oh, n = CASES[name]
    out = OUT[name]
    ref = reference_pre(vals, lo, hi, ol, oh, n)
    # Comparable only where the standardizer's cap (0.95 * 0.2 * 200 / (n - 1)) is not reached.
    uncapped = np.diff(forward(ref, ol, oh)).max() < pmf_cap(n) * 0.95
    check(f"[{name}] test input is below the standardizer's cap", uncapped)
    back = unstandardize(out, ol, oh)
    err = max(abs(a - b) for a, b in zip(back, ref))
    check(f"[{name}] raw curve (steps 3-7) matches the reference, max error {err:.2e}", err < 1e-6)

# P10 = lower: before the cdf[0] = 0 reset, the curve holds 0.1 at the lower bound.
vals, lo, hi, ol, oh, n = EX_DISC10
back = unstandardize(OUT["discrete10 (-0.5..8.5) P10 = lower"], ol, oh)
check("discrete10: the first bin carries the 10% at the bound (raw F(grid1) is the reference's)",
      abs(back[1] - reference_pre(vals, lo, hi, ol, oh, n)[1]) < 1e-6)

# ---------------------------------------------------------------- 4. mirror
MIRROR_CASES = ["numeric201 lower closed, P10 = lower", "discrete10 (-0.5..8.5) P10 = lower",
                "discrete14 lower closed, P10 > lower", "discrete9 both open",
                "synthetic both open 201", "synthetic both open, spilling over the bounds",
                "synthetic upper closed 201", "synthetic both closed 201"]
for name in MIRROR_CASES:
    case = CASES[name]
    m = mirror(case)
    out_m = build(*m)
    flipped = [1 - v for v in reversed(OUT[name])]
    err = max(abs(a - b) for a, b in zip(out_m, flipped))
    check(f"[{name}] mirrored input gives the mirrored curve (max diff {err:.1e} <= 1e-4)", err <= 1e-4)
    check(f"[{name}] mirrored curve is valid", valid(out_m, m[5], m[3], m[4]))
# A direct upper-closed example must equal the mirror of the lower-closed one.
check("upper closed (synthetic) is a mirror of a lower closed question",
      max(abs(a - b) for a, b in zip(OUT["synthetic upper closed 201"],
                                     [1 - v for v in reversed(build(*mirror(SYN_UPPER_CLOSED)))])) <= 1e-4)

# ---------------------------------------------------------------- 5. lower closed / upper open edge cases
# P90 == upper: nothing is shrunk, the upper outside probability stays at about 10%.
case = ([1, 3, 6, 10, 15, 20], 0, 20, False, True, 201)
out = build(*case)
check("P90 = upper: valid", valid(out, 201, False, True))
check("P90 = upper: outside stays near 10% (>= 0.09)", 1 - out[-1] >= 0.09)
# P90 > upper (the question is open above): outside is more than 10%.
case = ([1, 3, 6, 10, 15, 25], 0, 20, False, True, 201)
out = build(*case)
check("P90 > upper: valid", valid(out, 201, False, True))
check("P90 > upper: outside is above 10%", 1 - out[-1] > 0.10)
# P90 < upper: shrunk so that the outside is at least 2% and below 10%.
case = ([1, 3, 6, 10, 15, 18], 0, 40, False, True, 201)
out = build(*case)
check("P90 < upper: outside between 2% and 10%", 0.02 - 1e-9 <= 1 - out[-1] < 0.10)
check("P90 < upper: points up to P90 are not shrunk (value at P90 is near 0.9)",
      abs(interp_at(out, 0, 40, 18) - 0.9) < 0.03)
# Mirror of the three above.
for case in [([1, 3, 6, 10, 15, 20], 0, 20, False, True, 201),
             ([1, 3, 6, 10, 15, 25], 0, 20, False, True, 201),
             ([1, 3, 6, 10, 15, 18], 0, 40, False, True, 201)]:
    a = build(*case)
    b = build(*mirror(case))
    check("mirror of P90 case %s" % (case[0],),
          max(abs(x - (1 - y)) for x, y in zip(b, reversed(a))) <= 1e-4 and valid(b, 201, True, False))

# P10 slightly below the closed lower bound (within 1e-6 * width) is snapped to the bound.
w = 40.0
out = build([-0.5e-6 * w, 0.1, 1.3, 4.0, 9.8, 15.5], 0, 40, False, True, 201)
check("P10 0.5e-6*width below a closed lower bound is accepted", valid(out, 201, False, True))
check("... and gives the same curve as P10 = lower", max(abs(a - b) for a, b in zip(
    out, build([0, 0.1, 1.3, 4.0, 9.8, 15.5], 0, 40, False, True, 201))) < 1e-9)
check("P10 more than 1e-6*width below a closed lower bound is not supported",
      raises(cr.CurveNotSupported, build, [-2e-6 * w, 0.1, 1.3, 4.0, 9.8, 15.5], 0, 40, False, True, 201))
check("F(upper) below 5% is not supported (everything far above the range)",
      raises(cr.CurveNotSupported, build, [100, 110, 120, 130, 140, 150], 0, 1, False, True, 201))

# ---------------------------------------------------------------- 6. both sides closed
case = ([10, 20, 40, 60, 100, 100], 0, 100, False, False, 201)  # P80 = P90 = upper
out = build(*case)
check("both closed, P80 = P90 = upper: valid", valid(out, 201, False, False))
check("both closed, P80 = P90 = upper: ends are exactly 0 and 1", abs(out[0]) < 1e-12 and abs(out[-1] - 1) < 1e-12)
case = ([0, 0, 40, 60, 100, 100], 0, 100, False, False, 201)  # P10 = P20 = lower, P80 = P90 = upper
out = build(*case)
check("both closed, P10 = P20 = lower and P80 = P90 = upper: valid", valid(out, 201, False, False))
check("both closed, P10 < lower is not supported",
      raises(cr.CurveNotSupported, build, [-1, 20, 40, 60, 80, 90], 0, 100, False, False, 201))
check("both closed, P90 > upper is not supported",
      raises(cr.CurveNotSupported, build, [10, 20, 40, 60, 80, 101], 0, 100, False, False, 201))
a = build([10, 20, 40, 60, 100, 100], 0, 100, False, False, 201)
b = build(*mirror(([10, 20, 40, 60, 100, 100], 0, 100, False, False, 201)))
check("both closed (P80 = P90 = upper): mirror gives a valid curve of similar shape",
      valid(b, 201, False, False) and max(abs(x - (1 - y)) for x, y in zip(b, reversed(a))) <= 0.02)

# ---------------------------------------------------------------- 7. both open
# Mass beyond a bound is at least 2% even when the raw tail is tiny.
out = OUT["synthetic both open 201"]
check("both open: outside on each side is >= 2% for a wide range", out[0] >= 0.02 and 1 - out[-1] >= 0.02)
out = OUT["synthetic both open, spilling over the bounds"]
check("both open: when F(lower) > 2% the lower outside is larger than 10% (percentiles inside the range)",
      out[0] > 0.10 and 1 - out[-1] > 0.10)
# 1 - L - H < 0.05: nearly all mass is outside the question range.
check("both open: all mass outside the range is not supported (1 - L - H < 0.05)",
      raises(cr.CurveNotSupported, build, [-200, -190, -180, -170, -160, -150], 0, 1, True, True, 201))

# ---------------------------------------------------------------- 8. three equal values and inputs near each other
case = ([1, 5, 5, 5, 9, 12], 0, 20, True, True, 201)
out = build(*case)
check("three equal values: valid", valid(out, 201, True, True))
check("three equal values: strictly increasing curve", all(b > a for a, b in zip(out, out[1:])))
out = build([0, 0, 40, 60, 100, 100], 0, 100, False, False, 201)
check("tied values at both ends: valid", valid(out, 201, False, False))

# ---------------------------------------------------------------- 9. scale invariance, date digits
base = ([20, 28, 41, 55, 69, 80], 0, 100, True, True, 201)
ref_out = build(*base)
for factor, shift, label in [(1e-6, 0.0, "scaled by 1e-6"), (1e6, 0.0, "scaled by 1e6"),
                             (1.0, 1.7e9, "shifted by 1.7e9 (timestamp magnitude)")]:
    vals, lo, hi, ol, oh, n = base
    moved = build([v * factor + shift for v in vals], lo * factor + shift, hi * factor + shift, ol, oh, n)
    err = max(abs(a - b) for a, b in zip(moved, ref_out))
    check(f"curve is unchanged when the question is {label} (max diff {err:.1e} <= 1e-6)", err <= 1e-6)

lo_ts = datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp()
hi_ts = datetime(2027, 1, 1, tzinfo=timezone.utc).timestamp()
days = [60, 100, 170, 230, 290, 330]
ts_vals = [lo_ts + d * 86400 for d in days]
out = build(ts_vals, lo_ts, hi_ts, True, True, 201)
check("date question (timestamps ~1.8e9, 201 points): valid", valid(out, 201, True, True))
unit = build([d * 86400 for d in days], 0, hi_ts - lo_ts, True, True, 201)
check("date question equals the same question measured from its lower bound",
      max(abs(a - b) for a, b in zip(out, unit)) <= 1e-6)
out = build([lo_ts + 5, lo_ts + 40 * 86400, lo_ts + 90 * 86400, lo_ts + 150 * 86400,
             lo_ts + 220 * 86400, lo_ts + 300 * 86400], lo_ts, hi_ts, False, True, 201)
check("date question with closed lower bound: valid", valid(out, 201, False, True))

# ---------------------------------------------------------------- 10. unsupported inputs raise CurveNotSupported
V = [20, 28, 41, 55, 69, 80]


def call(vals=V, levels=cr.LEVELS, lo=0, hi=100, ol=True, oh=True, n=201, zero_point=None):
    return build(vals, lo, hi, ol, oh, n, levels=levels, zero_point=zero_point)


check("accepts the normal call", valid(call(), 201, True, True))
check("levels other than LEVELS: P95 instead of P90",
      raises(cr.CurveNotSupported, call, levels=(0.1, 0.2, 0.4, 0.6, 0.8, 0.95)))
check("levels: five levels only",
      raises(cr.CurveNotSupported, cr.build_curve, [(p, v) for p, v in zip(cr.LEVELS[:5], V[:5])],
             lower_bound=0, upper_bound=100, open_lower_bound=True, open_upper_bound=True,
             zero_point=None, cdf_size=201))
check("levels: seven levels",
      raises(cr.CurveNotSupported, cr.build_curve,
             [(p, v) for p, v in zip(cr.LEVELS + (0.95,), V + [90])],
             lower_bound=0, upper_bound=100, open_lower_bound=True, open_upper_bound=True,
             zero_point=None, cdf_size=201))
check("levels: off by 1e-8 is not accepted",
      raises(cr.CurveNotSupported, call, levels=(0.1 + 1e-8, 0.2, 0.4, 0.6, 0.8, 0.9)))
check("levels: off by 5e-10 is accepted",
      valid(call(levels=(0.1 + 5e-10, 0.2, 0.4, 0.6, 0.8, 0.9 - 5e-10)), 201, True, True))
check("log scale (zero_point given)", raises(cr.CurveNotSupported, call, zero_point=-5.0))
check("NaN value", raises(cr.CurveNotSupported, call, vals=[20, 28, float("nan"), 55, 69, 80]))
check("infinite value", raises(cr.CurveNotSupported, call, vals=[20, 28, 41, 55, 69, float("inf")]))
check("negative infinite value", raises(cr.CurveNotSupported, call, vals=[float("-inf"), 28, 41, 55, 69, 80]))
check("decreasing values", raises(cr.CurveNotSupported, call, vals=[20, 28, 41, 40, 69, 80]))
check("values in swapped order (not repaired)", raises(cr.CurveNotSupported, call, vals=[28, 20, 41, 55, 69, 80]))
check("lower above upper", raises(cr.CurveNotSupported, call, lo=100, hi=0))
check("cdf_size 2", raises(cr.CurveNotSupported, call, n=2))
check("cdf_size 1", raises(cr.CurveNotSupported, call, n=1))
check("cdf_size 0", raises(cr.CurveNotSupported, call, n=0))
check("cdf_size negative", raises(cr.CurveNotSupported, call, n=-4))
check("closed lower, P10 below the bound",
      raises(cr.CurveNotSupported, call, vals=[-5, 28, 41, 55, 69, 80], ol=False))
check("closed upper, P90 above the bound",
      raises(cr.CurveNotSupported, call, vals=[20, 28, 41, 55, 69, 105], oh=False))

# ---------------------------------------------------------------- 11. step 9: the library standardizer, once, no re-aggregation
calls = []
orig_std = NumericDistribution._standardize_cdf
orig_get = NumericDistribution.get_cdf


def spy_std(self, cdf):
    calls.append({"type": type(cdf), "n_in": len(cdf), "first": cdf[0], "last": cdf[-1],
                  "open_lower": self.open_lower_bound, "open_upper": self.open_upper_bound,
                  "cdf_size": self.cdf_size, "id": id(cdf)})
    res = orig_std(self, cdf)
    calls[-1]["result"] = list(res)
    return res


def boom_get(self, *a, **k):
    raise AssertionError("get_cdf must not be called by build_curve")


NumericDistribution._standardize_cdf = spy_std
NumericDistribution.get_cdf = boom_get
try:
    for name in ["numeric201 lower closed, P10 = lower", "discrete9 both open",
                 "synthetic upper closed 201", "synthetic both closed 201"]:
        vals, lo, hi, ol, oh, n = CASES[name]
        calls.clear()
        out = build(*CASES[name])
        check(f"[{name}] standardizer is applied exactly once", len(calls) == 1)
        if len(calls) == 1:
            c = calls[0]
            check(f"[{name}] standardizer gets a list of cdf_size values", c["type"] is list and c["n_in"] == n)
            check(f"[{name}] standardizer instance has the question's open flags and cdf_size",
                  (c["open_lower"], c["open_upper"], c["cdf_size"]) == (ol, oh, n))
            check(f"[{name}] output is exactly the standardizer's result (nothing done afterwards)",
                  out == c["result"])
            if not ol:
                check(f"[{name}] closed lower end enters the standardizer as 0", c["first"] == 0)
            if not oh:
                check(f"[{name}] closed upper end enters the standardizer as 1", c["last"] == 1)
finally:
    NumericDistribution._standardize_cdf = orig_std
    NumericDistribution.get_cdf = orig_get

print("\nfailures:", failures)
sys.exit(1 if failures else 0)
