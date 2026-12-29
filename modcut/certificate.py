"""Rigorous certificate for the constants of the clipped rounding rule.

Reproduces the intervals of the lemma "Certifying the Constant", the error of outward
rotation in the comparison table, and the numerical constants used in Appendices A
and C. Only rational arithmetic from the Python standard
library is used, so there is no floating-point rounding anywhere.

Run with:  python -m modcut.certificate
"""
from fractions import Fraction as Q
from math import factorial, isqrt

TAU = Q(109, 400)                 # threshold of the clipped rule
N = 151                           # degree of the truncated Hermite series
Z = Q("0.80364540939399")         # evaluation point for A
B_POINT = Q("0.62525090710166")   # evaluation point for B
LAMBDA = Q("0.9762177")          # correlation factor of outward rotation
Z_ROTATION = Q("0.802516112069")   # evaluation points for outward rotation
B_ROTATION = Q("0.628277691286")


class Interval:
    """Closed interval with rational endpoints."""

    def __init__(self, lo, hi=None):
        self.lo, self.hi = Q(lo), Q(lo if hi is None else hi)
        assert self.lo <= self.hi

    @staticmethod
    def of(x):
        return x if isinstance(x, Interval) else Interval(x)

    def __add__(self, other):
        other = Interval.of(other)
        return Interval(self.lo + other.lo, self.hi + other.hi)

    def __neg__(self):
        return Interval(-self.hi, -self.lo)

    def __sub__(self, other):
        return self + (-Interval.of(other))

    def __rsub__(self, other):
        return Interval.of(other) - self

    def __mul__(self, other):
        other = Interval.of(other)
        ends = [a * b for a in (self.lo, self.hi) for b in (other.lo, other.hi)]
        return Interval(min(ends), max(ends))

    def __truediv__(self, other):
        other = Interval.of(other)
        assert other.lo > 0 or other.hi < 0
        return self * Interval(1 / other.hi, 1 / other.lo)

    def __rtruediv__(self, other):
        return Interval.of(other) / self

    def magnitude(self):
        """Upper bound on the absolute value."""
        return max(abs(self.lo), abs(self.hi))

    __radd__, __rmul__ = __add__, __mul__


def alternating(term, count):
    """Enclose an alternating series by its partial sums with count and count+1 terms."""
    s = sum(term(j) for j in range(count))
    t = s + term(count)
    return Interval(min(s, t), max(s, t))


def arctan_inverse(x):
    """Enclosure of arctan(1/x)."""
    return alternating(lambda j: Q((-1) ** j, (2 * j + 1) * x ** (2 * j + 1)), 54)


def sqrt_interval(x, digits=70):
    """Enclosure of the square root on a grid of spacing 10^-digits."""
    grid = 10 ** digits
    return Interval(Q(isqrt(x.lo * grid**2 // 1), grid), Q(isqrt(x.hi * grid**2 // 1) + 1, grid))


def constants():
    """Return enclosures of M and of the squared coefficients c_k^2 for odd k <= N."""
    e = TAU**2 / 2
    exp_e = alternating(lambda j: (-e) ** j / factorial(j), 31)
    integral = alternating(lambda j: (-e) ** j / (factorial(j) * (2 * j + 1)), 31)
    pi = 16 * arctan_inverse(5) - 4 * arctan_inverse(239)
    m = 1 + sqrt_interval(2 / pi) * ((integral - exp_e) / TAU - TAU * integral)
    hermite = [Q(1), TAU]
    for k in range(1, N):
        hermite.append(TAU * hermite[k] - k * hermite[k - 1])
    c2 = {1: 2 * integral * integral / pi}
    for k in range(3, N + 1, 2):
        c2[k] = 2 * exp_e * exp_e * hermite[k - 2] ** 2 / (pi * TAU**2 * factorial(k))
    return m, c2


def series(c2, t):
    """Truncated series P_N(t) and its derivative at a rational point t."""
    value = sum((c * t**k for k, c in c2.items()), Interval(0))
    slope = sum((c * (k * t ** (k - 1)) for k, c in c2.items()), Interval(0))
    return value, slope


def certify():
    """Return enclosures of A, B and ell, together with the truncated series."""
    m, c2 = constants()
    p, dp = series(c2, Z)
    g, dg = Z - p, 1 - dp
    a = Interval((g - m * Z ** (N + 2)).lo / 2, (g + dg.magnitude()).hi / 2)
    p, dp = series(c2, B_POINT)
    j = (m + p) / (1 + B_POINT)
    dj = (dp * (1 + B_POINT) - (m + p)) / (1 + B_POINT) ** 2
    b = Interval((m - j - m * B_POINT ** (N + 2) / (1 + B_POINT)).lo / 2, (m - j + dj.magnitude()).hi / 2)
    return a, b, (1 - m) / 2, c2


def coarsen(x, digits=70):
    """Round an interval outwards to a grid, which keeps the fractions short."""
    grid = 10**digits
    return Interval(Q(x.lo * grid // 1, grid), Q(-(-x.hi * grid // 1), grid))


def arctan_interval(x, halvings=6, count=40):
    """Enclosure of arctan on an interval of non-negative numbers, by halving the angle."""
    for _ in range(halvings):
        x = coarsen(x / (1 + sqrt_interval(1 + x * x)))

    def at(y):
        return alternating(lambda j: (-1) ** j * y ** (2 * j + 1) / (2 * j + 1), count)

    return coarsen(2**halvings * Interval(at(x.lo).lo, at(x.hi).hi))


def certify_outward_rotation():
    """Enclosures of A, B and ell for r(t) = 1 - arccos(LAMBDA t)/pi, so P(t) = 2 arcsin(LAMBDA t)/pi.

    P is an odd power series with non-negative coefficients and P(1) = M, so the tangent bounds
    of the lemma apply without truncation."""
    pi = coarsen(16 * arctan_inverse(5) - 4 * arctan_inverse(239))

    def kernel(t):
        x = LAMBDA * t
        root = sqrt_interval(Interval(1 - x * x))
        return 2 * arctan_interval(x / root) / pi, 2 * LAMBDA / (pi * root)

    m = kernel(Q(1))[0]
    p, dp = kernel(Z_ROTATION)
    a = Interval((Z_ROTATION - p).lo / 2, (Z_ROTATION - p + (1 - dp).magnitude()).hi / 2)
    p, dp = kernel(B_ROTATION)
    j = (m + p) / (1 + B_ROTATION)
    dj = (dp * (1 + B_ROTATION) - (m + p)) / (1 + B_ROTATION) ** 2
    return a, Interval((m - j).lo / 2, (m - j + dj.magnitude()).hi / 2), (1 - m) / 2


def outward(x, digits=15):
    """Decimal endpoints rounded outwards."""
    grid = 10**digits
    lo, hi = x.lo * grid // 1, -(-x.hi * grid // 1)
    return tuple(f"{'-' if v < 0 else ''}{abs(v) // grid}.{abs(v) % grid:0{digits}d}" for v in (lo, hi))


# Endpoints printed in the paper.
PAPER = {
    "A": ("0.114991014037355", "0.114991014037368"),
    "B": ("0.036183439650070", "0.036183439650071"),
    "ell": ("0.071940598125344", "0.071940598125345"),
    "A+B": ("0.151174453687426", "0.151174453687438"),
}


def main():
    a, b, ell, c2 = certify()
    ok = True

    def report(name, passed):
        nonlocal ok
        ok &= passed
        print(f"  [{'ok' if passed else 'FAILED'}] {name}")

    print("Constants at tau = 109/400")
    for name, x in {"A": a, "B": b, "ell": ell, "A+B": a + b}.items():
        lo, hi = outward(x)
        report(f"{lo} <= {name} <= {hi}", (lo, hi) == PAPER[name])

    print("Conditions used by the theorem")
    report("2(A - ell) > ell", (2 * (a - ell) - ell).lo > 0)
    report("A + B < 0.151174454", (a + b).hi < Q("0.151174454"))
    report("A + B + 2e-7 < 0.15118", (a + b).hi + Q(2, 10**7) < Q("0.15118"))

    print("Constants used in Appendix A")
    p, dp = series(c2, Q("0.96"))
    f_bound = (Q("0.96") - p).hi / 2
    report("2 ell - A < 0.28 (B + ell)", (2 * ell - a - Q("0.28") * (b + ell)).hi < 0)
    report("(t - P_151(t))/2 < 0.094319 at t = 0.96", f_bound < Q("0.094319"))
    report("(1 - P'_151(t))/2 < 0 at t = 0.96", (1 - dp).hi < 0)
    report("A - 0.094319 > 0.020", a.lo - Q("0.094319") > Q("0.020"))
    report("ell/2 < 0.036", ell.hi / 2 < Q("0.036"))
    report("1 - sqrt(0.07) - 1/4 > 0.485", (1 - Q(1, 4) - Q("0.485")) ** 2 > Q("0.07"))
    report("4e-8/0.485 < 0.0003^2", Q(4, 10**8) / Q("0.485") < Q("0.0003") ** 2)
    report("sqrt(0.93) - 0.0003 > 0.96", (Q("0.96") + Q("0.0003")) ** 2 < Q("0.93"))
    print("Constants used in Appendix C")
    p, _ = series(c2, Q(1, 2))
    p = p + Interval(0, (1 - 2 * ell).hi * Q(1, 2) ** (N + 2))  # tail of the series
    r_one, r_minus_half = 1 - ell, (1 - p) / 2
    raw = r_one - (r_one + 2 * r_minus_half) / 3 - ell / 12
    envelope = r_one - Q(1, 2) - b
    report("six disjoint edges: expected modularity 0.38751789", max(abs(raw.lo - Q("0.38751789")), abs(raw.hi - Q("0.38751789"))) < Q(1, 10**8))
    report("value without the diagonal term 0.39187596", max(abs(envelope.lo - Q("0.39187596")), abs(envelope.hi - Q("0.39187596"))) < Q(1, 10**8))
    report("their difference exceeds 0.004358", (envelope - raw).lo > Q("0.004358"))
    report("7 ell/6 > 0.0839", (Q(7, 6) * ell).lo > Q("0.0839"))

    print("Outward rotation with lambda = 0.9762177")
    a, b, ell = certify_outward_rotation()
    lo, hi = outward(a + b, 10)
    report(f"{lo} <= A+B <= {hi}, below 0.15174", (a + b).hi < Q("0.15174"))
    report("A rounds to 0.1147 and B to 0.0370", all(abs(e - v) < Q(1, 20000) for x, v in ((a, Q("0.1147")), (b, Q("0.0370"))) for e in (x.lo, x.hi)))
    report("2(A - ell) > ell", (2 * (a - ell) - ell).lo > 0)
    print("All checks passed." if ok else "Some checks FAILED.")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
