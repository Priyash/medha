"""Exact-rational certificate for the (sharpened) Barnard-Steinerberger bound.

Theorem-2 argument: for f >= 0 with g = f * f~ >= m on [-1,1], for EVERY real x>0
    ||f||_1^2 = int g >= 2m (1 - sin(x)/x),
hence C_6.6 <= 1 / (2 (1 - sin(x)/x)) for every x with sin(x) < 0.
We take one rational x and bound sin(x) from above with exact Fraction arithmetic
(Taylor series, alternating tail bounded by the first omitted term, valid because the
term magnitudes decrease monotonically from k = 2 on since x^2 < 42).
No floating point enters the bound.
"""
from fractions import Fraction as F
from math import factorial

x = F(4493409458, 10**9)          # ~ first positive root of tan x = x
assert x * x < 42
n_terms = 60
S = sum(F((-1) ** k) * x ** (2 * k + 1) / factorial(2 * k + 1) for k in range(n_terms))
tail = x ** (2 * n_terms + 1) / factorial(2 * n_terms + 1)   # |remainder| <= first omitted term
sin_upper = S + tail
sin_lower = S - tail
assert sin_upper < 0
sinc_upper = sin_upper / x          # x > 0
lam_lower = -sinc_upper             # lambda := -inf sin(y)/y >= lam_lower
bound = 1 / (2 * (1 - sinc_upper))  # exact rational upper bound on C_6.6

def dec_up(q, digits):
    s = 10 ** digits
    return F(-((-q.numerator * s) // q.denominator), s)

def dec_down(q, digits):
    s = 10 ** digits
    return F((q.numerator * s) // q.denominator, s)

B12 = dec_up(bound, 12)
assert B12 >= bound
print('x =', x)
print('tail bound on Taylor remainder <', float(tail))
print('lambda >=', float(dec_down(lam_lower, 15)))
print('C_6.6 <= 1/(2(1+lambda)) <= %s  (exact rational, rounded up to 12 d.p.)' % (B12.numerator / B12.denominator))
print('exact decimal string: 0.' + str(B12.numerator * 10**12 // B12.denominator).zfill(12))
LB = F(410110445539, 10**12)
print('gap to certified lower bound 0.410110445539:', float(B12 - LB))
