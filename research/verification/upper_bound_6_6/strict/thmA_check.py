"""Rigorous interval check of the numerical inequality in Theorem A (non-attainment).
x0 = unique root of tan x = x in (pi, 3pi/2); lambda = -sin(x0)/x0 = 1/sqrt(1+x0^2).
m* = 1/(2(1+lambda)), p = sqrt(2 m* lambda) = sqrt(lambda/(1+lambda)).
Need:  p  >  Bathtub := (2 m*/(p x0)) * sin( x0 * p (1-p) / (2 m*) ),
and  x0 * p(1-p)/(2 m*) <= pi/2  (so the single-arc bathtub formula applies, L <= T/2).
All quantities in mpmath interval arithmetic (outward rounding)."""
from mpmath import iv, mp
iv.dps = 40
# enclose x0: F(x) = sin x - x cos x changes sign (F = cos x (tan x - x), cos<0 on (pi,3pi/2))
lo, hi = iv.mpf('4.4934094579090641'), iv.mpf('4.4934094579090642')
F = lambda x: iv.sin(x) - x * iv.cos(x)
Flo, Fhi = F(lo), F(hi)
print('F(lo)=', Flo, ' F(hi)=', Fhi)
assert (Flo.b < 0 and Fhi.a > 0) or (Flo.a > 0 and Fhi.b < 0), 'no certified sign change'
x0 = iv.mpf([lo.a, hi.b])
lam = 1 / iv.sqrt(1 + x0**2)          # = -cos x0 = -sin x0 / x0 at the root
lam2 = -iv.sin(x0) / x0               # consistency (wider)
mstar = 1 / (2 * (1 + lam))
p = iv.sqrt(lam / (1 + lam))
arg = x0 * p * (1 - p) / (2 * mstar)
bath = (2 * mstar / (p * x0)) * iv.sin(arg)
print('x0     in', x0)
print('lambda in', lam, '  (-sin x0/x0 in', lam2, ')')
print('m*     in', mstar)
print('p      in', p)
print('arg    in', arg, ' pi/2 =', iv.pi / 2)
print('bath   in', bath)
print('p-bath in', p - bath)
assert arg.b < (iv.pi / 2).a
assert (p - bath).a > 0
# also: mass/height ratio L = p(1-p)/m* <= 1 (fits in an interval of length 1)
L = p * (1 - p) / mstar
print('L = p(1-p)/m* in', L, ' period T = 2pi/x0 in', 2 * iv.pi / x0)
assert L.b < 1
# two-atom exclusion uses d = 2pi/x0 > 1 (so d-1 > 0) and 2-ell >= d needed
print('d - 1 in', 2 * iv.pi / x0 - 1)
print('CERTIFIED: p - bathtub >', mp.nstr((p - bath).a, 8))
