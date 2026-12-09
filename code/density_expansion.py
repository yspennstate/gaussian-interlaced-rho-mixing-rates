"""Check of f(theta) = theta^2 (log(1/theta) + 3/2) + theta^4/144 + O(theta^6)
for f(theta) = 2 sum_{k>=1} (1 - cos k theta) / k^3   (the density for a_k = k^(-3), c = 0).

Pure Python 3 (standard library only).

Direct summation.  f is summed directly up to K(theta) using 1 - cos x = 2 sin^2(x/2)
(no cancellation); the tail is 2 sum_{k>K} k^(-3) (Euler-Maclaurin) minus
2 sum_{k>K} cos(k theta)/k^3.  The latter has modulus at most 2/(K^3 sin(theta/2))
by summation by parts and is neglected.  Since the printed remainder is divided
by theta^4, K(theta) is chosen so that the neglected error of the normalized
remainder, 2/(K^3 sin(theta/2) theta^4), is below 1e-10; this bound is printed.

Exact series.  From -log(2 sin(t/2)) = -log t + sum_{n>=1} zeta(2n) t^(2n)/(n (2 pi)^(2n))
and f(theta) = 2 int_0^theta (theta - t)(-log(2 sin(t/2))) dt one gets, for 0 < theta <= pi,
  (f - theta^2 (log(1/theta) + 3/2)) / theta^4
      = 2 sum_{n>=1} zeta(2n) theta^(2n-2) / (n (2 pi)^(2n) (2n+1)(2n+2))
      = 1/144 + theta^2/43200 + ...,
where zeta(2n)/(2 pi)^(2n) = (-1)^(n+1) B_(2n) / (2 (2n)!) is rational.  The series is
summed with exact rational coefficients (40 terms; the omitted terms are below 1e-60
for theta <= 1/2).

Printed: theta, f(theta) (direct), the normalized remainder (direct), the normalized
remainder (exact series), and the bound on the neglected part of the direct value.
The limit as theta -> 0 is 1/144 = 0.0069444...
Output: data/density_expansion.txt (written to stdout).
"""
import math
from fractions import Fraction


def f_direct(theta, K):
    s = math.fsum(4.0 * math.sin(0.5 * k * theta) ** 2 / k ** 3 for k in range(1, K + 1))
    tail = 2.0 * (1.0 / (2 * K ** 2) - 0.5 / K ** 3 + 0.25 / K ** 4)  # 2 sum_{k>K} k^-3
    return s + tail


def bernoulli(N):
    B = [Fraction(0)] * (N + 1)
    B[0] = Fraction(1)
    for m in range(1, N + 1):
        B[m] = -sum(math.comb(m + 1, k) * B[k] for k in range(m)) / (m + 1)
    return B


def remainder_series(theta, terms=40):
    B = bernoulli(2 * terms)
    th = Fraction(theta)
    total = Fraction(0)
    for n in range(1, terms + 1):
        z = (-1) ** (n + 1) * B[2 * n] / (2 * math.factorial(2 * n))  # zeta(2n)/(2 pi)^(2n)
        total += 2 * z * th ** (2 * n - 2) / (n * (2 * n + 1) * (2 * n + 2))
    return float(total)


def choose_K(theta, tol=1e-10):
    K = (2.0 / (tol * math.sin(theta / 2) * theta ** 4)) ** (1.0 / 3.0)
    return max(10 ** 6, int(math.ceil(K)))


if __name__ == '__main__':
    print('# theta   f(theta)   R_direct   R_series   bound   '
          '[R = (f - theta^2 (log(1/theta) + 3/2)) / theta^4; limit 1/144 = %.10f]' % (1 / 144))
    for j in range(1, 8):
        th = 2.0 ** (-j)
        K = choose_K(th)
        val = f_direct(th, K)
        rem = (val - th * th * (math.log(1 / th) + 1.5)) / th ** 4
        bound = 2.0 / (K ** 3 * math.sin(th / 2) * th ** 4)
        print(f'2^-{j:<2d} {val:.15e} {rem:.10f} {remainder_series(th):.10f} {bound:.1e}')
