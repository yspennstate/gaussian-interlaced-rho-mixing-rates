"""Correlations of alternating tapered blocks for a_k = k^(-1-alpha), c = 0.

Pure Python 3 (no third-party packages).  For each block length r and each
alpha in {1, 2, 3} the script builds the test vectors
    u = (h, 0, h, 0, ..., h, 0),   v = (0, h, 0, h, ..., 0, h)
(8 copies each, 16 blocks of length r), with the profile
    h_j = min(1, max(0, 8 d_j / r - 1)),  d_j = min(j, r - 1 - j),
and prints
    corr = B(u, v) / sqrt(Q(u) Q(v)),
where Q(u) = sum_k a_k sum_i (u_{i+k} - u_i)^2 is the variance of
sum_i u_i X_i when c = 0, and B(u, v) = sum_{i,j} a_{|i-j|} u_i v_j is minus
the covariance.  The supports of u and v are at distance r/4 + 3, so corr is a
lower bound for rho*(r/4 + 3).

Q(u) and B(u, v) are computed without cancellation: the difference sums
D(k) = sum_i (u_{i+k} - u_i)^2 and the cross sums sum_i u_i (v_{i+k} + v_{i-k})
are summed directly for k <= K0 = 1000 (all terms are exact binary fractions,
summed with math.fsum) and obtained from an FFT for k > K0.
For r = 16 everything is also recomputed from the dense covariance matrix.
Output: data/block_correlations.txt (written to stdout).
"""
import cmath
import math
import sys


def fft(a, invert=False):
    n = len(a)
    a = list(a)
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j |= bit
        if i < j:
            a[i], a[j] = a[j], a[i]
    length = 2
    while length <= n:
        ang = (2 * math.pi / length) * (1 if invert else -1)
        half = length // 2
        ws = [cmath.exp(1j * ang * k) for k in range(half)]
        for i in range(0, n, length):
            for k in range(half):
                x = a[i + k]
                y = a[i + k + half] * ws[k]
                a[i + k] = x + y
                a[i + k + half] = x - y
        length <<= 1
    if invert:
        a = [x / n for x in a]
    return a


def zeta_tail(s, L):
    """sum_{k >= L} k^(-s) by Euler-Maclaurin (L large)."""
    return (L ** (1 - s) / (s - 1) + 0.5 * L ** (-s) + s * L ** (-s - 1) / 12.0
            - s * (s + 1) * (s + 2) * L ** (-s - 3) / 720.0)


def profile(r):
    h = []
    for j in range(r):
        d = min(j, r - 1 - j)
        h.append(min(1.0, max(0.0, 8.0 * d / r - 1.0)))
    return h


def vectors(r, copies=8):
    h = profile(r)
    z = [0.0] * r
    return (h + z) * copies, (z + h) * copies


def separation(u, v):
    su = [i for i, x in enumerate(u) if x != 0]
    sv = [i for i, x in enumerate(v) if x != 0]
    best = None
    j = 0
    for i in su:
        # sv sorted; distance to nearest element
        while j + 1 < len(sv) and sv[j + 1] <= i:
            j += 1
        for t in (j, j + 1):
            if 0 <= t < len(sv):
                d = abs(sv[t] - i)
                best = d if best is None else min(best, d)
    return best


def compute(r, alphas, K0=1000):
    u, v = vectors(r)
    L = len(u)
    N = 1
    while N < 2 * L:
        N <<= 1
    U = fft([complex(x) for x in u] + [0j] * (N - L))
    V = fft([complex(x) for x in v] + [0j] * (N - L))
    # autocorrelation R(k) = sum_i u_i u_{i+k}; cross C(k) = sum_i u_i v_{i+k}
    R = [z.real for z in fft([abs(x) ** 2 for x in U], invert=True)]
    C = [z.real for z in fft([U[i].conjugate() * V[i] for i in range(N)], invert=True)]
    R0 = math.fsum(x * x for x in u)
    K0 = min(K0, L - 1)
    D = [0.0] * L
    for k in range(1, K0 + 1):
        # sum over all i in Z of (u_{i+k} - u_i)^2 with zero padding
        s = [u[i] * u[i] for i in range(min(k, L))]
        s += [(u[i] - u[i - k]) ** 2 for i in range(k, L)]
        s += [u[i] * u[i] for i in range(max(0, L - k), L)]
        D[k] = math.fsum(s)
    fft_vs_direct = max(abs(2 * (R0 - R[k]) - D[k]) / D[k] for k in range(K0 // 2, K0 + 1))
    for k in range(K0 + 1, L):
        D[k] = 2.0 * (R0 - R[k])
    # cross sums C(k) + C(-k) = sum_i u_i (v_{i+k} + v_{i-k}); direct (exact) for k <= K0,
    # since the FFT leaves round-off noise where the true value is 0 and a_k is large
    X = [0.0] * L
    for k in range(1, K0 + 1):
        X[k] = math.fsum([u[i] * v[i + k] for i in range(L - k) if u[i] != 0.0]
                         + [u[i] * v[i - k] for i in range(k, L) if u[i] != 0.0])
    for k in range(K0 + 1, L):
        X[k] = C[k] + C[(N - k) % N]
    out = []
    for alpha in alphas:
        s = 1.0 + alpha
        a = [0.0] + [k ** (-s) for k in range(1, L)]
        Q = math.fsum(a[k] * D[k] for k in range(1, L)) + 2.0 * R0 * zeta_tail(s, L)
        B = math.fsum(a[k] * X[k] for k in range(1, L))
        out.append((alpha, B / Q))  # Q(v) = Q(u) by translation invariance
    return out, separation(u, v), fft_vs_direct, (u, v)


def dense_check(r, alpha):
    u, v = vectors(r)
    L = len(u)
    s = 1.0 + alpha
    zeta = {2.0: math.pi ** 2 / 6, 3.0: 1.2020569031595942, 4.0: math.pi ** 4 / 90}[s]
    def gam(m):
        return 2 * zeta if m == 0 else -abs(m) ** (-s)
    def form(x, y):
        return math.fsum(gam(i - j) * x[i] * y[j] for i in range(L) for j in range(L)
                         if x[i] != 0 and y[j] != 0)
    return -form(u, v) / math.sqrt(form(u, u) * form(v, v))


if __name__ == '__main__':
    rs = [int(x) for x in sys.argv[1:]] or [16, 64, 256, 1024, 4096]
    print('# alternating tapered blocks, 16 blocks of length r, a_k = k^(-1-alpha), c = 0')
    print('# columns: r  separation  alpha  corr  scaled  (scaled = corr, corr*log r, corr*r for alpha = 1, 2, 3)')
    for r in rs:
        res, sep, rel, _ = compute(r, [1.0, 2.0, 3.0])
        for alpha, corr in res:
            scale = {1.0: 1.0, 2.0: math.log(r), 3.0: float(r)}[alpha]
            print(f'{r:5d} {sep:5d} {int(alpha)} {corr:.9g} {corr * scale:.6f}')
        print(f'#   r={r}: max relative FFT/direct discrepancy of D(k) on the overlap range: {rel:.2e}')
        if r == 16:
            for alpha, corr in res:
                print(f'#   r=16 dense-matrix check alpha={int(alpha)}: {dense_check(16, alpha):.12g} vs {corr:.12g}')
