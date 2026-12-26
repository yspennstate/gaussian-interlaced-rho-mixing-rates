# Interlaced rho^*-mixing rates for stationary Gaussian sequences with nonpositive covariances

Zenodo: [doi:10.5281/zenodo.25017422](https://doi.org/10.5281/zenodo.25017422) (all versions).

Yitzchak Shmalo

Let X be a stationary Gaussian sequence whose covariances γ(k) are nonpositive for k ≥ 1. Write a_k = −γ(k), A(r) = Σ_{k≥r} a_k and V(r) = Σ_{k≤r} k² a_k, and let c ≥ 0 be the value at 0 of the spectral density, which is continuous. We prove that the interlaced maximal correlation coefficient satisfies ρ*(n) ≥ 2^{−15} sup_{r≥64n} r²A(r)/(cr² + V(r) + r²A(r)) for every n, that ρ*(n) ≤ 2A(n)/c if c > 0, and that ρ*(n) ≤ C sup_{r≥n} r²A(r)/V(r) if c = 0 and r²A(r)/V(r) → 0, with C depending on the sequence (a_k). Consequently X is ρ*-mixing if and only if c > 0, or c = 0 and V(2r)/V(r) → 1; the latter says that the symmetric law with masses proportional to a_k at ±k lies in the domain of attraction of the normal law. The qualitative criterion is a special case of a recent criterion of Zhao for Bradley's Question 9. The bounds give ρ*(n) ≍ 1/log n for a_k = k^{−3}, whose spectral density behaves like θ² log(1/|θ|) at 0, and ρ*(n) ≍ n^{2−α} for a_k = k^{−1−α}, α > 2. The upper and lower bounds differ by the dilation n ↦ 64n. This does not affect polynomial or logarithmic rates, but for some lacunary weights the two bounds are not comparable. The proofs use a random coloring of tapered blocks and a weighted discrete Hardy inequality.

`main.tex` and [`main.pdf`](main.pdf) are the paper. The scripts in `code/` (`block_correlations.py`, `density_expansion.py`) use only the Python standard library and produce the files in `data/`; each remark in the paper that quotes a number names the script behind it.
