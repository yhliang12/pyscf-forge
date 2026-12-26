# Frozen-domain numerical nuclear gradients for `pyscf.pbc.lpno`

By freezing the local truncation decisions using `FrozenLocalSpec`, the central-difference MP2 nuclear gradients remain smooth down to $h = 10^{-4}$ Bohr on displaced periodic LiH and diamond Si, while the unfrozen domains diverge as $O(1/h)$ near a pair cutoff (reaching **417 mHa/Bohr** on 3x3x3 LiH and **7,902 mHa/Bohr** on 2x2x2 Si at $h = 10^{-4}$ Bohr). Even away from the pair cutoffs on 2x2x2 Si with a tiered pair screening (113 strong, 12 weak, 3 distant pairs), changes in the PNO count when the domains are unfrozen introduce a **0.0411 mHa/Bohr** jump at $h = 10^{-2}$ Bohr, while the frozen gradient drifts by **0.00014 mHa/Bohr**. Against the canonical KMP2 central-difference forces at $h = 10^{-3}$ Bohr, KPNOMP2 converges to below **0.055 mHa/Bohr** on 2x2x2 Si (0.22% of the total force) and **0.024 mHa/Bohr** on 3x3x3 LiH (0.83% of the total force, with the correlation solver running **12x faster** than KMP2).

![Frozen-domain numerical gradient benchmark](grad_showcase.png)

## Benchmark systems and pair regimes

All runs used displaced primitive cells with density-fitted KRHF (using the `weigend` auxiliary basis, `cell.precision = 1e-10`, `conv_tol = 1e-11`, and `conv_tol_grad = 1e-9`) and Pipek-Mezey localized orbitals (`make_lo_kpipek`) with 4 OpenMP/BLAS threads (PySCF 2.14.0, commit `c9ed11c`). On each crystal, central-difference forces were evaluated on the displaced atom (`atom_index = 1`) while caching the converged displaced KRHF objects across methods and truncation regimes at each step size; a direct run of `Gradients(mp).kernel(atmlst=[1])` on 2x2x2 LiH showed that the cached path matched to 0.0 Ha/Bohr on both the Hartree-Fock and correlation components. The pair tiers (`n_strong`, `n_weak`, `n_dist`) and OSV counts per localized orbital (`nosv`) were read directly from `mp.export_frozen_spec()`.

| System | Basis / pseudo | k-mesh | Displacement (A) | Tiered cutoffs ($T_{\mathrm{dist}}, T_{\mathrm{weak}}$) | Strong / Weak / Dist | OSVs per LO (`nosv`) |
| --- | --- | --- | --- | --- | --- | --- |
| LiH | `pobtzvp` / all-electron | 2x2x2 | (-0.10, 0.05, 0.08) | $1.4 \times 10^{-4}, 1.53 \times 10^{-3}$ | 4 / 3 / 1 | 57 |
| LiH | `pobtzvp` / all-electron | 3x3x3 | (-0.10, 0.05, 0.08) | $6.0 \times 10^{-5}, 2.0 \times 10^{-4}$ | 13 / 6 / 8 | 86 |
| Si | `gth-dzvp` / `gth-pade` | 2x2x2 | (0.08, -0.05, 0.04) | $5.0 \times 10^{-5}, 2.0 \times 10^{-4}$ | 113 / 12 / 3 | 80, 81, 79, 176 |

## Step-size stability for frozen vs unfrozen domains

Experiment A compares the behavior of `Gradients(mp)` with `frozen_domains=True` and `frozen_domains=False` across $h = 10^{-2}, 10^{-3}, 10^{-4}$ Bohr at $T_{\mathrm{PNO}} = 10^{-7}$, and measures the drift relative to an independent frozen-domain reference calculated at $h_{\mathrm{ref}} = 3 \times 10^{-4}$ Bohr. Two regimes were tested on each crystal: the tiered regime described above with fixed round cutoffs, and a near-cutoff boundary regime where the value of `thresh_distpair` is set equal to the reference dipole estimate of one off-diagonal pair such that the $+h$ and $-h$ displacements sit on opposite sides of the threshold for distant pairs. In the near-cutoff regime, the unfrozen gradients suffer a fixed energy discontinuity between the $+h$ and $-h$ displacements whenever a pair changes class, and dividing by $2h$ amplifies that error by a factor of 10 for each decade reduction in $h$. Frozen domains eliminate every discrete flip (`max_dS = max_dW = max_dD = max_dnosv = max_dnpno = 0`), which keeps the correlation force drift at or below $1.4 \times 10^{-4}$ mHa/Bohr at $h = 10^{-2}$ Bohr and around $10^{-6}$ to $10^{-5}$ mHa/Bohr at $h = 10^{-3}$ and $10^{-4}$ Bohr. On 2x2x2 Si in the untuned tiered regime (with 113 strong, 12 weak, 3 distant pairs), the unfrozen runs still triggered 16 PNO count changes at $h = 10^{-2}$ Bohr (0.0411 mHa/Bohr drift along $x$) and differed from the frozen forces by 0.0041 mHa/Bohr along $y$ and $z$ at $h = 10^{-3}$ Bohr even without any changes to strong, weak, distant, OSV, or PNO count (due to the LO Fock mask or PSV linear-dependency threshold changes that `FrozenLocalSpec` also locks).

| System | Regime | S / W / D | Step $h$ (Bohr) | Frozen drift (mHa/Bohr) | Unfrozen drift (mHa/Bohr) | Unfrozen flips ($\Delta S, \Delta W, \Delta D, \Delta n_{\mathrm{PNO}}$) |
| --- | --- | --- | --- | --- | --- | --- |
| LiH 2x2x2 | boundary | 4 / 3 / 1 | $10^{-2}$ | $2.39 \times 10^{-5}$ | 6.73 | 0, 1, 1, 0 |
| LiH 2x2x2 | boundary | 4 / 3 / 1 | $10^{-3}$ | $3.99 \times 10^{-7}$ | 67.3 | 0, 1, 1, 0 |
| LiH 2x2x2 | boundary | 4 / 3 / 1 | $10^{-4}$ | $1.12 \times 10^{-6}$ | 673 | 0, 1, 1, 0 |
| LiH 3x3x3 | boundary | 13 / 2 / 12 | $10^{-2}$ | $2.92 \times 10^{-5}$ | 4.17 | 0, 2, 2, 0 |
| LiH 3x3x3 | boundary | 13 / 2 / 12 | $10^{-3}$ | $1.87 \times 10^{-6}$ | 41.7 | 0, 2, 2, 0 |
| LiH 3x3x3 | boundary | 13 / 2 / 12 | $10^{-4}$ | $5.34 \times 10^{-6}$ | 417 | 0, 2, 2, 0 |
| Si 2x2x2 | tiered | 113 / 12 / 3 | $10^{-2}$ | $1.40 \times 10^{-4}$ | $4.11 \times 10^{-2}$ | 0, 0, 0, 16 |
| Si 2x2x2 | tiered | 113 / 12 / 3 | $10^{-3}$ | $4.19 \times 10^{-6}$ | $4.19 \times 10^{-6}$ | 0, 0, 0, 0 |
| Si 2x2x2 | tiered | 113 / 12 / 3 | $10^{-4}$ | $1.17 \times 10^{-5}$ | $1.17 \times 10^{-5}$ | 0, 0, 0, 0 |
| Si 2x2x2 | boundary | 112 / 12 / 4 | $10^{-2}$ | $1.35 \times 10^{-4}$ | 79.0 | 1, 0, 1, 16 |
| Si 2x2x2 | boundary | 112 / 12 / 4 | $10^{-3}$ | $4.21 \times 10^{-6}$ | 790 | 1, 0, 1, 0 |
| Si 2x2x2 | boundary | 112 / 12 / 4 | $10^{-4}$ | $1.17 \times 10^{-5}$ | 7,902 | 1, 0, 1, 0 |

## Force accuracy against canonical KMP2

Experiment B compares the three-component frozen-domain KPNOMP2 ($T_{\mathrm{PNO}} = 10^{-6}, 10^{-7}, 10^{-8}$) and kdOSVMP2 forces at $h = 10^{-3}$ Bohr against the canonical KMP2 central-difference forces on the exact same displaced KRHF wavefunctions. On 2x2x2 diamond Si (where the canonical correlation force reaches 4.69 mHa/Bohr along $x$), tightening $T_{\mathrm{PNO}}$ from $10^{-6}$ to $10^{-8}$ reduces the maximum correlation force error against KMP2 monotonically from 0.1043 to 0.0408 mHa/Bohr in the tight regime and from 0.1081 to 0.0548 mHa/Bohr in the tiered regime (113 strong, 12 weak, 3 distant pairs), while kdOSVMP2 reaches 0.0253 mHa/Bohr (0.10% of the total force). In the tiered regime (13 strong, 6 weak, 8 distant pairs) on 3x3x3 LiH, the maximum force error against KMP2 stays at 0.0232 to 0.0240 mHa/Bohr (0.83% to 0.86% of the total force) because the pair-tier truncation dominates over the PNO compression. The six displaced correlation solves finish in 5.87 to 6.22 s compared to 74.24 s for canonical KMP2, a 12x speedup at the correlation stage. On 2x2x2 LiH, where the correlation force itself is small (0.058 mHa/Bohr along $x$), tight KPNOMP2 agrees with KMP2 within 0.0003 to 0.0009 mHa/Bohr (0.10% to 0.33% of the total force).

| System | Method (regime) | $T_{\mathrm{PNO}}$ | S / W / D | Max err (mHa/Bohr) | RMS err (mHa/Bohr) | Corr err (%) | Total err (%) | $t_{\mathrm{corr}}$ (s) | $t_{\mathrm{tot}}$ (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LiH 2x2x2 | `KMP2` (canonical) | - | - | 0.0000 | 0.0000 | 0.00 | 0.00 | 1.63 | 22.1 |
| LiH 2x2x2 | `KPNOMP2` (tight) | $10^{-6}$ | 8 / 0 / 0 | 0.0005 | 0.0004 | 0.89 | 0.17 | 1.55 | 22.0 |
| LiH 2x2x2 | `KPNOMP2` (tight) | $10^{-7}$ | 8 / 0 / 0 | 0.0009 | 0.0008 | 1.71 | 0.33 | 1.51 | 22.0 |
| LiH 2x2x2 | `KPNOMP2` (tight) | $10^{-8}$ | 8 / 0 / 0 | 0.0003 | 0.0002 | 0.49 | 0.10 | 1.58 | 22.1 |
| LiH 2x2x2 | `kdOSVMP2` (tight) | - | 8 / 0 / 0 | 0.0012 | 0.0011 | 2.26 | 0.44 | 1.61 | 22.1 |
| LiH 3x3x3 | `KMP2` (canonical) | - | - | 0.0000 | 0.0000 | 0.00 | 0.00 | 74.24 | 130.7 |
| LiH 3x3x3 | `KPNOMP2` (tiered) | $10^{-6}$ | 13 / 6 / 8 | 0.0240 | 0.0190 | 10.32 | 0.86 | 5.87 | 62.4 |
| LiH 3x3x3 | `KPNOMP2` (tiered) | $10^{-7}$ | 13 / 6 / 8 | 0.0236 | 0.0187 | 10.17 | 0.85 | 5.93 | 62.4 |
| LiH 3x3x3 | `KPNOMP2` (tiered) | $10^{-8}$ | 13 / 6 / 8 | 0.0232 | 0.0184 | 9.99 | 0.83 | 6.22 | 62.7 |
| LiH 3x3x3 | `kdOSVMP2` (tight) | - | 27 / 0 / 0 | 0.0158 | 0.0133 | 7.21 | 0.60 | 5.59 | 62.1 |
| Si 2x2x2 | `KMP2` (canonical) | - | - | 0.0000 | 0.0000 | 0.00 | 0.00 | 4.08 | 104.4 |
| Si 2x2x2 | `KPNOMP2` (tiered) | $10^{-6}$ | 113 / 12 / 3 | 0.1081 | 0.0784 | 2.25 | 0.34 | 17.95 | 118.3 |
| Si 2x2x2 | `KPNOMP2` (tiered) | $10^{-7}$ | 113 / 12 / 3 | 0.0928 | 0.0770 | 2.21 | 0.33 | 20.80 | 121.1 |
| Si 2x2x2 | `KPNOMP2` (tiered) | $10^{-8}$ | 113 / 12 / 3 | 0.0548 | 0.0502 | 1.44 | 0.22 | 28.95 | 129.3 |
| Si 2x2x2 | `KPNOMP2` (tight) | $10^{-6}$ | 128 / 0 / 0 | 0.1043 | 0.0755 | 2.16 | 0.32 | 15.79 | 116.1 |
| Si 2x2x2 | `KPNOMP2` (tight) | $10^{-7}$ | 128 / 0 / 0 | 0.0854 | 0.0697 | 2.00 | 0.30 | 18.68 | 119.0 |
| Si 2x2x2 | `KPNOMP2` (tight) | $10^{-8}$ | 128 / 0 / 0 | 0.0408 | 0.0369 | 1.06 | 0.16 | 27.79 | 128.1 |
| Si 2x2x2 | `kdOSVMP2` (tight) | - | 128 / 0 / 0 | 0.0253 | 0.0233 | 0.67 | 0.10 | 22.58 | 122.9 |

## Reproduction

```bash
PYSCF_EXT_PATH=. PYTHONPATH=. \
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 MKL_NUM_THREADS=4 \
python examples/lpno/benchmarks/grad_bench.py --profile local
```

To expand Experiment A to all three Cartesian axes on 2x2x2 Si and include a 3x3x3 Si run, pass `--profile medium` to the command line, or pass `--plot-only examples/lpno/benchmarks/grad_bench_local.csv` to regenerate the figure from the saved data. The raw measurements and hardware provenance live in `grad_bench_local.csv` and `grad_bench_local_meta.json`.
