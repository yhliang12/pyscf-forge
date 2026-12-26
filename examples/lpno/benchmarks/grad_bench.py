#!/usr/bin/env python
# Copyright 2024-2026 The PySCF Developers. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Author: Yu Hsuan Liang
#         Gengzhi Yang
#         Hong-Zhou Ye
#         Timothy C. Berkelbach
#

"""Frozen-domain numerical nuclear gradient benchmark for pyscf.pbc.lpno.

Runs two experiments across displaced periodic crystals (LiH and diamond Si):
  A. Step-size stability (1e-2, 1e-3, 1e-4 Bohr) comparing frozen-domain
     Gradients(mp) against unfrozen central differences, including tiered pair
     regimes and a near-cutoff boundary case.
  B. Force accuracy vs canonical KMP2 across thresh_pno = 1e-6, 1e-7, 1e-8
     (and kdOSVMP2), reporting max/RMS errors in mHa/Bohr, % errors, and
     wall times.

Writes a CSV table, provenance metadata JSON, and a two-panel showcase figure.
"""

import argparse
import csv
import datetime
import json
import os
import platform
import subprocess
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pyscf
import scipy
from pyscf.pbc import gto, mp as pbcmp, scf
import pyscf.pbc.lpno as lpno_mod
from pyscf.pbc.lpno import Gradients, KPNOMP2, kdOSVMP2, make_lo_kpipek
from pyscf.pbc.lpno.grad import displace_atom
from pyscf.pbc.lpno.kpair_domain import pair_dipole_energies


BENCH_DIR = os.path.dirname(os.path.abspath(__file__))
GEOM_DIR = os.path.join(os.path.dirname(BENCH_DIR), 'geometries')
REF_STEP_BOHR = 3e-4
EXP_A_STEPS = (1e-2, 1e-3, 1e-4)
EXP_B_STEP = 1e-3
EXP_B_THRESH_PNOS = (1e-6, 1e-7, 1e-8)

CSV_FIELDS = [
    'experiment', 'system', 'basis', 'pseudo', 'auxbasis', 'kmesh',
    'regime', 'method', 'frozen_domains', 'step_bohr', 'axes',
    'thresh_pno', 'thresh_distpair', 'thresh_weakpair',
    'n_strong', 'n_weak', 'n_dist', 'n_promoted', 'nosv',
    'e_hf_ref_ha', 'e_corr_ref_ha',
    'de_scf_x', 'de_scf_y', 'de_scf_z',
    'de_corr_x', 'de_corr_y', 'de_corr_z',
    'de_tot_x', 'de_tot_y', 'de_tot_z',
    'max_dS', 'max_dW', 'max_dD', 'max_dnosv', 'max_dnpno',
    'drift_vs_ref_mha_bohr',
    'max_err_corr_mha_bohr', 'rms_err_corr_mha_bohr', 'rel_err_corr_pct',
    'max_err_tot_mha_bohr', 'rms_err_tot_mha_bohr', 'rel_err_tot_pct',
    't_scf_s', 't_corr_s', 't_total_s',
]


@dataclass
class SystemConfig:
    """Configuration for one periodic crystal benchmark case."""

    name: str
    kind: str
    basis: str
    pseudo: Optional[str]
    auxbasis: str
    kmesh: Tuple[int, int, int]
    frozen_per_kpt: int
    atom_index: int
    displacement_ang: Tuple[float, float, float]
    tiered_distpair: float
    tiered_weakpair: float
    boundary_pair_rank: Optional[int]
    boundary_weakpair: Optional[float]
    exp_a_axes_outer: Tuple[int, ...]
    run_tight_exp_b: bool
    run_tiered_exp_b: bool
    run_kmp2: bool


def build_cell(cfg: SystemConfig) -> gto.Cell:
    """Build the displaced periodic Cell for a benchmark configuration."""
    cell = gto.Cell()
    if cfg.kind == 'LiH':
        cell.atom = os.path.join(GEOM_DIR, 'LiH.xyz')
        cell.a = np.loadtxt(os.path.join(GEOM_DIR, 'LiH.alat'))
    elif cfg.kind == 'Si':
        alat = 5.431
        cell.a = [[0.0, alat / 2, alat / 2],
                  [alat / 2, 0.0, alat / 2],
                  [alat / 2, alat / 2, 0.0]]
        cell.atom = [['Si', [0.0, 0.0, 0.0]],
                     ['Si', [alat / 4, alat / 4, alat / 4]]]
    else:
        raise ValueError(f'Unknown system kind: {cfg.kind}')

    cell.basis = cfg.basis
    if cfg.pseudo is not None:
        cell.pseudo = cfg.pseudo
    cell.precision = 1e-10
    cell.verbose = 0
    cell.build()

    coords = cell.atom_coords(unit='Angstrom')
    coords[cfg.atom_index] += np.asarray(cfg.displacement_ang, dtype=float)
    cell.set_geom_(coords)
    return cell


def run_reference_scf_and_lo(cell: gto.Cell, cfg: SystemConfig):
    """Run converged KRHF with density fitting and Pipek-Mezey localization."""
    kpts = cell.make_kpts(list(cfg.kmesh), time_reversal_symmetry=True)
    t0 = time.perf_counter()
    kmf = scf.KRHF(cell, kpts).density_fit(auxbasis=cfg.auxbasis)
    kmf.verbose = 0
    kmf.conv_tol = 1e-11
    kmf.conv_tol_grad = 1e-9
    kmf.kernel()
    if not kmf.converged:
        raise RuntimeError(f'Reference KRHF failed to converge for {cfg.name}')
    lo_coeff, kfrozen = make_lo_kpipek(
        cell, kmf, kpts, list(cfg.kmesh), frozen_per_kpt=cfg.frozen_per_kpt)
    t_ref = time.perf_counter() - t0
    return kmf, kpts, lo_coeff, kfrozen, t_ref


def find_boundary_distpair_threshold(kmf, lo_coeff, kfrozen, kmesh, rank: int) -> float:
    """Return the reference dipole energy magnitude of the ranked off-diagonal pair."""
    mp = KPNOMP2(kmf, lo_coeff, frozen=kfrozen, kmesh=list(kmesh))
    mp.verbose = 0
    eris = mp.ao2mo()
    osv = mp.make_osv(eris)
    mp.thresh_distpair = 1e10
    epair_dip, _, _ = pair_dipole_energies(mp, osv, None)
    eris.close()
    abs_dip = np.abs(epair_dip)
    nonzero = np.sort(abs_dip[abs_dip > 0.0])
    if rank >= len(nonzero):
        raise ValueError(f'boundary_pair_rank={rank} exceeds {len(nonzero)} nonzero pairs')
    return float(nonzero[rank])


def build_local_mp(kmf, lo_coeff, kfrozen, kmesh, method: str,
                   thresh_pno: Optional[float],
                   thresh_distpair: float,
                   thresh_weakpair: Optional[float]):
    """Construct and run a reference KPNOMP2 or kdOSVMP2 driver."""
    if method == 'KPNOMP2':
        mp = KPNOMP2(kmf, lo_coeff, frozen=kfrozen, kmesh=list(kmesh))
        mp.thresh_pno = thresh_pno
        if thresh_weakpair is not None:
            mp.thresh_weakpair = thresh_weakpair
    elif method == 'kdOSVMP2':
        mp = kdOSVMP2(kmf, lo_coeff, frozen=kfrozen, kmesh=list(kmesh))
    else:
        raise ValueError(f'Unsupported local method: {method}')

    mp.verbose = 0
    mp.conv_tol = 1e-11
    mp.thresh_distpair = thresh_distpair
    mp.kernel(with_t2=False)
    if not mp.converged:
        raise RuntimeError(f'Reference {method} failed to converge')
    return mp


class DisplacedSCFCache:
    """Cache converged displaced KRHF objects per (step_bohr, axis, sign)."""

    def __init__(self, ref_mp, atom_index: int):
        self.grad_driver = Gradients(ref_mp)
        self.grad_driver.verbose = 0
        self.dm0 = np.asarray(ref_mp._kscf.make_rdm1())
        self.coords_bohr = ref_mp._kscf_input.cell.atom_coords()
        self.atom_index = atom_index
        self._kmf: Dict[Tuple[float, int, int], object] = {}
        self._times: Dict[Tuple[float, int, int], float] = {}

    def get(self, step_bohr: float, axis: int, sign: int):
        key = (float(step_bohr), int(axis), int(sign))
        if key not in self._kmf:
            displaced = displace_atom(self.coords_bohr, self.atom_index, axis, sign * step_bohr)
            t0 = time.perf_counter()
            self._kmf[key] = self.grad_driver.make_displaced_scf(displaced, self.dm0)
            self._times[key] = time.perf_counter() - t0
        return self._kmf[key], self._times[key]

    def total_scf_time(self, step_bohr: float, axes: Sequence[int]) -> float:
        return sum(
            self._times[(float(step_bohr), int(ax), s)]
            for ax in axes for s in (1, -1)
        )


def spec_counts(spec) -> Dict[str, object]:
    """Extract pair-tier counts and OSV dimensions from a FrozenLocalSpec."""
    return {
        'n_strong': int(np.count_nonzero(spec.mask_strong)),
        'n_weak': int(np.count_nonzero(spec.mask_weak)),
        'n_dist': int(np.count_nonzero(spec.mask_dist)),
        'n_promoted': int(np.count_nonzero(spec.mask_promoted)),
        'nosv': ';'.join(str(int(v)) for v in spec.nosv),
    }


def spec_flip_stats(spec_plus, spec_minus) -> Tuple[int, int, int, int, int]:
    """Count discrete truncation differences between +h and -h displaced specs."""
    dS = int(np.count_nonzero(spec_plus.mask_strong ^ spec_minus.mask_strong))
    dW = int(np.count_nonzero(spec_plus.mask_weak ^ spec_minus.mask_weak))
    dD = int(np.count_nonzero(spec_plus.mask_dist ^ spec_minus.mask_dist))
    dnosv = int(np.sum(np.abs(spec_plus.nosv - spec_minus.nosv)))
    if spec_plus.npno is not None and spec_minus.npno is not None:
        dnpno = int(np.sum(np.abs(spec_plus.npno - spec_minus.npno)))
    else:
        dnpno = 0
    return dS, dW, dD, dnosv, dnpno


def eval_local_gradient(mp, scf_cache: DisplacedSCFCache, step_bohr: float,
                        axes: Sequence[int], frozen_domains: bool):
    """Evaluate central-difference HF and local MP2 forces using cached displaced SCFs."""
    g = Gradients(mp)
    g.verbose = 0
    g.step = step_bohr
    g.frozen_domains = frozen_domains
    frozen_spec = mp.export_frozen_spec() if frozen_domains else None

    de_scf = np.full(3, np.nan)
    de_corr = np.full(3, np.nan)
    max_flips = [0, 0, 0, 0, 0]
    t_corr = 0.0

    for ax in axes:
        kmf_p, _ = scf_cache.get(step_bohr, ax, 1)
        kmf_m, _ = scf_cache.get(step_bohr, ax, -1)

        t0 = time.perf_counter()
        mp_p = g.make_displaced_mp(kmf_p, frozen_spec)
        mp_p.kernel(with_t2=False)
        mp_m = g.make_displaced_mp(kmf_m, frozen_spec)
        mp_m.kernel(with_t2=False)
        t_corr += time.perf_counter() - t0

        if not (mp_p.converged and mp_m.converged):
            raise RuntimeError('Displaced local MP2 run did not converge')

        de_scf[ax] = (mp_p.e_hf - mp_m.e_hf) / (2.0 * step_bohr)
        de_corr[ax] = (mp_p.e_corr - mp_m.e_corr) / (2.0 * step_bohr)

        flips = spec_flip_stats(mp_p.export_frozen_spec(), mp_m.export_frozen_spec())
        for idx, val in enumerate(flips):
            if val > max_flips[idx]:
                max_flips[idx] = val

    t_scf = scf_cache.total_scf_time(step_bohr, axes)
    return de_scf, de_corr, tuple(max_flips), t_scf, t_corr


def eval_kmp2_gradient(scf_cache: DisplacedSCFCache, frozen_per_kpt: int,
                       step_bohr: float, axes: Sequence[int]):
    """Evaluate canonical KMP2 central-difference forces on cached displaced SCFs."""
    de_scf = np.full(3, np.nan)
    de_corr = np.full(3, np.nan)
    t_corr = 0.0

    for ax in axes:
        kmf_p, _ = scf_cache.get(step_bohr, ax, 1)
        kmf_m, _ = scf_cache.get(step_bohr, ax, -1)

        t0 = time.perf_counter()
        mp_p = pbcmp.KMP2(kmf_p, frozen=frozen_per_kpt or None)
        mp_p.verbose = 0
        mp_p.kernel()
        mp_m = pbcmp.KMP2(kmf_m, frozen=frozen_per_kpt or None)
        mp_m.verbose = 0
        mp_m.kernel()
        t_corr += time.perf_counter() - t0

        de_scf[ax] = (kmf_p.e_tot - kmf_m.e_tot) / (2.0 * step_bohr)
        de_corr[ax] = (mp_p.e_corr - mp_m.e_corr) / (2.0 * step_bohr)

    t_scf = scf_cache.total_scf_time(step_bohr, axes)
    return de_scf, de_corr, t_scf, t_corr


def axes_label(axes: Sequence[int]) -> str:
    return ''.join('xyz'[ax] for ax in axes)


def kmesh_label(kmesh: Tuple[int, int, int]) -> str:
    return 'x'.join(str(k) for k in kmesh)


def force_error_metrics(test_vec: np.ndarray, ref_vec: np.ndarray,
                        axes: Sequence[int]) -> Tuple[float, float, float]:
    """Compute max abs error (mHa/Bohr), RMS error (mHa/Bohr), and relative L2 error (%)."""
    idx = list(axes)
    diff = test_vec[idx] - ref_vec[idx]
    ref = ref_vec[idx]
    max_err = float(np.max(np.abs(diff)) * 1e3)
    rms_err = float(np.sqrt(np.mean(diff ** 2)) * 1e3)
    ref_norm = float(np.linalg.norm(ref))
    rel_pct = float(np.linalg.norm(diff) / ref_norm * 100.0) if ref_norm > 0 else float('nan')
    return max_err, rms_err, rel_pct


def make_row(cfg: SystemConfig, experiment: str, regime: str, method: str,
             frozen_domains, step_bohr: float, axes: Sequence[int],
             thresh_pno, thresh_distpair, thresh_weakpair,
             counts: Dict[str, object], e_hf_ref: float, e_corr_ref: float,
             de_scf: np.ndarray, de_corr: np.ndarray,
             flips: Tuple[int, int, int, int, int],
             t_scf: float, t_corr: float,
             drift_mha: Optional[float] = None,
             err_corr: Optional[Tuple[float, float, float]] = None,
             err_tot: Optional[Tuple[float, float, float]] = None) -> Dict[str, object]:
    """Assemble one normalized CSV record."""
    de_tot = de_scf + de_corr

    def fmt_opt(val):
        return '' if val is None or (isinstance(val, float) and np.isnan(val)) else val

    return {
        'experiment': experiment,
        'system': cfg.name,
        'basis': cfg.basis,
        'pseudo': cfg.pseudo or 'none',
        'auxbasis': cfg.auxbasis,
        'kmesh': kmesh_label(cfg.kmesh),
        'regime': regime,
        'method': method,
        'frozen_domains': frozen_domains,
        'step_bohr': step_bohr,
        'axes': axes_label(axes),
        'thresh_pno': fmt_opt(thresh_pno),
        'thresh_distpair': fmt_opt(thresh_distpair),
        'thresh_weakpair': fmt_opt(thresh_weakpair),
        'n_strong': counts.get('n_strong', ''),
        'n_weak': counts.get('n_weak', ''),
        'n_dist': counts.get('n_dist', ''),
        'n_promoted': counts.get('n_promoted', ''),
        'nosv': counts.get('nosv', ''),
        'e_hf_ref_ha': f'{e_hf_ref:.10f}',
        'e_corr_ref_ha': f'{e_corr_ref:.10f}',
        'de_scf_x': '' if np.isnan(de_scf[0]) else f'{de_scf[0]:.10f}',
        'de_scf_y': '' if np.isnan(de_scf[1]) else f'{de_scf[1]:.10f}',
        'de_scf_z': '' if np.isnan(de_scf[2]) else f'{de_scf[2]:.10f}',
        'de_corr_x': '' if np.isnan(de_corr[0]) else f'{de_corr[0]:.10f}',
        'de_corr_y': '' if np.isnan(de_corr[1]) else f'{de_corr[1]:.10f}',
        'de_corr_z': '' if np.isnan(de_corr[2]) else f'{de_corr[2]:.10f}',
        'de_tot_x': '' if np.isnan(de_tot[0]) else f'{de_tot[0]:.10f}',
        'de_tot_y': '' if np.isnan(de_tot[1]) else f'{de_tot[1]:.10f}',
        'de_tot_z': '' if np.isnan(de_tot[2]) else f'{de_tot[2]:.10f}',
        'max_dS': flips[0],
        'max_dW': flips[1],
        'max_dD': flips[2],
        'max_dnosv': flips[3],
        'max_dnpno': flips[4],
        'drift_vs_ref_mha_bohr': '' if drift_mha is None else f'{drift_mha:.6e}',
        'max_err_corr_mha_bohr': '' if err_corr is None else f'{err_corr[0]:.6f}',
        'rms_err_corr_mha_bohr': '' if err_corr is None else f'{err_corr[1]:.6f}',
        'rel_err_corr_pct': '' if err_corr is None else f'{err_corr[2]:.4f}',
        'max_err_tot_mha_bohr': '' if err_tot is None else f'{err_tot[0]:.6f}',
        'rms_err_tot_mha_bohr': '' if err_tot is None else f'{err_tot[1]:.6f}',
        'rel_err_tot_pct': '' if err_tot is None else f'{err_tot[2]:.4f}',
        't_scf_s': f'{t_scf:.3f}',
        't_corr_s': f'{t_corr:.3f}',
        't_total_s': f'{t_scf + t_corr:.3f}',
    }


def run_system_benchmarks(cfg: SystemConfig, verify_direct: bool) -> Tuple[List[Dict[str, object]], Optional[Dict[str, float]]]:
    """Execute Experiment A and Experiment B for a single periodic system."""
    rows: List[Dict[str, object]] = []
    direct_check = None

    print(f'\n=== System: {cfg.name} ({cfg.basis}, kmesh={kmesh_label(cfg.kmesh)}) ===', flush=True)
    cell = build_cell(cfg)
    kmf, _, lo_coeff, kfrozen, t_ref = run_reference_scf_and_lo(cell, cfg)
    print(f'  Ref KRHF + KPipek: e_hf={kmf.e_tot:.8f} Ha ({t_ref:.2f}s)', flush=True)

    mp_tiered_1e7 = build_local_mp(
        kmf, lo_coeff, kfrozen, cfg.kmesh, 'KPNOMP2',
        thresh_pno=1e-7,
        thresh_distpair=cfg.tiered_distpair,
        thresh_weakpair=cfg.tiered_weakpair)
    tiered_spec = mp_tiered_1e7.export_frozen_spec()
    tiered_counts = spec_counts(tiered_spec)
    print(f'  Tiered spec (tpno=1e-7): S={tiered_counts["n_strong"]} W={tiered_counts["n_weak"]} '
          f'D={tiered_counts["n_dist"]} P={tiered_counts["n_promoted"]} nosv={tiered_counts["nosv"]}',
          flush=True)

    scf_cache = DisplacedSCFCache(mp_tiered_1e7, cfg.atom_index)

    if verify_direct:
        t0 = time.perf_counter()
        g_direct = Gradients(mp_tiered_1e7)
        g_direct.verbose = 0
        g_direct.step = EXP_B_STEP
        g_direct.kernel(atmlst=[cfg.atom_index])
        t_direct = time.perf_counter() - t0
        de_scf_c, de_corr_c, flips_c, t_scf_c, t_corr_c = eval_local_gradient(
            mp_tiered_1e7, scf_cache, EXP_B_STEP, (0, 1, 2), frozen_domains=True)
        diff_scf = float(np.max(np.abs(g_direct.de_scf[0] - de_scf_c)))
        diff_corr = float(np.max(np.abs(g_direct.de_corr[0] - de_corr_c)))
        diff_tot = float(np.max(np.abs(g_direct.de[0] - (de_scf_c + de_corr_c))))
        if max(diff_scf, diff_corr, diff_tot) > 1e-12:
            raise RuntimeError(f'Direct vs cached gradient mismatch: {diff_scf}, {diff_corr}')
        direct_check = {
            'system': cfg.name,
            'step_bohr': EXP_B_STEP,
            'direct_wall_s': round(t_direct, 3),
            'max_abs_diff_de_scf': diff_scf,
            'max_abs_diff_de_corr': diff_corr,
            'max_abs_diff_de_tot': diff_tot,
        }
        print(f'  Direct Gradients(mp).kernel check: max_diff={diff_tot:.2e} Ha/Bohr ({t_direct:.2f}s)',
              flush=True)
        rows.append(make_row(
            cfg, 'verify_direct_api', 'tiered', 'KPNOMP2', True, EXP_B_STEP, (0, 1, 2),
            1e-7, cfg.tiered_distpair, cfg.tiered_weakpair, tiered_counts,
            mp_tiered_1e7.e_hf, mp_tiered_1e7.e_corr,
            g_direct.de_scf[0], g_direct.de_corr[0], flips_c, t_scf_c, t_corr_c))

    exp_a_regimes = [('tiered', mp_tiered_1e7, cfg.tiered_distpair, cfg.tiered_weakpair, tiered_counts)]
    if cfg.boundary_pair_rank is not None:
        td_boundary = find_boundary_distpair_threshold(
            kmf, lo_coeff, kfrozen, cfg.kmesh, cfg.boundary_pair_rank)
        mp_boundary = build_local_mp(
            kmf, lo_coeff, kfrozen, cfg.kmesh, 'KPNOMP2',
            thresh_pno=1e-7,
            thresh_distpair=td_boundary,
            thresh_weakpair=cfg.boundary_weakpair)
        b_counts = spec_counts(mp_boundary.export_frozen_spec())
        print(f'  Boundary spec (td={td_boundary:.6e}): S={b_counts["n_strong"]} '
              f'W={b_counts["n_weak"]} D={b_counts["n_dist"]} P={b_counts["n_promoted"]} '
              f'nosv={b_counts["nosv"]}', flush=True)
        exp_a_regimes.append(('boundary', mp_boundary, td_boundary, cfg.boundary_weakpair, b_counts))

    for regime_name, mp_ref, td_val, tw_val, counts in exp_a_regimes:
        ref_axes = cfg.exp_a_axes_outer
        _, de_corr_ref_step, _, _, _ = eval_local_gradient(
            mp_ref, scf_cache, REF_STEP_BOHR, ref_axes, frozen_domains=True)

        for step_bohr in EXP_A_STEPS:
            axes = (0, 1, 2) if step_bohr == EXP_B_STEP else cfg.exp_a_axes_outer
            for frozen_dom in (True, False):
                de_scf, de_corr, flips, t_scf, t_corr = eval_local_gradient(
                    mp_ref, scf_cache, step_bohr, axes, frozen_domains=frozen_dom)
                drift = float(np.max(np.abs(de_corr[list(ref_axes)] - de_corr_ref_step[list(ref_axes)])) * 1e3)
                rows.append(make_row(
                    cfg, 'exp_a_stability', regime_name, 'KPNOMP2', frozen_dom,
                    step_bohr, axes, 1e-7, td_val, tw_val, counts,
                    mp_ref.e_hf, mp_ref.e_corr, de_scf, de_corr, flips,
                    t_scf, t_corr, drift_mha=drift))
                print(f'  [Exp A] {regime_name:8s} h={step_bohr:.0e} frozen={str(frozen_dom):5s} '
                      f'axes={axes_label(axes):3s} de_corr[0]={de_corr[0]:+.8f} '
                      f'drift={drift:.3e} mHa/Bohr flips={flips}', flush=True)

    if cfg.run_kmp2:
        axes_b = (0, 1, 2)
        kmp2_ref = pbcmp.KMP2(kmf, frozen=cfg.frozen_per_kpt or None)
        kmp2_ref.verbose = 0
        kmp2_ref.kernel()
        de_scf_k, de_corr_k, t_scf_k, t_corr_k = eval_kmp2_gradient(
            scf_cache, cfg.frozen_per_kpt, EXP_B_STEP, axes_b)
        de_tot_k = de_scf_k + de_corr_k
        rows.append(make_row(
            cfg, 'exp_b_accuracy', 'canonical', 'KMP2', 'NA', EXP_B_STEP, axes_b,
            None, None, None, {}, kmf.e_tot, kmp2_ref.e_corr,
            de_scf_k, de_corr_k, (0, 0, 0, 0, 0), t_scf_k, t_corr_k,
            err_corr=(0.0, 0.0, 0.0), err_tot=(0.0, 0.0, 0.0)))
        print(f'  [Exp B] KMP2 ref de_corr={np.round(de_corr_k, 8)} '
              f'(t_scf={t_scf_k:.1f}s t_corr={t_corr_k:.2f}s)', flush=True)

        exp_b_specs = []
        if cfg.run_tiered_exp_b:
            for tpno in EXP_B_THRESH_PNOS:
                exp_b_specs.append(('tiered', 'KPNOMP2', tpno, cfg.tiered_distpair, cfg.tiered_weakpair))
        if cfg.run_tight_exp_b:
            for tpno in EXP_B_THRESH_PNOS:
                exp_b_specs.append(('tight', 'KPNOMP2', tpno, 1e-8, None))
        exp_b_specs.append(('tight', 'kdOSVMP2', None, 1e-8, None))

        for reg_name, meth, tpno, td_val, tw_val in exp_b_specs:
            mp_b = build_local_mp(
                kmf, lo_coeff, kfrozen, cfg.kmesh, meth,
                thresh_pno=tpno, thresh_distpair=td_val, thresh_weakpair=tw_val)
            b_counts = spec_counts(mp_b.export_frozen_spec())
            de_scf, de_corr, flips, t_scf, t_corr = eval_local_gradient(
                mp_b, scf_cache, EXP_B_STEP, axes_b, frozen_domains=True)
            err_c = force_error_metrics(de_corr, de_corr_k, axes_b)
            err_t = force_error_metrics(de_scf + de_corr, de_tot_k, axes_b)
            rows.append(make_row(
                cfg, 'exp_b_accuracy', reg_name, meth, True, EXP_B_STEP, axes_b,
                tpno, td_val, tw_val, b_counts, mp_b.e_hf, mp_b.e_corr,
                de_scf, de_corr, flips, t_scf, t_corr, err_corr=err_c, err_tot=err_t))
            lbl = f'{meth}({reg_name}, tpno={tpno})' if tpno else f'{meth}({reg_name})'
            print(f'  [Exp B] {lbl:32s} max_err={err_c[0]:.4f} mHa/Bohr '
                  f'rms={err_c[1]:.4f} ({err_c[2]:.2f}%) t_corr={t_corr:.2f}s', flush=True)

    return rows, direct_check


def get_profile_configs(profile: str) -> List[SystemConfig]:
    """Return system configurations for the requested benchmark profile."""
    local_configs = [
        SystemConfig(
            name='LiH_2x2x2',
            kind='LiH',
            basis='pobtzvp',
            pseudo=None,
            auxbasis='weigend',
            kmesh=(2, 2, 2),
            frozen_per_kpt=1,
            atom_index=1,
            displacement_ang=(-0.10, 0.05, 0.08),
            tiered_distpair=1.4e-4,
            tiered_weakpair=1.53e-3,
            boundary_pair_rank=0,
            boundary_weakpair=1.53e-3,
            exp_a_axes_outer=(0, 1, 2),
            run_tight_exp_b=True,
            run_tiered_exp_b=False,
            run_kmp2=True,
        ),
        SystemConfig(
            name='LiH_3x3x3',
            kind='LiH',
            basis='pobtzvp',
            pseudo=None,
            auxbasis='weigend',
            kmesh=(3, 3, 3),
            frozen_per_kpt=1,
            atom_index=1,
            displacement_ang=(-0.10, 0.05, 0.08),
            tiered_distpair=6e-5,
            tiered_weakpair=2e-4,
            boundary_pair_rank=10,
            boundary_weakpair=2e-4,
            exp_a_axes_outer=(0, 1, 2),
            run_tight_exp_b=False,
            run_tiered_exp_b=True,
            run_kmp2=True,
        ),
        SystemConfig(
            name='Si_2x2x2',
            kind='Si',
            basis='gth-dzvp',
            pseudo='gth-pade',
            auxbasis='weigend',
            kmesh=(2, 2, 2),
            frozen_per_kpt=0,
            atom_index=1,
            displacement_ang=(0.08, -0.05, 0.04),
            tiered_distpair=5e-5,
            tiered_weakpair=2e-4,
            boundary_pair_rank=3,
            boundary_weakpair=2e-4,
            exp_a_axes_outer=(0,),
            run_tight_exp_b=True,
            run_tiered_exp_b=True,
            run_kmp2=True,
        ),
    ]
    if profile == 'local':
        return local_configs
    if profile == 'medium':
        medium_configs = [
            SystemConfig(
                name=c.name, kind=c.kind, basis=c.basis, pseudo=c.pseudo,
                auxbasis=c.auxbasis, kmesh=c.kmesh, frozen_per_kpt=c.frozen_per_kpt,
                atom_index=c.atom_index, displacement_ang=c.displacement_ang,
                tiered_distpair=c.tiered_distpair, tiered_weakpair=c.tiered_weakpair,
                boundary_pair_rank=c.boundary_pair_rank, boundary_weakpair=c.boundary_weakpair,
                exp_a_axes_outer=(0, 1, 2),
                run_tight_exp_b=True, run_tiered_exp_b=True, run_kmp2=c.run_kmp2)
            for c in local_configs
        ]
        medium_configs.append(
            SystemConfig(
                name='Si_3x3x3',
                kind='Si',
                basis='gth-dzvp',
                pseudo='gth-pade',
                auxbasis='weigend',
                kmesh=(3, 3, 3),
                frozen_per_kpt=0,
                atom_index=1,
                displacement_ang=(0.08, -0.05, 0.04),
                tiered_distpair=5e-5,
                tiered_weakpair=2e-4,
                boundary_pair_rank=None,
                boundary_weakpair=None,
                exp_a_axes_outer=(0,),
                run_tight_exp_b=False,
                run_tiered_exp_b=False,
                run_kmp2=False,
            )
        )
        return medium_configs
    raise ValueError(f'Unknown profile: {profile}')


def collect_provenance(profile: str, total_wall_s: float, direct_check) -> Dict[str, object]:
    """Gather software, thread, and git provenance metadata."""
    def run_cmd(cmd: List[str]) -> str:
        try:
            return subprocess.check_output(cmd, stderr=subprocess.DEVNULL, text=True).strip()
        except Exception:
            return 'unknown'

    git_commit = run_cmd(['git', 'rev-parse', 'HEAD'])
    git_dirty = bool(run_cmd(['git', 'status', '--porcelain']))

    return {
        'profile': profile,
        'timestamp_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'git_commit': git_commit,
        'git_dirty': git_dirty,
        'pyscf_version': pyscf.__version__,
        'numpy_version': np.__version__,
        'scipy_version': scipy.__version__,
        'matplotlib_version': matplotlib.__version__,
        'python_version': platform.python_version(),
        'env_threads': {
            key: os.environ.get(key)
            for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
                        'VECLIB_MAXIMUM_THREADS', 'MKL_NUM_THREADS')
        },
        'ref_step_bohr': REF_STEP_BOHR,
        'total_wall_s': round(total_wall_s, 3),
        'direct_api_verification': direct_check,
    }


def load_csv_rows(csv_path: str) -> List[Dict[str, str]]:
    with open(csv_path, 'r', newline='') as fh:
        return list(csv.DictReader(fh))


def plot_showcase(rows: List[Dict[str, object]], out_png: str) -> None:
    """Render the two-panel benchmark figure from collected CSV rows."""
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['Helvetica', 'Arial', 'DejaVu Sans'],
        'font.size': 10,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.linewidth': 0.9,
        'xtick.direction': 'out',
        'ytick.direction': 'out',
    })

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(11.0, 4.5), dpi=240)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.88, bottom=0.14, wspace=0.28)

    c_lih3 = '#1f5a99'
    c_si = '#c04e1b'
    c_lih2 = '#2c8566'

    def exp_a_series(system: str, regime: str, frozen: bool):
        pts = []
        for r in rows:
            if (r['experiment'] == 'exp_a_stability'
                    and r['system'] == system
                    and r['regime'] == regime
                    and str(r['frozen_domains']) == str(frozen)):
                pts.append((float(r['step_bohr']), float(r['drift_vs_ref_mha_bohr'])))
        pts.sort(key=lambda item: item[0])
        return [p[0] for p in pts], [max(p[1], 1e-6) for p in pts]

    series_a = [
        ('Si_2x2x2', 'boundary', False, c_si, '--', 's', 'Si 2x2x2 unfrozen (near cutoff)'),
        ('LiH_3x3x3', 'boundary', False, c_lih3, '--', 'o', 'LiH 3x3x3 unfrozen (near cutoff)'),
        ('Si_2x2x2', 'tiered', False, '#6e6e6e', ':', '^', 'Si 2x2x2 unfrozen (tiered)'),
        ('Si_2x2x2', 'boundary', True, c_si, '-', 's', 'Si 2x2x2 frozen (near cutoff)'),
        ('LiH_3x3x3', 'boundary', True, c_lih3, '-', 'o', 'LiH 3x3x3 frozen (near cutoff)'),
    ]

    for sys_name, reg_name, frz, col, ls, mk, label in series_a:
        xs, ys = exp_a_series(sys_name, reg_name, frz)
        if xs:
            mfc = col if frz else 'white'
            ax_a.loglog(xs, ys, linestyle=ls, marker=mk, color=col,
                        markerfacecolor=mfc, markeredgewidth=1.4, markersize=6.2,
                        linewidth=1.8, label=label)

    h_guide_inv = np.array([1.3e-4, 7.5e-3])
    ax_a.loglog(h_guide_inv, 1.5e3 * (h_guide_inv / 1e-4) ** -1, color='#888888',
                linestyle=':', linewidth=0.95, alpha=0.85)
    ax_a.text(1.4e-3, 6.2e1, r'$\propto h^{-1}$', fontsize=8.5, color='#555555')

    h_guide_sq = np.array([9e-4, 9e-3])
    ax_a.loglog(h_guide_sq, 8e-6 * (h_guide_sq / 1e-2) ** 2, color='#888888',
                linestyle=':', linewidth=0.95, alpha=0.85)
    ax_a.text(2.4e-3, 2.0e-7, r'$\propto h^{2}$', fontsize=8.5, color='#555555')

    ax_a.set_xlabel('Finite-difference step $h$ (Bohr)')
    ax_a.set_ylabel(r'Max $|g_{\mathrm{corr}}(h) - g_{\mathrm{ref}}|$ (mHa/Bohr)')
    ax_a.set_xticks([1e-4, 1e-3, 1e-2])
    ax_a.set_xticklabels([r'$10^{-4}$', r'$10^{-3}$', r'$10^{-2}$'])
    ax_a.set_xlim(6e-5, 2e-2)
    ax_a.set_ylim(5e-8, 5e4)
    ax_a.text(-0.14, 1.05, '(a)', transform=ax_a.transAxes, fontsize=11, fontweight='bold')
    ax_a.set_title('Step-size stability (frozen vs unfrozen)', fontsize=10.5, loc='left', pad=8)
    ax_a.legend(frameon=False, fontsize=8.0, loc='center left', bbox_to_anchor=(0.01, 0.50))

    x_pos_map = {1e-6: 0, 1e-7: 1, 1e-8: 2, 'osv': 3}

    def exp_b_series(system: str, regime: str, include_osv: bool):
        xs, ys = [], []
        for tpno in EXP_B_THRESH_PNOS:
            for r in rows:
                if (r['experiment'] == 'exp_b_accuracy'
                        and r['system'] == system
                        and r['regime'] == regime
                        and r['method'] == 'KPNOMP2'
                        and r['thresh_pno'] != ''
                        and abs(float(r['thresh_pno']) - tpno) < 1e-12):
                    xs.append(x_pos_map[tpno])
                    ys.append(float(r['max_err_corr_mha_bohr']))
        if include_osv:
            for r in rows:
                if (r['experiment'] == 'exp_b_accuracy'
                        and r['system'] == system
                        and r['method'] == 'kdOSVMP2'):
                    xs.append(x_pos_map['osv'])
                    ys.append(float(r['max_err_corr_mha_bohr']))
        return xs, ys

    series_b = [
        ('Si_2x2x2', 'tiered', False, c_si, '-', 's', 'Si 2x2x2 tiered (S=113, W=12, D=3)'),
        ('Si_2x2x2', 'tight', True, '#e38754', '--', 'D', 'Si 2x2x2 tight (S=128) + kdOSV'),
        ('LiH_3x3x3', 'tiered', False, c_lih3, '-', 'o', 'LiH 3x3x3 tiered (S=13, W=6, D=8)'),
        ('LiH_2x2x2', 'tight', True, c_lih2, '-', '^', 'LiH 2x2x2 tight (S=8) + kdOSV'),
    ]

    for sys_name, reg_name, inc_osv, col, ls, mk, label in series_b:
        xs, ys = exp_b_series(sys_name, reg_name, inc_osv)
        if xs:
            ax_b.semilogy(xs, ys, linestyle=ls, marker=mk, color=col,
                          markersize=6.2, linewidth=1.8, label=label)

    for r in rows:
        if (r['experiment'] == 'exp_b_accuracy'
                and r['system'] == 'LiH_3x3x3'
                and r['method'] == 'kdOSVMP2'):
            ax_b.semilogy([3], [float(r['max_err_corr_mha_bohr'])],
                          linestyle='None', marker='o', color=c_lih3,
                          markerfacecolor='white', markeredgewidth=1.5,
                          markersize=6.5, label='LiH 3x3x3 tight kdOSV (S=27)')

    ax_b.axhline(0.1, color='#888888', linestyle=':', linewidth=1.0)
    ax_b.text(1.78, 0.118, '0.1 mHa/Bohr (~5 meV/\u00c5)', fontsize=8.0, color='#555555')

    ax_b.set_xticks([0, 1, 2, 3])
    ax_b.set_xticklabels([r'$10^{-6}$', r'$10^{-7}$', r'$10^{-8}$', 'kdOSV'])
    ax_b.set_xlabel(r'PNO threshold ($T_{\mathrm{PNO}}$) / method')
    ax_b.set_ylabel(r'Max $|g_{\mathrm{corr}} - g_{\mathrm{KMP2}}|$ (mHa/Bohr)')
    ax_b.set_xlim(-0.25, 3.25)
    ax_b.set_ylim(2e-4, 2.2e-1)
    ax_b.text(-0.14, 1.05, '(b)', transform=ax_b.transAxes, fontsize=11, fontweight='bold')
    ax_b.set_title('Force accuracy vs canonical KMP2 ($h = 10^{-3}$ Bohr)',
                   fontsize=10.5, loc='left', pad=8)
    ax_b.legend(frameon=False, fontsize=8.0, loc='center left', bbox_to_anchor=(0.01, 0.43))

    fig.savefig(out_png, dpi=240)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description='Frozen-domain LPNO-MP2 gradient benchmark.')
    parser.add_argument('--profile', choices=('local', 'medium'), default='local',
                        help='Benchmark profile to run (default: local).')
    parser.add_argument('--plot-only', metavar='CSV', default=None,
                        help='Regenerate grad_showcase.png from an existing CSV without running PySCF.')
    args = parser.parse_args()

    out_png = os.path.join(BENCH_DIR, 'grad_showcase.png')
    if args.plot_only:
        rows = load_csv_rows(args.plot_only)
        plot_showcase(rows, out_png)
        print(f'Wrote {out_png} from {args.plot_only}')
        return

    print(f'pyscf {pyscf.__version__} | lpno: {lpno_mod.__file__}', flush=True)
    t_start = time.perf_counter()
    configs = get_profile_configs(args.profile)

    all_rows: List[Dict[str, object]] = []
    direct_check = None
    for idx, cfg in enumerate(configs):
        sys_rows, check = run_system_benchmarks(cfg, verify_direct=(idx == 0))
        all_rows.extend(sys_rows)
        if check is not None:
            direct_check = check

    total_wall = time.perf_counter() - t_start
    csv_path = os.path.join(BENCH_DIR, f'grad_bench_{args.profile}.csv')
    meta_path = os.path.join(BENCH_DIR, f'grad_bench_{args.profile}_meta.json')

    with open(csv_path, 'w', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(all_rows)

    meta = collect_provenance(args.profile, total_wall, direct_check)
    with open(meta_path, 'w') as fh:
        json.dump(meta, fh, indent=2)

    plot_showcase(all_rows, out_png)
    print(f'\nFinished profile={args.profile} in {total_wall:.1f}s', flush=True)
    print(f'CSV  : {csv_path}', flush=True)
    print(f'Meta : {meta_path}', flush=True)
    print(f'Plot : {out_png}', flush=True)


if __name__ == '__main__':
    main()
