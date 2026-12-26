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

"""Truncation decisions of a local MP2 run, reused at displaced geometries.

Every threshold of KPNOMP2 and kdOSVMP2 makes a discrete choice, and the energy
jumps where a displacement changes it. A :class:`FrozenLocalSpec` holds the
choices of one run, so that a run at a nearby geometry can repeat them.
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np


@dataclass(frozen=True, eq=False)
class FrozenLocalSpec:
    """The truncation decisions of one KPNOMP2 or kdOSVMP2 run.

    Get one from ``mp.export_frozen_spec()`` after ``mp.kernel()``, and assign
    it to ``frozen_spec`` of a driver at another geometry. That driver then
    ignores its thresholds for these decisions. Its localized orbitals must be
    those of the first run, in the same order and the same cells, up to the
    small change that the displacement causes.

    Pair arrays have shape (nlo_per_cell, nlo), with ``i`` in the reference cell.

    Attributes:
        kind : 'pno' for KPNOMP2, 'osv' for kdOSVMP2
        pbc_osv_mode : 'refcell' or 'pao'
        kmesh : k-point mesh
        mask_strong, mask_weak, mask_dist : pair tiers (thresh_distpair,
            thresh_weakpair)
        mask_promoted : distant pairs whose semicanonical amplitudes couple to
            the strong pairs (promote_screened_pairs)
        mask_foo : (nlo, nlo) mask of the LO Fock elements that couple pairs
            (thresh_foo)
        nosv : OSV count of each reference-cell LO (thresh_osv)
        npsv : dimension of the joint OSV space of each pair
            (thresh_psv_lindep), 0 where none was built. KPNOMP2 only.
        mask_compressed : the strong pairs, and the promoted pairs above
            thresh_weakpair, which get PNOs as well. KPNOMP2 only.
        npno : dimension of the final basis of each pair in mask_compressed
            (thresh_pno, thresh_pno_ene), 0 elsewhere. KPNOMP2 only.
        pno_truncation : whether thresh_pno was set. KPNOMP2 only.
        pao_atom_domains : supercell atoms of the PAO domain of each
            reference-cell LO. PAO mode only.
        pao_ao_mask : supercell AOs whose PAO is kept. PAO mode only.
        npao : rank of the PAO domain of each reference-cell LO. PAO mode only.
    """

    kind: str
    pbc_osv_mode: str
    kmesh: Tuple[int, ...]
    mask_strong: np.ndarray
    mask_weak: np.ndarray
    mask_dist: np.ndarray
    mask_promoted: np.ndarray
    mask_foo: np.ndarray
    nosv: np.ndarray
    npsv: Optional[np.ndarray] = None
    mask_compressed: Optional[np.ndarray] = None
    npno: Optional[np.ndarray] = None
    pno_truncation: Optional[bool] = None
    pao_atom_domains: Optional[List[np.ndarray]] = None
    pao_ao_mask: Optional[np.ndarray] = None
    npao: Optional[np.ndarray] = None

    @classmethod
    def from_pair_domain(cls, mp, pair_domain):
        """Collect the decisions that ``mp`` made while it built ``pair_domain``."""
        osv = pair_domain.osv
        strong = mp._pair_mask['Strong pair']
        dist = mp._pair_mask['Dist pair']
        optional = {}
        if mp.pbc_osv_mode == 'pao':
            optional.update(
                pao_atom_domains=[d.copy() for d in mp._pao.ref_atom_domains],
                pao_ao_mask=mp._pao.ao2pao_map >= 0,
                npao=np.array(osv.npao))
        if _kind(mp) == 'pno':
            optional.update(
                npsv=pair_domain.npsv_joint.copy(),
                mask_compressed=pair_domain.pair_mask_compressed.copy(),
                npno=pair_domain.npsv.copy(),
                pno_truncation=mp.thresh_pno is not None)
        return cls(
            kind=_kind(mp),
            pbc_osv_mode=mp.pbc_osv_mode,
            kmesh=_kmesh(mp),
            mask_strong=strong.copy(),
            mask_weak=~strong & ~dist,
            mask_dist=dist.copy(),
            mask_promoted=getattr(pair_domain, 'pair_mask_promoted', np.zeros_like(dist)).copy(),
            mask_foo=mp.get_foo_mask(),
            nosv=np.array(osv.nosv[:mp.nlo_per_cell]),
            **optional)

    def check(self, mp):
        """Raise unless ``mp`` can repeat these decisions."""
        for name, ours, theirs in (
                ('method', self.kind, _kind(mp)),
                ('pbc_osv_mode', self.pbc_osv_mode, mp.pbc_osv_mode),
                ('kmesh', self.kmesh, _kmesh(mp)),
                ('shape of the pair masks', self.mask_strong.shape, (mp.nlo_per_cell, mp.nlo))):
            if ours != theirs:
                raise ValueError(f'frozen_spec does not match this driver: {name} is '
                                 f'{ours} in the spec and {theirs} here.')
        if self.kind == 'pno':
            self._check_pno_settings(mp)
        if self.pbc_osv_mode == 'pao':
            self._check_pao_domains(len(mp._cell_sub), mp._kscf.cell)
        if (mp.thresh_coupling or 0) > 0 and getattr(mp, 'kappa', None) is None:
            raise NotImplementedError(
                'frozen_spec does not cover the terms that thresh_coupling drops. '
                'Set thresh_coupling = 0.')

    def _check_pno_settings(self, mp):
        if bool(np.diagonal(self.npsv).any()) != bool(mp.compress_diagpair):
            raise ValueError('frozen_spec does not match this driver: compress_diagpair differs.')
        if self.pno_truncation != (mp.thresh_pno is not None):
            raise ValueError('frozen_spec does not match this driver: thresh_pno is None '
                             'in one of the two runs only.')
        if mp.kappa is not None and self.mask_promoted.any():
            raise ValueError('frozen_spec does not match this driver: it has promoted pairs, '
                             'which a run with kappa does not couple.')

    def _check_pao_domains(self, ncell, cell):
        if self.pao_ao_mask.shape != (ncell * cell.nao_nr(),):
            raise ValueError(f'frozen_spec does not match this driver: it has '
                             f'{self.pao_ao_mask.size} supercell AOs, and there are '
                             f'{ncell * cell.nao_nr()} here.')
        atoms = np.concatenate(self.pao_atom_domains)
        if atoms.size and not 0 <= atoms.min() <= atoms.max() < ncell * cell.natm:
            raise ValueError('frozen_spec does not match this driver: a PAO domain has an atom '
                             f'outside the {ncell * cell.natm} supercell atoms.')


def _kind(mp):
    return 'pno' if hasattr(mp, 'thresh_pno') else 'osv'


def _kmesh(mp):
    return tuple(int(n) for n in mp.kmesh)
