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

"""Real crystal E2E checks for PAO BP/principal domains and direct vs incore DF.

Monolayer hBN has three symmetry-equivalent B-N sigma bonds and one N pi lone
pair per unit cell. With the equidistant-shell rule in ``get_bp_domain``, all
three equivalent sigma bonds must receive identical atom-domain sizes,
``pao:bp`` and ``pao:principal`` must approach ``pao:full`` as the threshold
approaches 1, and ``pbc_ao2mo_mode='direct'`` must agree with ``'incore'`` to
machine precision.
"""
import unittest
import numpy as np
from pyscf.pbc import gto, scf
from pyscf.pbc.lpno import KPNOMP2, kdOSVMP2, make_lo_kpipek


class PAODomainCrystalTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cell = gto.Cell(
            atom='B 0 0 0; N 1.25 0.7216878365 0',
            a=[[2.50, 0.0, 0.0], [1.25, 2.1650635095, 0.0], [0.0, 0.0, 8.0]],
            basis='gth-szv',
            pseudo='gth-pade',
            verbose=0,
        ).build()
        cls.kmesh = [2, 2, 1]
        kpts = cls.cell.make_kpts(cls.kmesh, time_reversal_symmetry=True)
        cls.kmf = scf.KRHF(cls.cell, kpts).density_fit().run()
        cls.lo_coeff, _ = make_lo_kpipek(
            cls.cell, cls.kmf, kpts, cls.kmesh, frozen_per_kpt=0)

    def _run(self, cls, domain_mode, ao2mo_mode='direct',
             bp_thresh=0.999, principal_thresh=0.90):
        m = cls(self.kmf, self.lo_coeff, kmesh=self.kmesh)
        m.pbc_osv_mode = 'pao'
        m.pbc_ao2mo_mode = ao2mo_mode
        m.pbc_pao_domain_mode = domain_mode
        m.pbc_pao_bp_thresh = bp_thresh
        m.pbc_pao_principal_thresh = principal_thresh
        m.thresh_distpair = 0
        m.kernel()
        sizes = sorted(len(d) for d in m._pao.ref_atom_domains)
        return m.e_corr, sizes

    def test_bp_domain_symmetry_and_convergence_to_full(self):
        natm_sc = self.cell.natm * int(np.prod(self.kmesh))
        for cls in (KPNOMP2, kdOSVMP2):
            with self.subTest(cls=cls.__name__):
                e_full, sizes_full = self._run(cls, 'full')
                self.assertEqual(sizes_full, [natm_sc] * 4)

                e_loose, sizes_loose = self._run(cls, 'bp', bp_thresh=0.90)
                e_mid, sizes_mid = self._run(cls, 'bp', bp_thresh=0.98)
                e_tight, sizes_tight = self._run(cls, 'bp', bp_thresh=0.999)

                for sizes in (sizes_loose, sizes_mid, sizes_tight):
                    self.assertEqual(len(set(sizes[:3])), 1)
                self.assertLess(sizes_loose[0], sizes_mid[0])
                self.assertLess(sizes_mid[0], sizes_tight[0])
                self.assertLess(sizes_tight[0], natm_sc)

                err_loose = abs(e_loose - e_full)
                err_tight = abs(e_tight - e_full)
                self.assertGreater(err_loose, 1e-3)
                self.assertLess(err_tight, err_loose)
                self.assertLess(err_tight, 1e-6)

    def test_principal_domain_symmetry_and_convergence_to_full(self):
        natm_sc = self.cell.natm * int(np.prod(self.kmesh))
        for cls in (KPNOMP2, kdOSVMP2):
            with self.subTest(cls=cls.__name__):
                e_full, _ = self._run(cls, 'full')
                e_loose, sizes_loose = self._run(cls, 'principal', principal_thresh=0.90)
                e_tight, sizes_tight = self._run(cls, 'principal', principal_thresh=0.999)

                self.assertEqual(len(set(sizes_loose[:3])), 1)
                self.assertEqual(len(set(sizes_tight[:3])), 1)
                self.assertLess(sizes_loose[0], natm_sc)
                self.assertLess(abs(e_tight - e_full), abs(e_loose - e_full))
                self.assertLess(abs(e_tight - e_full), 1e-6)

    def test_direct_matches_incore_for_bp_and_principal(self):
        for cls in (KPNOMP2, kdOSVMP2):
            for mode in ('bp', 'principal'):
                with self.subTest(cls=cls.__name__, mode=mode):
                    e_direct, sizes_d = self._run(
                        cls, mode, ao2mo_mode='direct', bp_thresh=0.98, principal_thresh=0.90)
                    e_incore, sizes_i = self._run(
                        cls, mode, ao2mo_mode='incore', bp_thresh=0.98, principal_thresh=0.90)
                    self.assertEqual(sizes_d, sizes_i)
                    self.assertAlmostEqual(e_direct, e_incore, delta=1e-10)


if __name__ == '__main__':
    unittest.main()
