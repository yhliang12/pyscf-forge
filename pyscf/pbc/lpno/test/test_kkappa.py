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

"""Real E2E checks for kappa-regularized KPNOMP2."""
import unittest
import numpy as np

from pyscf import lib
from pyscf.pbc import gto, scf, mp as pbcmp
from pyscf.pbc.mp.kmp2 import _init_mp_df_eris
from pyscf.pbc.lpno import KPNOMP2, make_lo_kpipek, make_lo_kscdm
from pyscf.pbc.lpno.kpts2supcell import make_translation_symmetric_lo


def _canonical_kappa_kmp2(kmf, kappa):
    mp_ref = pbcmp.KMP2(kmf)
    nmo = mp_ref.nmo
    nocc = mp_ref.nocc
    nvir = nmo - nocc
    nkpts = mp_ref.nkpts
    kconserv = mp_ref.khelper.kconserv
    lov = _init_mp_df_eris(mp_ref)
    mo_e_o = [kmf.mo_energy[k][:nocc] for k in range(nkpts)]
    mo_e_v = [kmf.mo_energy[k][nocc:] for k in range(nkpts)]

    e_os = 0.0
    e_ss = 0.0
    oovv_ij = np.empty((nkpts, nocc, nocc, nvir, nvir), dtype=np.complex128)
    for ki in range(nkpts):
        for kj in range(nkpts):
            for ka in range(nkpts):
                kb = kconserv[ki, ka, kj]
                oovv_ij[ka] = (1.0 / nkpts) * lib.einsum(
                    'Lia,Ljb->iajb', lov[ki, ka], lov[kj, kb]).transpose(0, 2, 1, 3)
            for ka in range(nkpts):
                kb = kconserv[ki, ka, kj]
                eia = mo_e_v[ka][None, :] - mo_e_o[ki][:, None]
                ejb = mo_e_v[kb][None, :] - mo_e_o[kj][:, None]
                delta = lib.direct_sum('ia,jb->ijab', eia, ejb)
                weight = (1.0 - np.exp(-kappa * delta)) ** 2 / delta
                ed = -float(np.sum(np.abs(oovv_ij[ka]) ** 2 * weight))
                ex = float(np.sum(
                    np.conj(oovv_ij[ka]) * oovv_ij[kb].transpose(0, 1, 3, 2) * weight).real)
                e_os += ed
                e_ss += ed + ex
    e_os /= nkpts
    e_ss /= nkpts
    return e_os + e_ss, e_os, e_ss


class KappaKPNOMP2Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cell = gto.Cell(
            atom='Li 0 0 0; H 0.7 0.9 1.4',
            a=np.diag([3.4, 3.8, 4.2]),
            basis='gth-dzv',
            pseudo={'Li': 'gth-pade-q3', 'H': 'gth-pade'},
            verbose=0,
        ).build()
        cls.kmesh = [1, 1, 2]
        cls.kpts = cls.cell.make_kpts(cls.kmesh)
        cls.kmf = scf.KRHF(cls.cell, cls.kpts).density_fit().run()
        cls.lo_pm, _ = make_lo_kpipek(
            cls.cell, cls.kmf, cls.kpts, cls.kmesh, frozen_per_kpt=0)
        cls.lo_scdm, _ = make_lo_kscdm(
            cls.cell, cls.kmf, cls.kpts, cls.kmesh, frozen_per_kpt=0)
        cls.lo_trans = make_translation_symmetric_lo(
            cls.cell, cls.kmf, cls.kpts, cls.kmesh)
        cls.e_kmp2 = pbcmp.KMP2(cls.kmf).run().e_corr

    def _run_kpno(self, lo_coeff, osv_mode, kappa, full_domain=True, with_t2=True,
                  conv_tol=None):
        m = KPNOMP2(self.kmf, lo_coeff, kmesh=self.kmesh, kappa=kappa)
        m.pbc_osv_mode = osv_mode
        m.thresh_distpair = 0
        m.promote_screened_pairs = False
        if conv_tol is not None:
            m.conv_tol = conv_tol
        if full_domain:
            m.thresh_osv = 1e-9
            m.thresh_pno = 1e-9
            m.thresh_weakpair = 0
            m.thresh_foo = 0
            if osv_mode == 'pao':
                m.pbc_pao_domain_mode = 'full'
                m.pbc_pao_pair_screening = False
        else:
            m.thresh_osv = 1e-4
            m.thresh_pno = 1e-4
        m.kernel(with_t2=with_t2)
        return m

    def test_full_domain_matches_canonical_kappa_kmp2(self):
        kappa = 1.1
        e_ref, e_os_ref, e_ss_ref = _canonical_kappa_kmp2(self.kmf, kappa)
        self.assertLess(abs(e_ref), abs(self.e_kmp2))

        for osv_mode in ('refcell', 'pao'):
            with self.subTest(osv_mode=osv_mode):
                m = self._run_kpno(self.lo_pm, osv_mode, kappa=kappa, full_domain=True)
                self.assertTrue(m.converged)
                self.assertAlmostEqual(m.e_corr, e_ref, delta=1e-6)
                self.assertAlmostEqual(m.e_corr_os, e_os_ref, delta=1e-6)
                self.assertAlmostEqual(m.e_corr_ss, e_ss_ref, delta=1e-6)

    def test_large_kappa_recovers_unregularized_kpno_and_kmp2(self):
        for osv_mode in ('refcell', 'pao'):
            with self.subTest(osv_mode=osv_mode, regime='finite_pno'):
                m_unreg = self._run_kpno(
                    self.lo_pm, osv_mode, kappa=None, full_domain=False)
                m_large = self._run_kpno(
                    self.lo_pm, osv_mode, kappa=1e4, full_domain=False)
                self.assertTrue(m_large.converged)
                self.assertAlmostEqual(m_large.e_corr, m_unreg.e_corr, delta=1e-7)

            with self.subTest(osv_mode=osv_mode, regime='full_domain'):
                m_full = self._run_kpno(
                    self.lo_pm, osv_mode, kappa=1e4, full_domain=True)
                self.assertTrue(m_full.converged)
                self.assertAlmostEqual(m_full.e_corr, self.e_kmp2, delta=1e-6)

    def test_occupied_rotation_invariance_with_kappa(self):
        energies = [
            self._run_kpno(lo, 'refcell', kappa=1.1, full_domain=True).e_corr
            for lo in (self.lo_pm, self.lo_scdm, self.lo_trans)
        ]
        self.assertAlmostEqual(energies[0], energies[1], delta=1e-6)
        self.assertAlmostEqual(energies[0], energies[2], delta=1e-6)

    def test_with_t2_false_matches_with_t2_true(self):
        m_with = self._run_kpno(
            self.lo_pm, 'refcell', kappa=1.1, with_t2=True, conv_tol=1e-12)
        m_without = self._run_kpno(
            self.lo_pm, 'refcell', kappa=1.1, with_t2=False, conv_tol=1e-12)
        self.assertIsNotNone(m_with.t2)
        self.assertIsNone(m_without.t2)
        self.assertAlmostEqual(m_without.e_corr, m_with.e_corr, delta=1e-10)

    def test_invalid_kappa_raises(self):
        for bad_kappa in (0, -1.0, np.inf, np.nan, True):
            with self.subTest(kappa=bad_kappa):
                with self.assertRaises(ValueError):
                    KPNOMP2(self.kmf, self.lo_pm, kmesh=self.kmesh, kappa=bad_kappa)

    def test_empty_strong_pair_matches_unregularized(self):
        kmesh = [1, 1, 5]
        cell = gto.Cell(
            atom='He 0 0 0',
            a=np.eye(3) * 3.0,
            basis='gth-dzvp',
            pseudo='gth-pade',
            verbose=0,
        ).build()
        kpts = cell.make_kpts(kmesh)
        kmf = scf.KRHF(cell, kpts).density_fit().run()
        lo = make_translation_symmetric_lo(cell, kmf, kpts, kmesh)

        m_ref = KPNOMP2(kmf, lo, kmesh=kmesh)
        m_ref.thresh_osv = 1.0
        m_ref.kernel()
        ref_shapes = [t.shape for t in m_ref.t2.values()]
        self.assertEqual(ref_shapes, [(0, 0)])

        for thresh_osv, thresh_pno, kappa, with_t2 in (
            (1.0, 3e-7, 1.5, True),
            (1.0, 3e-7, 1.5, False),
            (1.0, None, 1.5, True),
            (1e-2, 3e-7, 0.01, True),
        ):
            with self.subTest(
                thresh_osv=thresh_osv, thresh_pno=thresh_pno, kappa=kappa, with_t2=with_t2
            ):
                m = KPNOMP2(kmf, lo, kmesh=kmesh, thresh_pno=thresh_pno, kappa=kappa)
                m.thresh_osv = thresh_osv
                m.kernel(with_t2=with_t2)
                self.assertTrue(m.converged)
                self.assertAlmostEqual(m.e_corr, m_ref.e_corr, delta=1e-12)
                if with_t2:
                    self.assertTrue(all(t.shape == (0, 0) for t in m.t2.values()))
                    if thresh_pno is not None:
                        self.assertEqual([t.shape for t in m.t2.values()], ref_shapes)
                else:
                    self.assertIsNone(m.t2)

    def test_mixed_empty_and_nonempty_strong_pairs(self):
        def run_case(kappa, with_t2):
            m = KPNOMP2(self.kmf, self.lo_pm, kmesh=self.kmesh, kappa=kappa)
            m.thresh_osv = 0.05
            m.thresh_distpair = 0
            m.promote_screened_pairs = False
            m.kernel(with_t2=with_t2)
            return m

        m_ref = run_case(kappa=None, with_t2=True)
        ref_shapes = {k: v.shape for k, v in m_ref.t2.items()}
        self.assertTrue(any(s == (0, 0) for s in ref_shapes.values()))
        self.assertTrue(any(s[0] > 0 for s in ref_shapes.values()))

        for with_t2 in (True, False):
            with self.subTest(with_t2=with_t2):
                m = run_case(kappa=1e4, with_t2=with_t2)
                self.assertTrue(m.converged)
                self.assertAlmostEqual(m.e_corr, m_ref.e_corr, delta=1e-12)
                if with_t2:
                    self.assertEqual({k: v.shape for k, v in m.t2.items()}, ref_shapes)
                else:
                    self.assertIsNone(m.t2)


if __name__ == '__main__':
    unittest.main()
