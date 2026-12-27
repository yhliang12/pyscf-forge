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

"""Real E2E checks for frozen-domain numerical Gradients and FrozenLocalSpec."""
import unittest
import numpy as np

from pyscf.pbc import dft, gto, scf, mp as pbcmp
from pyscf.pbc.lpno import (
    FrozenLocalSpec,
    Gradients,
    KPNOMP2,
    kdOSVMP2,
    make_lo_kpipek,
    make_lo_kscdm,
)
from pyscf.pbc.lpno.grad import displace_atom, displace_cell, displace_scf, project_lo_coeff
from pyscf.pbc.lpno.kpts2supcell import make_translation_symmetric_lo


def _build_displaced_cell(ref_cell, ia, axis, shift_bohr):
    coords_bohr = ref_cell.atom_coords().copy()
    coords_bohr[ia, axis] += shift_bohr
    atoms = [
        (ref_cell.atom_symbol(i), tuple(coords_bohr[i]))
        for i in range(ref_cell.natm)
    ]
    return gto.Cell(
        atom=atoms,
        unit='B',
        a=ref_cell.lattice_vectors(),
        basis=ref_cell.basis,
        pseudo=ref_cell.pseudo,
        verbose=0,
    ).build()


def _canonical_kmp2_fd_grad(cell, kmesh, atmlst, step=1e-3):
    de = np.empty((len(atmlst), 3))
    for n, ia in enumerate(atmlst):
        for axis in range(3):
            energies = []
            for h in (step, -step):
                cell_d = _build_displaced_cell(cell, ia, axis, h)
                kpts_d = cell_d.make_kpts(kmesh)
                kmf_d = scf.KRHF(cell_d, kpts_d).density_fit(auxbasis='weigend')
                kmf_d.conv_tol = 1e-11
                kmf_d.conv_tol_grad = 1e-9
                kmf_d.kernel()
                e_corr = pbcmp.KMP2(kmf_d).run().e_corr
                energies.append(kmf_d.e_tot + e_corr)
            de[n, axis] = (energies[0] - energies[1]) / (2.0 * step)
    return de


def _direct_frozen_spec_fd_component(ref_mp, ia, axis, step=1e-3):
    spec = ref_mp.export_frozen_spec()
    cell = ref_mp._kscf_input.cell
    kmesh = ref_mp.kmesh
    energies = []
    for h in (step, -step):
        cell_d = _build_displaced_cell(cell, ia, axis, h)
        kpts_d = cell_d.make_kpts(kmesh, time_reversal_symmetry=True)
        kmf_d = scf.KRHF(cell_d, kpts_d).density_fit(auxbasis='weigend')
        kmf_d.conv_tol = 1e-11
        kmf_d.conv_tol_grad = 1e-9
        kmf_d.kernel()
        mp_d = ref_mp.__class__(kmf_d, ref_mp.lo_coeff, kmesh=kmesh)
        mp_d.pbc_osv_mode = ref_mp.pbc_osv_mode
        mp_d.pbc_pao_domain_mode = ref_mp.pbc_pao_domain_mode
        mp_d.pbc_pao_pair_screening = ref_mp.pbc_pao_pair_screening
        mp_d.conv_tol = 1e-11
        mp_d.frozen_spec = spec
        mp_d.lo_coeff = project_lo_coeff(mp_d)
        mp_d.kernel(with_t2=False)
        energies.append(mp_d.e_hf + mp_d.e_corr)
    return (energies[0] - energies[1]) / (2.0 * step)


class FrozenSpecAndGradientsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cell = gto.Cell(
            atom='H 0 0 0; H 0.2 0.15 0.9',
            a=np.diag([3.0, 3.0, 3.2]),
            basis='gth-dzv',
            pseudo='gth-pade',
            verbose=0,
        ).build()
        cls.kmesh = [1, 1, 2]
        cls.kpts_trs = cls.cell.make_kpts(cls.kmesh, time_reversal_symmetry=True)
        cls.kmf_trs = scf.KRHF(cls.cell, cls.kpts_trs).density_fit(
            auxbasis='weigend').run()
        cls.lo_trs, _ = make_lo_kscdm(
            cls.cell, cls.kmf_trs, cls.kpts_trs, cls.kmesh, frozen_per_kpt=0)
        cls.de_kmp2_atom0 = _canonical_kmp2_fd_grad(
            cls.cell, cls.kmesh, atmlst=[0])

    def _make_driver(self, cls, osv_mode, full_domain=False, pao_domain_mode='full'):
        m = cls(self.kmf_trs, self.lo_trs, kmesh=self.kmesh)
        m.pbc_osv_mode = osv_mode
        if osv_mode == 'pao':
            m.pbc_pao_domain_mode = pao_domain_mode
            if full_domain:
                m.pbc_pao_pair_screening = False
        if full_domain:
            m.thresh_osv = 1e-9
            m.thresh_distpair = 0
            if cls is KPNOMP2:
                m.thresh_pno = 1e-9
        else:
            m.thresh_osv = 1e-4
            if cls is KPNOMP2:
                m.thresh_pno = 1e-4
        return m

    def test_frozen_spec_replay_reproduces_reference_energy(self):
        for cls in (KPNOMP2, kdOSVMP2):
            for osv_mode in ('refcell', 'pao'):
                with self.subTest(cls=cls.__name__, osv_mode=osv_mode):
                    ref = self._make_driver(
                        cls, osv_mode, full_domain=False, pao_domain_mode='bp')
                    ref.kernel()
                    spec = ref.export_frozen_spec()
                    self.assertIsInstance(spec, FrozenLocalSpec)

                    replay = cls(self.kmf_trs, self.lo_trs, kmesh=self.kmesh)
                    replay.pbc_osv_mode = osv_mode
                    replay.thresh_osv = 1e-1
                    replay.thresh_distpair = 1e-1
                    replay.thresh_foo = 1e-1
                    if cls is KPNOMP2:
                        replay.thresh_pno = 1e-1
                    replay.frozen_spec = spec
                    replay.kernel()
                    self.assertAlmostEqual(replay.e_corr, ref.e_corr, delta=1e-12)

    def test_frozen_spec_replay_covers_weak_distant_promoted_and_foo_masks(self):
        cell_he = gto.Cell(
            atom='He 0 0 0',
            a=np.eye(3) * 3.0,
            basis='gth-dzvp',
            pseudo='gth-pade',
            verbose=0,
        ).build()
        kmesh_he = [1, 1, 5]
        kpts_he = cell_he.make_kpts(kmesh_he)
        kmf_he = scf.KRHF(cell_he, kpts_he).density_fit().run()
        lo_he = make_translation_symmetric_lo(cell_he, kmf_he, kpts_he, kmesh_he)

        for cls in (KPNOMP2, kdOSVMP2):
            for osv_mode in ('refcell', 'pao'):
                with self.subTest(cls=cls.__name__, osv_mode=osv_mode):
                    ref = cls(kmf_he, lo_he, kmesh=kmesh_he)
                    ref.pbc_osv_mode = osv_mode
                    if osv_mode == 'pao':
                        ref.pbc_pao_pair_screening = True
                    ref.thresh_distpair = 7e-6
                    ref.thresh_foo = 1e-4
                    if cls is KPNOMP2:
                        ref.thresh_weakpair = 1e-4
                    ref.kernel()
                    spec = ref.export_frozen_spec()

                    self.assertTrue(spec.mask_dist.any())
                    self.assertTrue(spec.mask_foo.any())
                    self.assertFalse(spec.mask_foo.all())
                    if cls is KPNOMP2:
                        self.assertTrue(spec.mask_weak.any())
                        self.assertTrue(spec.mask_promoted.any())

                    replay = cls(kmf_he, lo_he, kmesh=kmesh_he)
                    replay.pbc_osv_mode = osv_mode
                    replay.thresh_osv = 1e-1
                    replay.thresh_distpair = 1e-1
                    replay.thresh_foo = 1e-1
                    if cls is KPNOMP2:
                        replay.thresh_pno = 1e-1
                        replay.thresh_weakpair = 1e-1
                    replay.frozen_spec = spec
                    replay.kernel()
                    self.assertAlmostEqual(replay.e_corr, ref.e_corr, delta=1e-12)

    def test_frozen_spec_check_rejects_mismatched_drivers(self):
        kpno_ref = self._make_driver(KPNOMP2, 'refcell').run()
        kpno_pao = self._make_driver(KPNOMP2, 'pao').run()
        kdosv_ref = self._make_driver(kdOSVMP2, 'refcell').run()
        spec_kpno_ref = kpno_ref.export_frozen_spec()
        spec_kpno_pao = kpno_pao.export_frozen_spec()
        spec_kdosv_ref = kdosv_ref.export_frozen_spec()

        with self.assertRaises(ValueError):
            spec_kpno_ref.check(kdosv_ref)
        with self.assertRaises(ValueError):
            spec_kdosv_ref.check(kpno_ref)
        with self.assertRaises(ValueError):
            spec_kpno_ref.check(kpno_pao)
        with self.assertRaises(ValueError):
            spec_kpno_pao.check(kpno_ref)

        no_pno = self._make_driver(KPNOMP2, 'refcell')
        no_pno.thresh_pno = None
        with self.assertRaises(ValueError):
            spec_kpno_ref.check(no_pno)

        diag_comp = self._make_driver(KPNOMP2, 'refcell')
        diag_comp.compress_diagpair = True
        with self.assertRaises(ValueError):
            spec_kpno_ref.check(diag_comp)

        coupled = self._make_driver(KPNOMP2, 'refcell')
        coupled.thresh_coupling = 1e-4
        with self.assertRaises(NotImplementedError):
            spec_kpno_ref.check(coupled)

        kmesh_gamma = [1, 1, 1]
        kpts_gamma = self.cell.make_kpts(kmesh_gamma)
        kmf_gamma = scf.KRHF(self.cell, kpts_gamma).density_fit(
            auxbasis='weigend').run()
        lo_gamma, _ = make_lo_kscdm(
            self.cell, kmf_gamma, kpts_gamma, kmesh_gamma, frozen_per_kpt=0)
        mp_gamma = KPNOMP2(kmf_gamma, lo_gamma, kmesh=kmesh_gamma)
        with self.assertRaises(ValueError):
            spec_kpno_ref.check(mp_gamma)

        cell_szv = gto.Cell(
            atom='H 0 0 0; H 0.2 0.15 0.9',
            a=np.diag([3.0, 3.0, 3.2]),
            basis='gth-szv',
            pseudo='gth-pade',
            verbose=0,
        ).build()
        kpts_szv = cell_szv.make_kpts(self.kmesh, time_reversal_symmetry=True)
        kmf_szv = scf.KRHF(cell_szv, kpts_szv).density_fit(
            auxbasis='weigend').run()
        lo_szv, _ = make_lo_kscdm(
            cell_szv, kmf_szv, kpts_szv, self.kmesh, frozen_per_kpt=0)
        mp_szv_pao = KPNOMP2(kmf_szv, lo_szv, kmesh=self.kmesh)
        mp_szv_pao.pbc_osv_mode = 'pao'
        with self.assertRaises(ValueError):
            spec_kpno_pao.check(mp_szv_pao)

    def test_translational_sum_rule_and_kmp2_parity(self):
        kpno_full = self._make_driver(KPNOMP2, 'refcell', full_domain=True).run()
        de_kpno_ref = Gradients(kpno_full).kernel()
        self.assertGreater(np.linalg.norm(de_kpno_ref), 1e-2)
        self.assertLess(np.max(np.abs(de_kpno_ref.sum(axis=0))), 1e-7)
        np.testing.assert_allclose(
            de_kpno_ref[0], self.de_kmp2_atom0[0], rtol=0, atol=1e-5)

        kdosv_pao = self._make_driver(kdOSVMP2, 'pao', full_domain=True).run()
        de_kdosv_pao = Gradients(kdosv_pao).kernel()
        self.assertLess(np.max(np.abs(de_kdosv_pao.sum(axis=0))), 1e-7)
        np.testing.assert_allclose(
            de_kdosv_pao[0], self.de_kmp2_atom0[0], rtol=0, atol=1e-5)

        kpno_pao_trunc = self._make_driver(
            KPNOMP2, 'pao', full_domain=False, pao_domain_mode='bp').run()
        de_kpno_pao_trunc = Gradients(kpno_pao_trunc).kernel()
        self.assertGreater(np.linalg.norm(de_kpno_pao_trunc), 1e-2)
        self.assertLess(np.max(np.abs(de_kpno_pao_trunc.sum(axis=0))), 1e-7)
        de_direct_z = _direct_frozen_spec_fd_component(kpno_pao_trunc, ia=0, axis=2)
        self.assertAlmostEqual(de_kpno_pao_trunc[0, 2], de_direct_z, delta=1e-7)

    def test_newton_gradient_parity_and_non_mutation(self):
        ref = scf.KRHF(self.cell, self.kpts_trs).density_fit(auxbasis='weigend')
        ref.conv_tol = 1e-11
        ref.kernel()
        lo_ref, _ = make_lo_kscdm(
            self.cell, ref, self.kpts_trs, self.kmesh, frozen_per_kpt=0)
        de_plain = Gradients(KPNOMP2(ref, lo_ref, kmesh=self.kmesh)).kernel(atmlst=[0])

        base = scf.KRHF(self.cell, self.kpts_trs).density_fit(auxbasis='weigend')
        kmf_n = base.newton()
        kmf_n.conv_tol = 1e-11
        kmf_n.kernel()
        dm0 = kmf_n.make_rdm1()
        e_base_before = base.energy_tot(dm0)
        coords_before = self.cell.atom_coords().copy()
        lo_n, _ = make_lo_kscdm(
            self.cell, kmf_n, self.kpts_trs, self.kmesh, frozen_per_kpt=0)
        de_newton = Gradients(KPNOMP2(kmf_n, lo_n, kmesh=self.kmesh)).kernel(atmlst=[0])

        self.assertIs(kmf_n.cell, self.cell)
        self.assertIs(kmf_n._scf.cell, self.cell)
        self.assertIs(kmf_n.with_df.cell, self.cell)
        self.assertIs(kmf_n._scf.with_df.cell, self.cell)
        np.testing.assert_allclose(kmf_n._scf.cell.atom_coords(), coords_before, atol=1e-14)
        self.assertAlmostEqual(base.energy_tot(dm0), e_base_before, delta=1e-12)
        np.testing.assert_allclose(de_newton, de_plain, rtol=0, atol=1e-7)

    def test_sfx2c1e_gradient_parity_and_non_mutation(self):
        cell_lih = gto.Cell(
            atom='Li 0 0 0; H 1.85 2.042 2.042',
            a='0 2.042 2.042; 2.042 0 2.042; 2.042 2.042 0',
            basis='sto-3g',
            verbose=0,
        ).build()
        kmesh = [1, 1, 2]
        kpts = cell_lih.make_kpts(kmesh)

        kmf_x = scf.KRHF(cell_lih, kpts).density_fit().sfx2c1e()
        kmf_x.conv_tol = 1e-11
        kmf_x.kernel()
        h0_x2c = np.asarray(kmf_x.with_x2c.get_hcore(kpts=kpts))
        h0_scf = np.asarray(kmf_x.get_hcore())
        coords_before = cell_lih.atom_coords().copy()
        lo_x, frozen_x = make_lo_kpipek(cell_lih, kmf_x, kpts, kmesh, frozen_per_kpt=1)
        mp_x = KPNOMP2(kmf_x, lo_x, frozen=frozen_x, kmesh=kmesh).run()
        g_x = Gradients(mp_x)
        g_x.step = 1e-2
        de_x = g_x.kernel(atmlst=[1])

        self.assertGreater(np.linalg.norm(de_x), 1e-3)
        self.assertIs(kmf_x.with_x2c.cell, kmf_x.cell)
        np.testing.assert_allclose(kmf_x.with_x2c.cell.atom_coords(), coords_before, atol=1e-14)
        np.testing.assert_allclose(
            np.asarray(kmf_x.with_x2c.get_hcore(kpts=kpts)), h0_x2c, rtol=0, atol=1e-12)
        np.testing.assert_allclose(np.asarray(kmf_x.get_hcore()), h0_scf, rtol=0, atol=1e-12)

        kmf_xn = scf.KRHF(cell_lih, kpts).density_fit().sfx2c1e().newton()
        kmf_xn.conv_tol = 1e-11
        kmf_xn.kernel()
        lo_xn, frozen_xn = make_lo_kpipek(cell_lih, kmf_xn, kpts, kmesh, frozen_per_kpt=1)
        mp_xn = KPNOMP2(kmf_xn, lo_xn, frozen=frozen_xn, kmesh=kmesh).run()
        g_xn = Gradients(mp_xn)
        g_xn.step = 1e-2
        g_xn.scf_conv_tol_grad = 1e-6
        de_xn = g_xn.kernel(atmlst=[1])

        self.assertIs(kmf_xn.with_x2c.cell, cell_lih)
        self.assertIs(kmf_xn._scf.with_x2c.cell, cell_lih)
        self.assertIs(kmf_xn._scf.cell, cell_lih)
        self.assertIs(kmf_xn._scf.with_df.cell, cell_lih)
        np.testing.assert_allclose(de_xn, de_x, rtol=0, atol=1e-7)

    def test_krks_displace_scf_gradient_parity_and_non_mutation(self):
        cell_h2 = gto.Cell(
            atom='H 0 0 0; H 0 0 0.9',
            a=np.diag([3.0, 3.0, 3.2]),
            basis='gth-szv',
            pseudo='gth-pade',
            verbose=0,
        ).build()
        kmesh = [1, 1, 2]
        kpts = cell_h2.make_kpts(kmesh)
        kmf = dft.KRKS(cell_h2, kpts).density_fit(auxbasis='weigend')
        kmf.xc = 'PBE'
        kmf.conv_tol = 1e-11
        kmf.kernel()
        coords_before = kmf.grids.coords.copy()
        weights_before = kmf.grids.weights.copy()

        step = 1e-3
        e_disp = []
        e_fresh = []
        for h in (step, -step):
            cell_d = displace_cell(cell_h2, displace_atom(cell_h2.atom_coords(), 0, 2, h))
            kmf_d = displace_scf(kmf, cell_d)
            kmf_d.conv_tol = 1e-11
            kmf_d.kernel()
            self.assertTrue(kmf_d.converged)
            self.assertIsNot(kmf_d.grids, kmf.grids)
            self.assertIsNot(kmf_d.nlcgrids, kmf.nlcgrids)
            self.assertIs(kmf_d.grids.cell, cell_d)
            self.assertIs(kmf_d.grids.mol, cell_d)
            self.assertIs(kmf_d.nlcgrids.cell, cell_d)
            self.assertIs(kmf_d.nlcgrids.mol, cell_d)
            e_disp.append(kmf_d.e_tot)

            fresh = dft.KRKS(cell_d, cell_d.make_kpts(kmesh)).density_fit(auxbasis='weigend')
            fresh.xc = 'PBE'
            fresh.conv_tol = 1e-11
            fresh.kernel()
            e_fresh.append(fresh.e_tot)

        g_disp = (e_disp[0] - e_disp[1]) / (2.0 * step)
        g_fresh = (e_fresh[0] - e_fresh[1]) / (2.0 * step)
        self.assertGreater(abs(g_fresh), 1e-3)
        self.assertAlmostEqual(g_disp, g_fresh, delta=1e-8)
        self.assertIs(kmf.grids.cell, cell_h2)
        self.assertIs(kmf.grids.mol, cell_h2)
        self.assertIs(kmf.nlcgrids.cell, cell_h2)
        self.assertIs(kmf.nlcgrids.mol, cell_h2)
        np.testing.assert_array_equal(kmf.grids.coords, coords_before)
        np.testing.assert_array_equal(kmf.grids.weights, weights_before)


class SpaceGroupGradientsTest(unittest.TestCase):
    def _check_space_group_gradient(self, kmesh, expect_sg_smaller_than_trs):
        cell = gto.Cell(
            atom='H 0 0 0; H 0 0 0.9',
            a=np.diag([3.0, 3.0, 3.2]),
            basis='gth-dzv',
            pseudo='gth-pade',
            space_group_symmetry=True,
            symmorphic=False,
            verbose=0,
        ).build()
        kpts_sg = cell.make_kpts(
            kmesh, space_group_symmetry=True, time_reversal_symmetry=True)
        kpts_trs = cell.make_kpts(kmesh, time_reversal_symmetry=True)
        self.assertLess(kpts_sg.nkpts_ibz, kpts_sg.nkpts)
        if expect_sg_smaller_than_trs:
            self.assertLess(kpts_sg.nkpts_ibz, kpts_trs.nkpts_ibz)
        else:
            self.assertLess(kpts_trs.nkpts_ibz, kpts_trs.nkpts)

        kmf_sg = scf.KRHF(cell, kpts_sg).density_fit(auxbasis='weigend').run()
        kmf_trs = scf.KRHF(cell, kpts_trs).density_fit(auxbasis='weigend').run()
        lo, _ = make_lo_kscdm(cell, kmf_trs, kpts_trs, kmesh, frozen_per_kpt=0)

        mp_sg = KPNOMP2(kmf_sg, lo, kmesh=kmesh).run()
        mp_trs = KPNOMP2(kmf_trs, lo, kmesh=kmesh).run()

        de_sg = Gradients(mp_sg).kernel(atmlst=[0])
        self.assertGreater(abs(de_sg[0, 2]), 1e-3)
        self.assertLess(abs(de_sg[0, 0]), 1e-8)
        self.assertLess(abs(de_sg[0, 1]), 1e-8)

        de_trs_z = _direct_frozen_spec_fd_component(mp_trs, ia=0, axis=2)
        self.assertAlmostEqual(de_sg[0, 2], de_trs_z, delta=1e-7)

    def test_space_group_kpoints_gradient_matches_trs(self):
        for kmesh, expect_sg_lt_trs in (([2, 2, 1], True), ([3, 1, 1], False)):
            with self.subTest(kmesh=kmesh):
                self._check_space_group_gradient(kmesh, expect_sg_lt_trs)

    def test_space_group_make_displaced_scf_default_dm0(self):
        cell = gto.Cell(
            atom='H 0 0 0; H 0 0 0.9',
            a=np.diag([3.0, 3.0, 3.2]),
            basis='gth-dzv',
            pseudo='gth-pade',
            space_group_symmetry=True,
            symmorphic=False,
            verbose=0,
        ).build()
        kmesh = [2, 2, 1]
        kpts_sg = cell.make_kpts(
            kmesh, space_group_symmetry=True, time_reversal_symmetry=True)
        kpts_trs = cell.make_kpts(kmesh, time_reversal_symmetry=True)
        kmf_sg = scf.KRHF(cell, kpts_sg).density_fit(auxbasis='weigend').run()
        kmf_trs = scf.KRHF(cell, kpts_trs).density_fit(auxbasis='weigend').run()
        lo, _ = make_lo_kscdm(cell, kmf_trs, kpts_trs, kmesh, frozen_per_kpt=0)

        mp_sg = KPNOMP2(kmf_sg, lo, kmesh=kmesh).run()
        grad = Gradients(mp_sg)
        coords_disp = cell.atom_coords().copy()
        coords_disp[0, 2] += 1e-3
        dm0 = np.asarray(mp_sg._kscf.make_rdm1())

        kmf_none = grad.make_displaced_scf(coords_disp)
        kmf_dm0 = grad.make_displaced_scf(coords_disp, dm0)
        self.assertLess(kmf_sg.kpts.nkpts_ibz, kmf_none.kpts.nkpts_ibz)
        self.assertTrue(kmf_none.converged)
        self.assertAlmostEqual(kmf_none.e_tot, kmf_dm0.e_tot, delta=1e-10)

        e_none = grad.get_energies(coords_disp)
        e_dm0 = grad.get_energies(coords_disp, dm0, mp_sg.export_frozen_spec())
        np.testing.assert_allclose(e_none, e_dm0, rtol=0, atol=1e-9)


if __name__ == '__main__':
    unittest.main()
