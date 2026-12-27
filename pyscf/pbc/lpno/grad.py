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

"""Numerical nuclear gradients of KPNOMP2 and kdOSVMP2 with frozen local domains."""

import tempfile

import numpy as np

from pyscf import __config__, lib
from pyscf.gto.mole import _length_in_au
from pyscf.lib import logger
from pyscf.pbc.lib import kpts as libkpts
from pyscf.pbc.lpno.kpts2supcell import real_lo_coeff

MIN_LO_OVERLAP = 0.9


def displace_cell(cell, coords):
    """Copy of ``cell`` with the atoms at ``coords`` (Bohr), the same lattice and no symmetry."""
    new = cell.set_geom_(np.asarray(coords) / _length_in_au(cell.unit), inplace=False)
    new.fractional = False
    new.space_group_symmetry = False
    new.symm_orb = new.irrep_id = None
    return new


def displace_df(with_df, cell):
    """Copy of ``with_df`` for ``cell`` that writes its integrals to a file of its own."""
    new = with_df.copy()
    new._cderi_to_save = tempfile.NamedTemporaryFile(dir=lib.param.TMPDIR)
    if isinstance(new._kpts, libkpts.KPoints):
        new._kpts = displace_kpts(new._kpts, cell)
    return new.reset(cell)


def displace_kpts(kpts, cell):
    """The full mesh of ``kpts`` for ``cell``, reduced by time-reversal symmetry only.

    A displacement breaks the space group, whose inversion may stand in for
    time reversal in ``kpts``.
    """
    return libkpts.make_kpts(cell, kpts=kpts.kpts, time_reversal_symmetry=True)


def _copy_cached(obj, cache):
    key = id(obj)
    if key not in cache:
        cache[key] = obj.copy()
    return cache[key]


def displace_scf(kmf, cell):
    """Copy of ``kmf`` for ``cell``, with nothing that a run could change shared with ``kmf``."""
    pairs = []
    dfs = {}
    rsjks = {}
    x2cs = {}
    grids = {}
    kpts_map = {}

    def get_kpts(kpts):
        key = id(kpts)
        if key not in kpts_map:
            kpts_map[key] = displace_kpts(kpts, cell)
        return kpts_map[key]

    def detach(obj):
        new = obj.copy()
        pairs.append((obj, new))
        new.with_df = _copy_cached(obj.with_df, dfs)
        if new.rsjk is not None:
            new.rsjk = _copy_cached(new.rsjk, rsjks)
        if getattr(new, 'with_x2c', None) is not None:
            new.with_x2c = _copy_cached(new.with_x2c, x2cs)
        for name in ('grids', 'nlcgrids'):
            grid = getattr(new, name, None)
            if grid is not None:
                setattr(new, name, _copy_cached(grid, grids))
        if getattr(obj, '_scf', None) is not None:
            new._scf = detach(obj._scf)
        if isinstance(obj.kpts, libkpts.KPoints):
            new.kpts = get_kpts(obj.kpts)
            new.use_ao_symmetry = False
        return new

    new = detach(kmf)
    new.reset(cell)
    for grid in grids.values():
        if hasattr(grid, 'cell'):
            grid.cell = cell
        grid.reset(cell)
    displaced_dfs = {}
    for orig, cur in pairs:
        df_key = id(orig.with_df)
        if df_key not in displaced_dfs:
            displaced_dfs[df_key] = displace_df(orig.with_df, cell)
        cur.with_df = displaced_dfs[df_key]
        if isinstance(orig.kpts, libkpts.KPoints):
            cur.kpts = get_kpts(orig.kpts)
        cur.cell = cell
        cur.mo_coeff = cur.mo_energy = cur.mo_occ = None
        cur.scf_summary = {}
        cur.chkfile = None
        cur.converged = False
    return new


def displace_mp(mp, kmf):
    """Copy of ``mp`` on the reference ``kmf``. Its LOs still have the coefficients of ``mp``."""
    new = mp.copy()
    new.lo_coeff = new._init_kpoint_reference(kmf, mp.lo_coeff, mp.kmesh)
    if mp.with_df is mp._kscf.with_df:
        new.with_df = new._kscf.with_df
    else:
        new.with_df = displace_df(mp.with_df, kmf.cell).build()
    if _nmo_k(new) != _nmo_k(mp):
        raise RuntimeError(
            'The displaced KSCF dropped another number of linearly dependent functions '
            f'({_nmo_k(new)} orbitals per k-point, {_nmo_k(mp)} at the reference). '
            'The energy jumps there. Use a basis set with fewer diffuse functions.')
    new.reset()
    new._reset_run_state()
    new.chkfile = None
    new.keep_pair_data = False
    return new


def _nmo_k(mp):
    return [len(e) for e in mp._kscf.mo_energy]


def project_lo_coeff(mp):
    """Orthonormal orbitals in the active occupied space of ``mp`` closest to ``mp.lo_coeff``.

    ``mp.lo_coeff`` holds the LOs of a nearby geometry. Their AO coefficients
    are projected on the active occupied Bloch orbitals at each k-point and
    symmetrically orthonormalized there. The result keeps the order, the signs
    and the cells of the LOs, and it is a smooth function of the geometry.
    """
    projected = []
    for lo, ovlp, (occ, _) in zip(np.sqrt(len(mp._kscf.kpts)) * mp._lo_ref_k(),
                                  mp._ovlp_k, mp._active_occ_k()):
        u, s, vh = np.linalg.svd(lib.dot(lib.dot(occ.conj().T, ovlp), lo))
        if s.min() < MIN_LO_OVERLAP:
            raise RuntimeError(
                f'The displaced occupied orbitals overlap with the reference LOs by {s.min():.3f} '
                'only. Use a smaller step, or freeze another set of core orbitals.')
        projected.append(lib.dot(occ, lib.dot(u, vh)))
    return _wannier(mp, projected)


def relocalize_lo_coeff(mp, conv_tol_grad):
    """Pipek-Mezey orbitals of ``mp`` in the maximum next to ``mp.lo_coeff``."""
    from pyscf.pbc.lo import kpipek

    cell, kpts = mp._kscf.cell, mp._kscf.kpts
    lo_k = np.sqrt(len(kpts)) * mp._lo_ref_k()
    mlo = kpipek.KPMReal(cell, lo_k, kpts)
    mlo.verbose = min(mp.verbose, logger.WARN)
    mlo.conv_tol = conv_tol_grad
    mlo.conv_tol_grad = conv_tol_grad
    mlo.init_guess = None
    mlo.kernel()
    localized = mlo.rotate_orb()
    overlap = min(np.diagonal(lib.dot(lib.dot(old.conj().T, ovlp), new)).real.min()
                  for old, ovlp, new in zip(lo_k, mp._ovlp_k, localized))
    if overlap < MIN_LO_OVERLAP:
        raise RuntimeError(
            f'Pipek-Mezey localization left the reference LOs (overlap {overlap:.3f}). Build the '
            'reference LOs with make_lo_kpipek, or set relocalize = False.')
    return _wannier(mp, localized)


def _wannier(mp, lo_k):
    phase = mp._k_phase()
    lo = lib.einsum('Rk,kmn,Tk->RmTn', phase, np.asarray(lo_k), phase.conj())
    return real_lo_coeff(lo.reshape(-1, mp.nlo), tol=1e-6)


class Gradients(lib.StreamObject):
    """Central-difference nuclear gradient of a KPNOMP2 or kdOSVMP2 energy.

    ``kernel()`` returns ``dE/dR``, the derivative of the HF plus correlation
    energy per unit cell, in Hartree/Bohr. An atom moves together with its
    images in every cell, and the lattice is fixed. Each of the 6 displaced
    geometries per atom takes a KSCF and a local MP2 run.

    Displaced runs repeat the truncation decisions of the reference run (see
    :class:`pyscf.pbc.lpno.frozen_spec.FrozenLocalSpec`), so the energy that is
    differentiated is a smooth function of the geometry. Their LOs are the
    reference LOs projected on the displaced occupied space. This holds for LOs
    of any origin, such as ``make_lo_kpipek`` and ``make_lo_kscdm``. The LOs are
    not localized again unless ``relocalize`` is set. The two choices give
    gradients that differ by the dependence of the truncation error on the LOs,
    which vanishes with tight thresholds.

    With ``dipole_mode = 'molecular'`` and distant pairs, the dipole estimate
    itself jumps where the closest image of a pair changes. Use 'ewald'.

    Args:
        mp : KPNOMP2 or kdOSVMP2 object
            Built from a k-point KRHF object. ``mp.kernel()`` is called if it has
            not run. ``mp`` and its KSCF object are not changed otherwise.

    Attributes:
        step : float
            Displacement in Bohr. Default 1e-3.
        frozen_domains : bool
            Repeat the truncation decisions of the reference run. Default
            True. If False, the thresholds of ``mp`` apply at every geometry.
        relocalize : bool
            Start from the projected LOs and maximize the Pipek-Mezey functional
            at every geometry. The LOs of ``mp`` must be Pipek-Mezey orbitals.
            Default False.
        atmlst : list of int
            Atoms to displace. Default None, all atoms of the unit cell.
        scf_conv_tol, scf_conv_tol_grad, conv_tol, lo_conv_tol_grad : float
            Convergence thresholds of the displaced KSCF energy, KSCF orbital
            gradient, local MP2 and Pipek-Mezey runs. The first three apply
            where they are tighter than those of ``mp``. An error ``d`` in an
            energy is an error of about ``d / step`` in the gradient, and the
            correlation energy is linear in the orbital error.
            Defaults 1e-11, 1e-9, 1e-11 and 1e-7.

    Saved results:
        de : (len(atmlst), 3) ndarray
        de_scf, de_corr : ndarray
            The HF and correlation parts of ``de``.

    Examples:

    >>> mp = KPNOMP2(kmf, lo_coeff, frozen=kfrozen).run()
    >>> de = Gradients(mp).kernel()
    """

    step = getattr(__config__, 'pbc_lpno_grad_step', 1e-3)
    frozen_domains = True
    relocalize = False
    scf_conv_tol = 1e-11
    scf_conv_tol_grad = 1e-9
    conv_tol = 1e-11
    lo_conv_tol_grad = 1e-7

    _keys = {'base', 'cell', 'step', 'frozen_domains', 'relocalize', 'atmlst', 'scf_conv_tol',
             'scf_conv_tol_grad', 'conv_tol', 'lo_conv_tol_grad', 'de', 'de_scf', 'de_corr'}

    def __init__(self, mp):
        self.base = mp
        self.cell = mp._kscf_input.cell
        self.stdout = mp.stdout
        self.verbose = mp.verbose
        self.atmlst = None
        self._reset_results()

    def _reset_results(self):
        self.de = None
        self.de_scf = None
        self.de_corr = None

    def check_sanity(self):
        lib.StreamObject.check_sanity(self)
        mp = self.base
        if not mp._kscf_input.istype('KRHF') or mp._kscf_input.istype('KohnShamDFT'):
            raise NotImplementedError('Numerical gradients need a KRHF reference.')
        if not mp._kspace_reference or mp.has_overridden_orbitals():
            raise NotImplementedError(
                'Numerical gradients cannot repeat a supercell SCF object, orbitals or orbital '
                'energies given by the user at another geometry.')
        if not mp._kscf_input.converged:
            raise RuntimeError('The KSCF reference is not converged.')
        if not self.step > 0:
            raise ValueError(f'step must be positive, got {self.step}.')
        return self

    def dump_flags(self, verbose=None):
        log = logger.new_logger(self, verbose)
        log.info('\n')
        log.info('******** %s for %s ********', self.__class__, self.base.__class__)
        for name in ('step', 'frozen_domains', 'relocalize', 'scf_conv_tol', 'scf_conv_tol_grad',
                     'conv_tol'):
            log.info('%s = %s', name, getattr(self, name))
        return self

    def _quiet(self):
        return self.verbose if self.verbose >= logger.DEBUG else min(self.verbose, logger.WARN)

    def make_displaced_scf(self, coords, dm0=None):
        """Converged KSCF object with the atoms at ``coords`` (Bohr).

        ``dm0`` is a density matrix on the full k-point mesh.
        """
        ref = self.base._kscf_input
        cell = displace_cell(self.cell, coords)
        cell.verbose = self._quiet()
        kmf = displace_scf(ref, cell)
        kmf.verbose = kmf.with_df.verbose = cell.verbose
        kmf.conv_tol = min(ref.conv_tol, self.scf_conv_tol)
        kmf.conv_tol_grad = min(ref.conv_tol_grad or np.inf, self.scf_conv_tol_grad)
        if dm0 is not None and isinstance(kmf.kpts, libkpts.KPoints):
            dm0 = np.asarray(dm0)[kmf.kpts.ibz2bz]
        kmf.kernel(dm0=dm0)
        if not kmf.converged:
            raise RuntimeError('A displaced KSCF run did not converge.')
        return kmf

    def make_displaced_mp(self, kmf, frozen_spec=None):
        """Local MP2 object on ``kmf`` with LOs that follow the reference LOs."""
        mp = displace_mp(self.base, kmf)
        mp.verbose = self._quiet()
        mp.conv_tol = min(self.base.conv_tol, self.conv_tol)
        mp.frozen_spec = frozen_spec
        mp.lo_coeff = project_lo_coeff(mp)
        if self.relocalize:
            mp.lo_coeff = relocalize_lo_coeff(mp, self.lo_conv_tol_grad)
        return mp

    def get_energies(self, coords, dm0=None, frozen_spec=None):
        """HF and correlation energy per unit cell with the atoms at ``coords`` (Bohr)."""
        mp = self.make_displaced_mp(self.make_displaced_scf(coords, dm0), frozen_spec)
        mp.kernel(with_t2=False)
        if not mp.converged:
            raise RuntimeError('A displaced local MP2 run did not converge.')
        return np.array((mp.e_hf, mp.e_corr))

    def kernel(self, atmlst=None):
        log = logger.new_logger(self)
        cput0 = (logger.process_clock(), logger.perf_counter())
        self._reset_results()
        self.check_sanity()
        self.dump_flags()

        mp = self.base
        if mp.e_corr is None:
            mp.kernel()
        if not mp.converged:
            raise RuntimeError('The reference local MP2 run is not converged.')
        frozen_spec = mp.export_frozen_spec() if self.frozen_domains else mp.frozen_spec
        dm0 = np.asarray(mp._kscf.make_rdm1())
        coords = self.cell.atom_coords()
        if atmlst is None:
            atmlst = range(len(coords)) if self.atmlst is None else self.atmlst

        de = np.empty((len(atmlst), 3, 2))
        for n, ia in enumerate(atmlst):
            for x in range(3):
                e_plus, e_minus = (
                    self.get_energies(displace_atom(coords, ia, x, h), dm0, frozen_spec)
                    for h in (self.step, -self.step))
                de[n, x] = (e_plus - e_minus) / (2 * self.step)
                log.info('atom %d %s  dE(HF)= %.9f  dE(corr)= %.9f', ia, 'xyz'[x], *de[n, x])
        self.de_scf, self.de_corr = de[:, :, 0], de[:, :, 1]
        self.de = self.de_scf + self.de_corr

        log.note('--------------- %s numerical gradients (Ha/Bohr) ---------------',
                 mp.__class__.__name__)
        log.note('         x                y                z')
        for ia, row in zip(atmlst, self.de):
            log.note('%d %s  %15.9f  %15.9f  %15.9f', ia, self.cell.atom_symbol(ia), *row)
        log.timer('%s numerical gradients' % mp.__class__.__name__, *cput0)
        return self.de


def displace_atom(coords, ia, x, h):
    """Copy of ``coords`` with component ``x`` of atom ``ia`` shifted by ``h``."""
    coords = np.array(coords)
    coords[ia, x] += h
    return coords
