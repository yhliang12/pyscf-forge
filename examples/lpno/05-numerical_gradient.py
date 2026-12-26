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

"""Numerical nuclear gradient of KPNO-MP2 for LiH with a displaced H atom on a 1x1x2 k-mesh.

The displaced runs repeat the pair classes and domain sizes of the reference
run, so a small step does not meet the jumps of the truncation thresholds.
"""
import os
import numpy as np
from pyscf.pbc import gto, scf
from pyscf.pbc.lpno import Gradients, KPNOMP2, make_lo_kpipek

geom = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'geometries')
cell = gto.Cell()
cell.atom = os.path.join(geom, 'LiH.xyz')
cell.a = np.loadtxt(os.path.join(geom, 'LiH.alat'))
cell.basis = 'pobtzvp'
cell.precision = 1e-10
cell.build()
coords = cell.atom_coords(unit='Angstrom')
coords[1] += (-0.10, 0.05, 0.08)
cell.set_geom_(coords)

kmesh = [1, 1, 2]
kpts = cell.make_kpts(kmesh)
kmf = scf.KRHF(cell, kpts).density_fit(auxbasis='weigend').run(conv_tol=1e-10)
lo_coeff, kfrozen = make_lo_kpipek(cell, kmf, kpts, kmesh, frozen_per_kpt=1)
mp = KPNOMP2(kmf, lo_coeff, frozen=kfrozen, kmesh=kmesh).run()

g = Gradients(mp)
g.step = 1e-3
de = g.kernel()
print('dE_tot/dR (Ha/Bohr)')
print(de)
print('dE_corr/dR (Ha/Bohr)')
print(g.de_corr)

spec = mp.export_frozen_spec()
print(f'{np.count_nonzero(spec.mask_strong)} strong, {np.count_nonzero(spec.mask_weak)} weak and '
      f'{np.count_nonzero(spec.mask_dist)} distant pairs, OSVs per LO {spec.nosv}')
