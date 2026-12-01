import numpy as np

from pyscf import tdscf, symm
from pyscf.scf import hf_symm
from pyscf.tdscf.rhf import _analyze_wfnsym
from pyscf.data.nist import HARTREE2EV

np.set_printoptions(precision=12)

def RPA_calc(myhf, NROOTS=10):

    mol = myhf.mol
    orbsym = hf_symm.get_orbsym(mol, myhf.mo_coeff)

    x_sym = symm.direct_prod(orbsym[myhf.mo_occ == 2], orbsym[myhf.mo_occ == 0], mol.groupname)

    def calculate(singlet):
        td = tdscf.TDHF(myhf)
        td.nstates = NROOTS
        td.singlet = singlet
        td.kernel()

        energies = np.asarray(td.e.real) * HARTREE2EV

        labels = [_analyze_wfnsym(td, x_sym, x) for x,_ in td.xy]

        order = np.argsort(energies)

        return energies[order], [labels[i] for i in order]

    singlets, singlet_sym = calculate(True)
    triplets, triplet_sym = calculate(False)

    return singlets, triplets, singlet_sym, triplet_sym