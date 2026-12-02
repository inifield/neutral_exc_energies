import numpy as np

from pyscf import tdscf, symm, gto
from pyscf.scf import hf_symm
from pyscf.tdscf.rhf import _analyze_wfnsym
from pyscf.data.nist import HARTREE2EV

np.set_printoptions(precision=12)

# def RPA_calc(myhf, NROOTS=10):

#     mol = myhf.mol
#     orbsym = hf_symm.get_orbsym(mol, myhf.mo_coeff)

#     x_sym = symm.direct_prod(orbsym[myhf.mo_occ == 2], orbsym[myhf.mo_occ == 0], mol.groupname)

#     def calculate(singlet):
#         td = tdscf.TDHF(myhf)
#         td.nstates = NROOTS
#         td.singlet = singlet
#         td.kernel()

#         energies = np.asarray(td.e.real) * HARTREE2EV

#         labels = [_analyze_wfnsym(td, x_sym, x) for x,_ in td.xy]

#         order = np.argsort(energies)

#         return energies[order], [labels[i] for i in order]

#     singlets, singlet_sym = calculate(True)
#     triplets, triplet_sym = calculate(False)

#     return singlets, triplets, singlet_sym, triplet_sym



def RPA_calc(myhf, NROOTS=10):

    # Original symmetry-disabled HF reference
    mol = myhf.mol

    # Build separate molecule with symmetry enabled
    mol_sym = gto.M(
        atom=mol.atom,
        basis=mol.basis,
        charge=mol.charge,
        spin=mol.spin,
        unit=mol.unit,
        symmetry=True,
        verbose=0
    )

    # Label HF molecular orbitals by symmetry
    orbsym = symm.label_orb_symm(
        mol_sym,
        mol_sym.irrep_id,
        mol_sym.symm_orb,
        myhf.mo_coeff
    )

    # Occupied and virtual orbital symmetries
    occ_mask = myhf.mo_occ > 0
    vir_mask = ~occ_mask

    occ_sym = orbsym[occ_mask]
    vir_sym = orbsym[vir_mask]

    # Direct products for Abelian irreps
    excitation_sym = (occ_sym[:, None] ^ vir_sym[None, :]).ravel()

    def calculate(singlet):

        td = tdscf.TDHF(myhf)
        td.singlet = singlet
        td.nstates = NROOTS
        td.kernel()

        energies = np.asarray(td.e.real) * HARTREE2EV

        labels = []

        for X, Y in td.xy:

            # Identify symmetry contributions
            weights = (
                np.abs(X.ravel())**2
                + np.abs(Y.ravel())**2
            )

            symmetry_weights = {}

            for irrep in np.unique(excitation_sym):
                symmetry_weights[int(irrep)] = np.sum(
                    weights[excitation_sym == irrep]
                )

            dominant_irrep = max(symmetry_weights,key=symmetry_weights.get)

            labels.append(
                symm.irrep_id2name(
                    mol_sym.groupname,
                    dominant_irrep
                )
            )

        # Sort energies and labels together
        order = np.argsort(energies)

        return energies[order], np.array(labels)[order]

    singlets, singlet_sym = calculate(True)
    triplets, triplet_sym = calculate(False)

    return singlets, triplets, singlet_sym, triplet_sym
