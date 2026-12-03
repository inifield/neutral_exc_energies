import numpy as np
import sys
import argparse
import copy
from pyscf import gto, cc, lib
from pyscf.data.elements import chemcore
from pathlib import Path

from src.BSE_Helper import lowest_eigvals as eigvals
from src.cc_BSE_spatialorb import CC_BSE_spatial
from src.cc_BSE_spinorb import CC_BSE_spin
from src.RPA import RPA_calc

np.set_printoptions(precision=10, suppress=True, linewidth=100000)

#Ensures results are printed to terminal and output file if --save is called
class Tee:
    def __init__(self, file):
        self.file = file
        self.terminal = sys.stdout

    def write(self, text):
        self.terminal.write(text)
        self.file.write(text)

    def flush(self):
        self.terminal.flush()
        self.file.flush()

#Functions that control time measurings
def start_timer():
    return (
        lib.logger.process_clock(),
        lib.logger.perf_counter()
    )

def save_timer(label, start,timings):
    cpu = lib.logger.process_clock() - start[0]
    wall = lib.logger.perf_counter() - start[1]

    timings[label] = (cpu, wall)


labels = sorted((p.stem for p in Path("geometries").glob("*.xyz")),key=str.casefold)
parser = argparse.ArgumentParser()
parser.add_argument("molecules",nargs="*",default = ["beryllium"],help="Molecule labels (default - beryllium); 'all' for all")
parser.add_argument("--save",action="store_true",help="Save results to text files")
args = parser.parse_args()

label_lookup = {label.casefold(): label for label in labels}


if [label.casefold() for label in args.molecules] == ["all"]:
    selected = labels
else:
    selected = []
    for label in args.molecules:
        if label.casefold() not in label_lookup:
            parser.error(f"Unknown molecule '{label}'. Available: {labels}")
        selected.append(label_lookup[label.casefold()])

        
#MAIN CONTROL PARAMETERS
max_cycle = 200
tol = 1e-8
BASIS = "aug-cc-pVTZ"
frozen_core = True
spin_orb_calc = False
RPA_calc_on = False

#Function which actually performs CC-BSE calculation
def perform_calculation(label,basis_set,tol,max_cycle,frozen=True,spin=False,rpa=False):

    timings = {}
    xyz_file = Path("geometries") / f"{label}.xyz"

# Construct molecule and specify basis set
    mol = gto.M(
        atom=gto.fromfile(str(xyz_file)),
        basis = basis_set,
        unit = "Angstrom",
        spin=0,
        symmetry=False,
        verbose=0
    )

    print("========== SYSTEM INFORMATION ==========")
    print(label, basis_set)
    print(f"BCCD tolerance: {tol}, BCCD max cycle: {max_cycle}")
    print()

    #Perform BCCD and return the MO coefficients and doubles amplitudes
    t0 = start_timer()
    myhf = mol.HF().run()
    myhf_rpa = copy.deepcopy(myhf)
    #Number of occupied and virtual spatial orbitals
    n_occ_tot = np.count_nonzero(myhf.mo_occ > 0)
    n_vir_spa = np.count_nonzero(myhf.mo_occ == 0)

    if frozen:
        n_frozen = chemcore(mol)
        if label.casefold() == 'beryllium':
            n_frozen = 0
    else:
        n_frozen = 0

    print(f'nocc:{n_occ_tot-n_frozen}, nvir:{n_vir_spa}, nfrozen:{n_frozen}')

    print("Hartree-Fock energy, Ha:", myhf.e_tot)
    save_timer("HF", t0, timings)

    t0 = start_timer()
    mycc = cc.BCCD(myhf, frozen=n_frozen,max_cycle = max_cycle, conv_tol_normu=tol).run()
    print("\nBCCD energy, Ha:", mycc.e_tot)
    print("Correlation energy, Ha:", mycc.e_corr)
    mo_full = mycc.mo_coeff
    mo_act = mo_full[:,mycc.get_frozen_mask()]
    n_occ_spa = mycc.nocc
    t2 = mycc.t2
    save_timer("BCCD", t0, timings)

    #Performs spin-adapted (spatial) calculation and returns lowest singlet/triplet excitation energies as well as modified Koopman's IP/EAs
    t0 = start_timer()
    H_sing_spa,H_trip_spa,ext_fock, Hbaresing,_, Hbaretrip,_, F_ij, F_ab,_,_,_,_ = CC_BSE_spatial(mol,mo_act,mo_full,t2,n_occ_tot,n_occ_spa,n_vir_spa)
    save_timer("CC-BSE", t0, timings)

    t0 = start_timer()
    print("\n========== CC-BSE RESULTS ==========")
    print("Ionisation potentials (eV):", eigvals(F_ij,10))
    print("Electron affinities (eV):", eigvals(F_ab,10))

    print("\nExtended Fock contribution (eV):", eigvals(ext_fock,10))
    print("\nFock and bare contribution, singlet (eV):", eigvals(ext_fock+Hbaresing,10))
    print("Singlet excitation energies (eV):", eigvals(H_sing_spa,10))
    print("\nFock and bare contribution, triplet (eV):", eigvals(ext_fock+Hbaretrip,10))
    print("Triplet excitation energies (eV):", eigvals(H_trip_spa,10))

    save_timer("Matrix diagonalisation",t0, timings)

    if spin:
        #Performs spin-orbital calculation and projects out singlet/triplet excitation energies
        t0 = start_timer()
        _,H_sing_spin,H_trip_spin,_,_,_,_,_,_,_ = CC_BSE_spin(mol,mo_act,mo_full,t2,n_occ_tot,n_occ_spa,n_vir_spa)
        save_timer("Spin orbit CC-BSE", t0, timings)

        t0 = start_timer()
        print("\n========== FULL SPIN ORBITAL CC-BSE ==========")
        print("Singlet energies (eV):", eigvals(H_sing_spin,10))
        print("Triplet energies (eV):", eigvals(H_trip_spin,10))
        save_timer("Spin orbit diagonalisation", t0, timings)

    if rpa:
        #Performs RPA calculation for singlet and triplet energies
        print("\n========== RPA ==========")
        t0 = start_timer()
        RPA_sing, RPA_trip = RPA_calc(myhf_rpa)
        print("Singlet energies (eV):", RPA_sing)
        print("Triplet energies (eV):", RPA_trip)
        save_timer("RPA", t0, timings)
        

    print("\n========== CALCULATION TIMINGS ==========")
    print(f"{'Component':<32} {'CPU (s)':>12} {'Wall (s)':>12}")
    print("-" * 64)
    for label, (cpu, wall) in timings.items():
        print(f"{label:<32} {cpu:>12.6f} {wall:>12.6f}")

    print("-" * 64)
    print(f"{'Total time':<32} "
        f"{sum(x[0] for x in timings.values()):>12.6f} "
        f"{sum(x[1] for x in timings.values()):>12.6f}")

for label in selected:
    if args.save:
        with open(f"results/{label}.txt","a",buffering=1) as output_file:
            output_file.write(f"\n{'=' * 200}\n")
            output_file.write(f"{'=' * 200}\n\n\n")

            original_stdout = sys.stdout
            sys.stdout = Tee(output_file)
            try:
                perform_calculation(label,BASIS,tol,max_cycle,frozen_core,spin_orb_calc,RPA_calc_on)
            finally:
                sys.stdout = original_stdout
    else:
        perform_calculation(label,BASIS,tol,max_cycle,frozen_core,spin_orb_calc,RPA_calc_on)





































