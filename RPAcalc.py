from pathlib import Path
from pyscf import gto
import numpy as np
from src.RPA import RPA_calc

np.set_printoptions(precision=10, suppress=True, linewidth=100000)

BASIS = "aug-cc-pVTZ"

labels = sorted((p.stem for p in Path("geometries").glob("*.xyz")),key=str.casefold)

def RPA(label,basis_set, file):
    xyz_file = Path("geometries") / f"{label}.xyz"
    print(label)
    file.write(f"\n{label}\n")
    mol = gto.M(
        atom=gto.fromfile(str(xyz_file)),
        basis = basis_set,
        unit = "Angstrom",
        spin=0,
        symmetry=False,
        verbose=0
    )
    myhf = mol.HF().run()
    RPA_sing, RPA_trip = RPA_calc(myhf)
    print("Singlet energies (eV):", RPA_sing)
    file.write(f"Singlet energies (eV): {RPA_sing}\n")
    print("Triplet energies (eV):", RPA_trip)
    file.write(f"Triplet energies (eV): {RPA_trip}\n")
    print()

labels2 = ['water']
with open("results/RPAresults.txt","w",buffering=1) as file:
    for label in labels2:
        RPA(label, BASIS,file)
