from pathlib import Path
import numpy as np
from pyscf import gto, adc
from pyscf.data.nist import HARTREE2EV

label = 'water' 
basis_set = "aug-cc-pVTZ"

xyz_file = Path("geometries") / f"{label}.xyz"
print(label)
mol = gto.M(
    atom=gto.fromfile(str(xyz_file)),
    basis = basis_set,
    unit = "Angstrom",
    spin=0,
    symmetry=False,
    verbose=0
)

myhf = mol.HF().run()
print(myhf.e_tot)
myadc = adc.ADC(myhf, frozen=1)
myadc.method = "adc(2)"
myadc.method_type = "ee"
eee,_,_,_ = myadc.kernel(nroots=10)
print(eee * HARTREE2EV)