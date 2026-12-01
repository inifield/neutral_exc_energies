import numpy as np

from pyscf import tdscf
from pyscf.tdscf.rhf import _analyze_wfnsym
from pyscf.data.nist import HARTREE2EV
np.set_printoptions(precision=12)

def RPA_calc(myhf,NROOTS=10):
    #Constructs RPA object
    td_sing = tdscf.TDHF(myhf)
    td_sing.nstates = NROOTS

    td_sing.singlet = True
    td_sing.kernel()
    td_sing.analyze(verbose=4)
    singlets = np.sort(td_sing.e.real) * HARTREE2EV

    td_sing.singlet = False
    td_sing.kernel()
    triplets = np.sort(td_sing.e.real) * HARTREE2EV
    return singlets, triplets
