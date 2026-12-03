import numpy as np

from pyscf import tdscf
from pyscf.data.nist import HARTREE2EV
np.set_printoptions(precision=12)

def RPA_calc(myhf,NROOTS=10):
    #Constructs RPA object
    td_sing = tdscf.TDHF(myhf)
    td_sing.nstates = NROOTS
    td_sing.singlet = True
    td_sing.kernel()
    singlets = np.sort(td_sing.e.real) * HARTREE2EV

    td_trip = tdscf.TDHF(myhf)
    td_trip.nstates = NROOTS
    td_trip.singlet = False
    td_trip.kernel()
    triplets = np.sort(td_trip.e.real) * HARTREE2EV

    return singlets, triplets
