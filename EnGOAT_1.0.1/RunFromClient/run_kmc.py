"""
kMC simulations on an earlier TuTraSt analysis (only this step of the EnGOAT workflow). The code is in
FES_analysis/kMC.py (main, run_from_input); this script only starts it.

    python run_kmc.py                            reads ./input.json and ./EnGOAT_data.json
    python run_kmc.py path/to/input.json
    python run_kmc.py input.json --data other/folder/EnGOAT_data.json --seed 1
    python run_kmc.py input.json --temperatures 800 900          (overrides the "kmc" block)
    python run_kmc.py --data results/ --temperatures 300 400 --mass 0.01604     (without input.json: the defaults)

The kmc block of input.json sets the temperatures, steps, runs and particle_mass (null: the mass of the probe or
element of the File type; the run entry is not used here). The diffusion coefficients are added to EnGOAT_data.json
(the results at other temperatures are kept). Log: kmc.log next to EnGOAT_data.json.

The script finds FES_analysis/ and Grid_preparation/ in the EnGOAT folder above RunFromClient/; run it from any folder.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   #the EnGOAT folder (FES_analysis/, Grid_preparation/)

from FES_analysis.kMC import main                                     #noqa: E402

if __name__ == "__main__":
    sys.exit(main())
