"""
The whole EnGOAT workflow from the terminal: grid sampling / trajectory, multi-particle correction, TuTraSt analysis
and kMC, with the parameters of an input.json (the same as python -m FES_analysis; the engine itself is FES_analysis/EnGOAT_engine.py).

    python RunFromClient/run_engoat.py                    reads ./input.json
    python RunFromClient/run_engoat.py path/to/input.json
    python RunFromClient/run_engoat.py --cube structure.cube --E_step 0.5 --kmc --temperatures 300 400
    python RunFromClient/run_engoat.py --help

One step at a time: the run_*.py scripts in this folder (FES_analysis/scripts.py).
The script finds FES_analysis/ and Grid_preparation/ in the EnGOAT folder above RunFromClient/; run it from any folder.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   #the EnGOAT folder (FES_analysis/, Grid_preparation/)

if __name__ == "__main__":                                              #needed: grid sampling and MC start new processes
    from FES_analysis.EnGOAT_engine import main
    sys.exit(main())
