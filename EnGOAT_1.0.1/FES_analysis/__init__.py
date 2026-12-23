"""EnGOAT - The TuTraSt Algorithm Based Energy GeOmetry Analysis Toolkit

    import FES_analysis                 # the EnGOAT engine package (from the folder of the EnGOAT application)
    EnGOAT_data, matrices = FES_analysis.run("structure.cube")      # defaults: dynamic E_step (from 1 kJ/mol) and cutoff
    EnGOAT_data, matrices = FES_analysis.run("structure.cube", E_step=0.5, E_cutoff=40.0,
                                       Dynamic_E_step="off", Dynamic_E_cutoff="off")
    EnGOAT_data, matrices = FES_analysis.run_from_input("input.json")
    EnGOAT_data, matrices = FES_analysis.load("path/to/results")      # EnGOAT_data.json + NumPy_matrices
"""
from FES_analysis.EnGOAT_engine import run, run_from_input, main
from FES_analysis.data import load, save, EnGOATCancelled

__all__ = ["run", "run_from_input", "main", "load", "save", "EnGOATCancelled"]
