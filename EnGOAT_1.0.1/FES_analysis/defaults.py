"""
The default parameters of the FES analysis: one table for every entry point (FES_analysis.run(), input.json,
the command line and the dialogs of the application). The values are those of the manual (Tables "TuTraSt" and
"kMC simulations").

    TUTRAST     the "TuTraSt" block of input.json (keyword arguments of FES_analysis.run() with the same names)
    KMC         the "kmc" block of input.json (FES_analysis.run(): run_kMC, temperatures, kMC_steps, kMC_runs,
                particle_mass)
    DEFAULT_MASS  kg/mol: the particle mass of a cube file without a probe (Li+)

The switches are true/false in input.json; FES_analysis.run() also takes "on"/"off" (is_on, on_off).
"""

TUTRAST = {
    "Analysis_unit": "kJ/mol",      #unit of E_step, E_cutoff and the energies of output.log (energy_units.py)
    "E_step": 1.0,                  #kJ/mol (another analysis unit: converted); dynamic energy step: its starting value
    "E_cutoff": 100.0,              #kJ/mol above the minimum (converted), or "zero"; dynamic cutoff: if no breakthrough
    "E_threshold": "E_step",        #barrier below which basins are combined (and MEP tolerance): the step, or kJ/mol
    "Dynamic_E_step": True,
    "Dynamic_E_cutoff": True,
    "Apply_symmetry": False,
    "Small_basins": 10,             #grid points; 0: off
}

KMC = {
    "run": True,
    "temperatures": [300],          #K
    "steps": 1000000,
    "runs": 10,
    "particle_mass": None,          #kg/mol; None: the probe (CIF), the element (trajectory) or DEFAULT_MASS (cube)
}

DEFAULT_MASS = 6.941e-3             #kg/mol, Li


def is_on(value):
    """true, "on", "yes", 1 -> True (input files of earlier versions and FES_analysis.run() use "on"/"off")"""
    if isinstance(value, str):
        return value.strip().lower() in ("on", "true", "yes", "1")
    return bool(value)


def on_off(value):
    return "on" if is_on(value) else "off"


def symmetry_mode(value):
    """Apply_symmetry: "off", "on" (only the operations of the atoms that the energies follow) or "force" (all operations
    of the atoms that map the grid, also when the energies do not follow them: noisy grids, e.g. from Monte Carlo)"""
    if isinstance(value, str) and value.strip().lower() == "force":
        return "force"
    return on_off(value)
