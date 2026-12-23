"""
Energy units of EnGOAT. The analysis works in kJ/mol (EnGOAT_data.json, NumPy_matrices, the level energies); the
units only change what goes in and what is written out:

    the unit of the cube file       File.energy_unit of input.json (FES_analysis.run(E_unit=...)): the cube is read
                                    and written in it (Read_cube_data.py, cube_files.py)
    the analysis unit               TuTraSt.Analysis_unit (FES_analysis.run(Analysis_unit=...)): E_step and E_cutoff
                                    are given in it, output.log reports all energies in it, and the application
                                    shows the results in it (the default display unit of the tab)

    ENERGY_CONVERSION[unit]     kJ/mol per unit
    canonical(name)             "ev" -> "eV" (ValueError for an unknown unit)
    to_kJ(value, unit)          a value in unit -> kJ/mol

The log of a run (FES_analysis.run sets the unit for its duration, set_unit):
    unit()                      the analysis unit, e.g. "eV"
    value(E)                    kJ/mol -> analysis unit
    text(E, digits=2)           fixed decimals: digits for kJ/mol, more for the larger units (EXTRA_DIGITS)
    g(E)                        like f"{E:g}" (energy step, cutoff)
    decimals(E_step)            decimals for the energies of the levels: at least those of text(), and two
                                significant digits of the step
"""
import math

ENERGY_CONVERSION = {                                                   #kJ/mol per unit
    "kJ/mol": 1.0,
    "kcal/mol": 4.184,
    "Ry": 1312.7497,
    "eV": 96.4853,
    "Hartree": 2625.4996,                                               #Previously 627.5096, which is the kcal/mol value
}
EXTRA_DIGITS = {"kJ/mol": 0, "kcal/mol": 0, "eV": 2, "Ry": 3, "Hartree": 3}
DEFAULT = "kJ/mol"

_unit = DEFAULT


def canonical(name):
    """The unit name as in ENERGY_CONVERSION, whatever its case ("ev", "HARTREE"); None or "": kJ/mol"""
    if name is None or str(name).strip() == "":
        return DEFAULT
    for unit in ENERGY_CONVERSION:
        if unit.lower() == str(name).strip().lower():
            return unit
    raise ValueError(f"unknown energy unit {name!r} (known: {', '.join(ENERGY_CONVERSION)})")


def to_kJ(value, unit):
    return float(value) * ENERGY_CONVERSION[canonical(unit)]


def from_kJ(value, unit):
    return float(value) / ENERGY_CONVERSION[canonical(unit)]


def set_unit(name):
    """The analysis unit of the log (FES_analysis.run: for the duration of the run)"""
    global _unit
    _unit = canonical(name)


def unit():
    return _unit


def value(E):
    return float(E) / ENERGY_CONVERSION[_unit]


def text(E, digits=2):
    return f"{value(E):.{digits + EXTRA_DIGITS[_unit]}f}"


def g(E):
    return f"{value(E):.6g}"


def decimals(E_step, digits=2):
    step = abs(value(E_step))
    least = digits + EXTRA_DIGITS[_unit]
    return max(least, 1 - math.floor(math.log10(step))) if step > 0 else least
