"""
Display energy unit of the GUI (View > Energy unit): the energies in the dialogs, the control panel, the 3D view and
the plots are shown in it. Every tab has its own unit (Project.energy_unit: the analysis unit of its calculation, or
the one chosen in View > Energy unit for it); the main window switches to it when the tab is shown (set_unit with
remember=False). The unit chosen last in the menu is the one of results without their own unit. The data stay in kJ/mol (engine, EnGOAT_data.json, cube files); only what is displayed is
converted. The parameters of a calculation (Run EnGOAT, CIF window) keep their own units. The choice is kept between
sessions (QSettings).

Energies in EnGOAT are relative to the minimum of the grid. With View > Absolute energies, the energies of states (basin
and TS minima, energy levels, cutoff, histograms, plots) are shown on the absolute scale of the cube file instead, i.e.
shifted by its minimum (E_min_cube of the current structure, set_reference). Energy differences (barriers, activation
energies) are the same on both scales.

    units.value(E)              energy difference in kJ/mol -> the display unit
    units.text(E, digits=2)     "13.17" in kJ/mol, "0.1365" in eV: digits are for kJ/mol, the larger units get more
    units.with_unit(E)          "13.17 kJ/mol"
    units.energy(E)             energy of a state (relative to the grid minimum, kJ/mol) -> display unit and scale
    units.energy_text(E), units.energy_with_unit(E)     the same as text and with_unit for energies of states
    units.label()               "kJ/mol", "kcal/mol", "eV", "Ry" or "Hartree"
"""
from FES_analysis.energy_units import ENERGY_CONVERSION, EXTRA_DIGITS

UNITS = list(ENERGY_CONVERSION)                 #kJ/mol per unit
SETTINGS_KEY = "display/energy_unit"
ABSOLUTE_KEY = "display/absolute_energies"

_unit = "kJ/mol"
_absolute = False                               #View > Absolute energies
_reference = 0.0                                #minimum of the cube file of the current structure (kJ/mol)


def load():
    """The unit chosen in an earlier session (kJ/mol if none)"""
    global _unit
    try:
        from PySide6.QtCore import QSettings
        saved = QSettings("EnGOAT", "EnGOAT").value(SETTINGS_KEY)
    except Exception:
        saved = None
    if saved in ENERGY_CONVERSION:
        _unit = saved
    load_absolute()
    return _unit


def load_absolute():
    """Absolute energies on or off, as in an earlier session (off if none)"""
    global _absolute
    try:
        from PySide6.QtCore import QSettings
        saved = QSettings("EnGOAT", "EnGOAT").value(ABSOLUTE_KEY, False)
    except Exception:
        saved = False
    _absolute = saved in (True, "true", "True", 1, "1")
    return _absolute


def set_absolute(on):
    """Show the energies of states on the absolute scale of the cube file (kept for the next session)"""
    global _absolute
    _absolute = bool(on)
    try:
        from PySide6.QtCore import QSettings
        QSettings("EnGOAT", "EnGOAT").setValue(ABSOLUTE_KEY, _absolute)
    except Exception:
        pass
    return _absolute


def absolute():
    return _absolute


def set_reference(E_min_cube):
    """The minimum of the cube file of the current structure (kJ/mol; None: unknown, 0)"""
    global _reference
    try:
        _reference = float(E_min_cube) if E_min_cube is not None else 0.0
    except (TypeError, ValueError):
        _reference = 0.0
    return _reference


def reference():
    return _reference


def offset():
    """kJ/mol added to the energies of states: the cube minimum with absolute energies, else 0"""
    return _reference if _absolute else 0.0


def set_unit(name, remember=True):
    """Show energies in another unit (remember: kept as the unit of the next session and of results without their
    own unit; False when the application switches to the unit of another tab)"""
    global _unit
    if name not in ENERGY_CONVERSION:
        raise ValueError(f"Unknown energy unit {name!r}")
    _unit = name
    if not remember:
        return _unit
    try:
        from PySide6.QtCore import QSettings
        QSettings("EnGOAT", "EnGOAT").setValue(SETTINGS_KEY, name)
    except Exception:
        pass
    return _unit


def unit():
    return _unit


def label():
    return _unit


def value(E):
    """An energy in kJ/mol in the display unit"""
    return float(E) / ENERGY_CONVERSION[_unit]


def digits(kJ_digits=2):
    """Decimals for the display unit, for an energy shown with kJ_digits decimals in kJ/mol"""
    return kJ_digits + EXTRA_DIGITS.get(_unit, 2)


def text(E, kJ_digits=2):
    return f"{value(E):.{digits(kJ_digits)}f}"


def with_unit(E, kJ_digits=2):
    return f"{text(E, kJ_digits)} {_unit}"


def energy(E):
    """The energy of a state (kJ/mol, relative to the grid minimum) in the display unit and on the display scale"""
    return value(float(E) + offset())


def energy_text(E, kJ_digits=2):
    return f"{energy(E):.{digits(kJ_digits)}f}"


def energy_with_unit(E, kJ_digits=2):
    return f"{energy_text(E, kJ_digits)} {_unit}"
