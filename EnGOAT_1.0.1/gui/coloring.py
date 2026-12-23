"""
Colors of the View menu (main window): one color scheme for the whole application, and how the MEPs are colored. Both are
kept for the next session (QSettings, as the energy unit: gui/units.py).

    scheme()            the color scheme: a palette of gui/palettes.py (default "tab10"). It gives the colors of Color
                        basins by type (type n: its n-th color), of the MEPs, and the default color
    default_color()     the first color of the scheme: of the basins, transition states, tunnel systems and isolated
                        groups that were not given another color (gui/layers.py)
    colors(n)           n colors of the scheme
    MEP_mode()          how the basins of a shown MEP are colored (gui/mep.py):
                            "symmetry"  by symmetry type, as in Color basins by type (default)
                            "basins"    every basin of the path its own color, in the order of the path
                            "off"       the basins keep their own colors
"""
from gui.palettes import PALETTES, palette_colors

DEFAULT_SCHEME = "tab10"
MEP_MODES = {"symmetry": "Color by symmetry", "basins": "One color per basin", "off": "Off"}
DEFAULT_MEP_MODE = "symmetry"
SCHEME_KEY = "coloring/scheme"
MEP_KEY = "coloring/MEP"

_state = {}


def _settings():
    from PySide6.QtCore import QSettings
    return QSettings("EnGOAT", "EnGOAT")


def _get(name, key, default, allowed):
    if name not in _state:
        try:
            value = str(_settings().value(key, default))
        except Exception:
            value = default
        _state[name] = value if value in allowed else default
    return _state[name]


def _set(name, key, value):
    _state[name] = value
    try:
        _settings().setValue(key, value)
    except Exception:
        pass
    return value


def scheme():
    return _get("scheme", SCHEME_KEY, DEFAULT_SCHEME, PALETTES)


def set_scheme(name):
    if name not in PALETTES:
        raise ValueError(f"unknown color scheme {name!r}")
    return _set("scheme", SCHEME_KEY, name)


def colors(n):
    return palette_colors(scheme(), n)


def default_color(name=None):
    """The default color of the scheme (default: the one chosen)"""
    return tuple(palette_colors(name or scheme(), 1)[0])


def MEP_mode():
    return _get("MEP", MEP_KEY, DEFAULT_MEP_MODE, MEP_MODES)


def set_MEP_mode(mode):
    if mode not in MEP_MODES:
        raise ValueError(f"unknown MEP coloring {mode!r}")
    return _set("MEP", MEP_KEY, mode)
