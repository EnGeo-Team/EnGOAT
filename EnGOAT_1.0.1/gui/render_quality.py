"""
Rendering quality of the 3D view (View > Rendering quality), for all tabs, kept between sessions (QSettings):

    high    translucent objects are sorted exactly (depth peeling), edges are smoothed (anti-aliasing), and the atoms
            have black outlines
    fast    for slow computers (integrated graphics, a high-resolution screen, or software rendering without a
            graphics driver): no depth peeling (translucent objects that overlap may be drawn in a slightly wrong
            order), no anti-aliasing, no atom outlines (an outline depends on the viewing direction, so the outlines of
            all atoms are recomputed every time the camera moves), and coarser atom spheres (structures loaded after
            the change)

The view of a tab applies the setting with apply() (gui/pyvista_view.py: PyVistaView.apply_render_quality).
"""
from PySide6.QtCore import QSettings

MODES = {"high": "High quality", "fast": "Fast (for slow computers)"}
DEFAULT = "high"
SPHERE_RESOLUTION = {"high": 24, "fast": 12}       #atom spheres (theta and phi resolution)
SETTINGS_KEY = "view/render_quality"


def _settings():
    return QSettings("EnGOAT", "EnGOAT")


def mode():
    """The current mode ("high" or "fast")"""
    try:
        value = _settings().value(SETTINGS_KEY, DEFAULT)
    except Exception:
        return DEFAULT
    return value if value in MODES else DEFAULT


def set_mode(value):
    if value not in MODES:
        raise ValueError(f"Unknown rendering quality: {value}")
    _settings().setValue(SETTINGS_KEY, value)


def outlines():
    """Whether the atoms are drawn with outlines"""
    return mode() == "high"


def sphere_resolution():
    return SPHERE_RESOLUTION[mode()]


def apply(plotter, multi_samples, changed=False):
    """Depth peeling and anti-aliasing of a plotter for the current mode. The high-quality mode makes the same call as
    before the mode existed (enable_depth_peeling with pyvista's defaults) and leaves the anti-aliasing of the plotter
    as pyvista set it up; only when the mode changed from fast (changed=True) are the anti-aliasing samples
    the plotter was created with (multi_samples) restored. Every call is guarded: older pyvista / VTK versions
    without one of the functions keep their setting."""
    if mode() == "fast":
        for switch_off in (plotter.disable_depth_peeling, plotter.disable_anti_aliasing,
                           lambda: plotter.ren_win.SetMultiSamples(0)):
            try:
                switch_off()
            except Exception:
                pass
        return None
    try:
        plotter.enable_depth_peeling()
    except Exception:
        pass
    if changed:
        try:
            plotter.ren_win.SetMultiSamples(multi_samples)
        except Exception:
            pass
    return None
