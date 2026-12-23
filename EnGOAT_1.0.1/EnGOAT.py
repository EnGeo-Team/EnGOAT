"""
EnGOAT - The TuTraSt Algorithm Based Energy GeOmetry Analysis Toolkit

    python EnGOAT.py            starts the application
    python EnGOAT.py --debug    also prints the debugging messages of the application to the terminal

Folders (the modules of the workflow):
    Grid_preparation/           the energy grid for the analysis (cube file)
        Grid_sampling/              CIF file -> single-particle energy grid of a probe (UFF, MACE)
        Multiparticle_correction/   single-particle grid -> free energy grid at a loading (grid Monte Carlo)
        Trajectory_histogram/       MD trajectory (.xyz) + CIF -> free energy grid (and MD diffusion)
        (probes, CIF reading, grid symmetry and interpolation: shared by the three)
    FES_analysis/               the analysis of the (free) energy surface: TuTraSt, geometry, graph, MEPs, kMC;
                                also usable on its own: python -m FES_analysis input.json, "import FES_analysis"
    gui/                        main window, control panel, 3D view, dialogs, running the analysis in the background
        plotting/                   geometry helpers for the 3D view and matplotlib plots
    RunFromClient/              command-line scripts: the whole workflow, or one step of it
"""
import os
import sys
import multiprocessing


FROZEN = getattr(sys, "frozen", False)      #True in the packaged executable (PyInstaller, see packaging/)


def user_folder():
    """Where EnGOAT keeps its own files: next to EnGOAT.py, or in the user's folder when installed (the program
    folder may be read-only): %LOCALAPPDATA%\\EnGOAT on Windows, ~/.engoat elsewhere"""
    if not FROZEN:
        return os.path.dirname(os.path.abspath(__file__))
    base = os.environ.get("LOCALAPPDATA") if sys.platform == "win32" else None
    folder = os.path.join(base, "EnGOAT") if base else os.path.join(os.path.expanduser("~"), ".engoat")
    os.makedirs(folder, exist_ok=True)
    return folder


CRASH_LOG = os.path.join(user_folder(), "EnGOAT_crash.log")


def quiet_streams():
    """The packaged executable has no console: sys.stdout / sys.stderr are None there, so printing would fail.
    They then go to nothing (errors are in the crash log)."""
    for name in ("stdout", "stderr"):
        if getattr(sys, name) is None:
            setattr(sys, name, open(os.devnull, "w", encoding="utf-8"))
    return None


CRASH_LOG_MAX = 1_000_000           #bytes: an older, longer log is cut to its last CRASH_LOG_KEEP bytes
CRASH_LOG_KEEP = 200_000


def enable_crash_log():
    """A crash in native code (Qt, VTK, spglib) ends Python without a message: faulthandler writes the Python stack
    of every thread to EnGOAT_crash.log (user_folder()) when that happens, and uncaught Python errors go there too
    (with the time; they are still printed). Only such events are written: a log that stays empty is removed when
    EnGOAT closes, and a long log is shortened at the start."""
    import atexit
    import faulthandler
    import traceback
    import time
    try:
        if os.path.exists(CRASH_LOG) and os.path.getsize(CRASH_LOG) > CRASH_LOG_MAX:
            with open(CRASH_LOG, "rb") as f:
                f.seek(-CRASH_LOG_KEEP, os.SEEK_END)
                tail = f.read()
            with open(CRASH_LOG, "wb") as f:
                f.write(tail)
        log = open(CRASH_LOG, "a", encoding="utf-8")
    except OSError:
        return None
    faulthandler.enable(file=log, all_threads=True)

    def excepthook(kind, value, tb):
        log.write(f"\n===== Error at {time.strftime('%Y-%m-%d %H:%M:%S')} =====\n")
        log.write("".join(traceback.format_exception(kind, value, tb)))
        log.flush()
        sys.__excepthook__(kind, value, tb)

    def remove_if_empty():
        try:
            faulthandler.disable()
            log.close()
            if os.path.getsize(CRASH_LOG) == 0:
                os.remove(CRASH_LOG)
        except OSError:
            pass

    sys.excepthook = excepthook
    atexit.register(remove_if_empty)
    return log


def enable_debug_messages():
    """--debug: the debugging messages of the application (logger "EnGOAT.gui": e.g. why a plot shows nothing) are
    printed to the terminal; without it they are not shown"""
    import logging
    if "--debug" in sys.argv:
        sys.argv.remove("--debug")
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter("[%(name)s] %(message)s"))
        gui_logger = logging.getLogger("EnGOAT.gui")
        gui_logger.addHandler(handler)
        gui_logger.setLevel(logging.DEBUG)


def main():
    quiet_streams()
    crash_log = enable_crash_log()          #kept open while EnGOAT runs
    enable_debug_messages()
    # Linux with Wayland: the VTK render window cannot be embedded in a native Wayland Qt window,
    # so use X11 (XWayland) unless the user chose a platform explicitly
    if sys.platform.startswith("linux") and os.environ.get("WAYLAND_DISPLAY") and "QT_QPA_PLATFORM" not in os.environ:
        os.environ["QT_QPA_PLATFORM"] = "xcb"

    # Plots (merge tree, MEP, MSD, ...) open as Qt windows on every system
    # (otherwise macOS would use its native backend and Linux possibly Tk, which do not mix with the Qt event loop)
    import matplotlib
    matplotlib.use("QtAgg")

    import pyvista as pv
    pv.global_theme.allow_empty_mesh = True     # e.g. a group without visible voxels must not stop the loading

    from PySide6.QtWidgets import QApplication

    from gui.main_window import MainWindow

    # Windows: own taskbar entry with the EnGOAT icon (instead of the Python icon)
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("EnGOAT")
        except Exception:
            pass

    app = QApplication(sys.argv)
    app.setApplicationName("EnGOAT")
    from gui.welcome import app_icon
    app.setWindowIcon(app_icon())

    window = MainWindow()
    window.show()

    sys.exit(app.exec())


# EnGOAT runs in a separate process (gui/engoat_process.py). That process imports this file again,
# so the window must only be created when this file is started directly.
if __name__ == "__main__":
    multiprocessing.freeze_support()            # needed for a packaged executable (PyInstaller): a process started by
    main()                                      # EnGOAT (analysis, Monte Carlo chains) runs its task, not a new window
