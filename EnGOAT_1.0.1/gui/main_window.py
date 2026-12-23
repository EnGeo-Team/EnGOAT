from PySide6.QtWidgets import (
    QMainWindow,
    QDialog,
    QWidget,
    QHBoxLayout,
    QVBoxLayout,
    QTabWidget,
    QMenu,
    QMessageBox,
    QDockWidget,
    QTextEdit,
    QProgressBar,
    QPushButton,
    QLabel,
    QStackedWidget,
    QProgressDialog,
    QApplication,
    QAbstractButton,
    QSlider,
    QComboBox,
    QSpinBox,
    QDoubleSpinBox,
    QLineEdit
)
from PySide6.QtGui import QAction, QActionGroup, QTextCursor, QFontDatabase, QDesktopServices
from PySide6.QtCore import Qt, QUrl

import os
import json
from pathlib import Path
import shutil
from types import SimpleNamespace

from FES_analysis import data as data_model

from gui.control_panel import ControlPanel, VIEW_MODES, energy_label
from gui.welcome import WelcomeWidget, app_icon
from gui.project import Project, VIEW_FILE
from gui import animation
from gui import units                   #display energy unit (View > Energy unit)
from gui import coloring                #View menu: color scheme, Color MEPs
from gui import render_quality          #View menu: rendering quality of the 3D view
from gui.palettes import PALETTES
from gui.engoat_runner import EnGOATRun
from gui.dialogs.engoat_dialog import EnGOATDialog, input_from_parameters, parameters_from_input, DEFAULTS
from gui.dialogs.cif_dialog import CIFDialog, read_structure

from gui.dialogs.atom_selection_dialog import AtomsDialog
from gui.dialogs.bond_selection_dialog import BondsDialog
from gui.dialogs.group_dialog import GroupDialog
from gui.dialogs.isolated_groups_dialog import IsolatedGroupsDialog
from gui.dialogs.diffusion_dialog import DiffusionDialog
from gui.dialogs.kmc_dialog import KMCDialog
from gui.dialogs.trajectory_dialog import TrajectoryDialog
from gui.dialogs.arrhenius_dialog import ArrheniusDialog
from gui.dialogs.supercell_dialog import SupercellDialog
from gui.dialogs.export_dialog import ExportDialog, convert_cube, unit_suffix
from gui.dialogs.basin_types_dialog import BasinTypesDialog

from gui.plotting.matplotlib.plot_merge_tree import create_merge_trees, set_level_line
from gui.plotting.matplotlib.plot_MEP import plot_MEP_energy_diagram
from gui import files

import logging

logger = logging.getLogger("EnGOAT.gui")         #messages for debugging (python EnGOAT.py --debug)

GITHUB_URL = "https://github.com/EnGeo-Team/EnGOAT"

CONTROL_TYPES = (QAbstractButton, QSlider, QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit)    #locked while playing


def copy_file(source, target):
    """Copy a file (nothing to do if it is already there)"""
    if Path(source).resolve() != Path(target).resolve():
        shutil.copy2(source, target)
    return Path(target)


class MainWindow(QMainWindow):

    def __init__(self):
        super().__init__()

        # --- MAIN WINDOW LAYOUT ---
        self.setWindowTitle("EnGOAT")
        self.setWindowIcon(app_icon())
        self.resize(1400, 900)
        central = QWidget()
        self.setCentralWidget(central)
        layout = QHBoxLayout(central)

        # Open dialogue windows - Enables rendering when multiple windows are open
        self.open_dialogs = {}

        # Parameters of the last EnGOAT run (pre-filled in the next run dialog)
        self.last_EnGOAT_parameters = None

        # Animation playing in the window (gui/animation.py), and the plots that follow the shown energy level
        self.player = None
        self.level_figures = {}         # id(project) -> {"merge_tree": fig, "levels": (fig, marker)}

        # --- SET UP CONTROL PANEL ---
        self.controls = ControlPanel()
        layout.addWidget(self.controls)

        # --- SET UP DROPDOWN MENUS ---
        units.load()                    # the energy unit of the last session (View > Energy unit)
        self.create_menus()

        # --- SET UP TABS ---
        self.tabs = QTabWidget()
        # The logo in the background while no structure is loaded
        self.welcome = WelcomeWidget()
        self.central_stack = QStackedWidget()
        self.central_stack.addWidget(self.welcome)
        self.central_stack.addWidget(self.tabs)
        layout.addWidget(self.central_stack, stretch=1)
        # Sync UI when changing tabs
        self.tabs.currentChanged.connect(self.on_tab_changed)
        # Closing tabs
        self.tabs.setTabsClosable(True)
        self.tabs.tabCloseRequested.connect(self.close_tab)

        # --- SET UP ENGOAT OUTPUT PANEL AND STATUS BAR ---
        self.create_output_panel()

        self.central_stack.setCurrentWidget(self.welcome)

        # Nothing loaded yet: grey out what needs a structure
        self.update_menus()

    #-----------------------------------------------------
    # FILE LOADING FUNCTIONS
    #-----------------------------------------------------

    def add_project(self, title):
        """Create a project and connect it to a new tab"""

        project = Project()
        project.energy_unit = units.unit()                              #until the calculation or the results give one
        project.data_loaded.connect(lambda stage, project=project: self.on_project_data_loaded(project, stage))

        index = self.tabs.addTab(project, title)
        self.tabs.setCurrentIndex(index)

        return project

    def load_results(self, filename=None):
        """Open the results of a finished EnGOAT calculation (EnGOAT_data.json + NumPy_matrices)"""

        if not filename:
            filename = files.open_file(self, "Open results",
                                       f"EnGOAT results (EnGOAT_data.json {VIEW_FILE} *.cube);;All files (*)")

        if not filename:            # Dialog cancelled
            return None

        directory = Path(filename).parent

        if not (directory / "EnGOAT_data.json").exists():
            QMessageBox.warning(self, "No EnGOAT results", f"There is no EnGOAT_data.json in\n{directory}")
            return None

        logger.debug("Loading: %s", directory)

        # Create a project, build visualization, connect it to a tab
        project = self.add_project(directory.name)

        try:
            project.load_structure(directory)
        except Exception as error:
            QMessageBox.critical(self, "Could not load the results", f"{directory}\n\n{error}")
            self.close_tab(self.tabs.indexOf(project))
            return None

        # Saved view (File > Save) of these results
        try:
            project.load_view_state()
        except Exception as error:
            QMessageBox.warning(self, "Saved view not restored", f"{directory / VIEW_FILE} could not be applied:\n\n{error}")
        self.show_project_unit(project)                                 #the unit of the results (or of the saved view)

        # Create and connect the control panel
        self.create_control_panel()
        self.update_menus()

        return None

    # Kept for scripts that used the old name
    load_file = load_results

    def load_cube_file(self):
        """Open the EnGOAT dialog for a cube file; Run streams the calculation into a new tab"""

        dialog = EnGOATDialog(self, previous=self.last_EnGOAT_parameters)
        dialog.browse_cube_file()

        if not dialog.cube_edit.text():         # file selection cancelled
            return None

        result = dialog.exec()

        if result == EnGOATDialog.OPEN_RESULTS:
            self.load_results(str(Path(dialog.output_folder()) / "EnGOAT_data.json"))
            return None

        if result != EnGOATDialog.RUN:
            return None

        parameters = dialog.parameters()
        self.last_EnGOAT_parameters = {key: value for key, value in parameters.items() if key not in ("cube_file", "output_dir")}
        self.start_EnGOAT(parameters)

        return None

    def rerun_EnGOAT(self):
        """File > Rerun FES Analysis: the EnGOAT window for the energy grid that the analysis of this tab read (input.json of
        its output folder: the parameters of that run), and the analysis again in a new tab, in the same output folder.
        The grid is not computed again: a CIF grid or a multi-particle corrected grid is analysed as it is."""
        project = self.current_project()
        folder = Path(project.location)
        from FES_analysis import input_file
        try:
            with open(folder / "input.json", encoding="utf-8") as f:
                previous = json.load(f)
            grid = input_file.run_arguments(previous, folder)               #the grid that run analysed (reused)
            cube = Path(grid["cube_file"])
            parameters = parameters_from_input(previous, folder)
        except (OSError, ValueError, KeyError, TypeError) as error:
            QMessageBox.warning(self, "Rerun FES Analysis", f"No usable input.json in {folder}:\n{error}")
            return None

        parameters["Multiparticle"] = None                              #never corrected twice
        if not cube.exists() or grid.get("sampling") or grid.get("Multiparticle"):
            QMessageBox.warning(self, "Rerun FES Analysis", f"The energy grid of this calculation is missing:\n{cube}")
            return None

        dialog = EnGOATDialog(self, previous=parameters)
        dialog.setWindowTitle("Rerun FES Analysis")
        dialog.set_cube_file(str(cube))
        dialog.settings.set_parameters({**DEFAULTS, **parameters})       #the parameters of this run (not of the cube's folder)
        dialog.output_edit.setText(str(folder))
        dialog.input_hint.setText(f"Parameters of the earlier run ({folder.name}/input.json); the results there are replaced.")
        if dialog.exec() != EnGOATDialog.RUN:
            return None

        parameters = dialog.parameters()
        if Path(parameters["output_dir"]).resolve() == folder.resolve():
            parameters["source"] = previous                             #input.json keeps the File, sampling, ... blocks
        self.start_EnGOAT(parameters)
        return None

    def load_CIF_file(self):
        """CIF file -> CIF dialog (probe, method, grid; then TuTraSt parameters) -> new tab with the structure -> run.
        The energy grid is computed in the EnGOAT process before the analysis. Nothing is drawn before Run."""

        filename = files.open_file(self, "Open CIF file", "CIF files (*.cif);;All files (*)")
        if not filename:
            return None

        try:
            structure, symbol, number, denominators = read_structure(filename)
        except Exception as error:
            QMessageBox.critical(self, "Could not read the CIF file", f"{filename}\n\n{error}")
            return None

        dialog = CIFDialog(self, filename, structure, f"{symbol} (No. {number})", denominators)
        result = dialog.exec()

        if result == CIFDialog.OPEN_RESULTS:                    # results of an earlier run in that output folder
            self.load_results(str(Path(dialog.output_folder()) / "EnGOAT_data.json"))
            return None
        if result != CIFDialog.RUN:
            return None

        # The structure is shown only now (the CIF may have been changed in the dialog), then the run starts
        from Grid_preparation.Grid_sampling.pipeline import preview_metadata
        project = self.add_project(Path(dialog.CIF_file).name)
        project.location = Path(dialog.output_folder())
        project.load_cube_data(dialog.structure.EnGOAT_atoms(), preview_metadata(dialog.structure, dialog.grid_shape()))
        self.start_EnGOAT(dialog.parameters(), project=project)
        return None

    def load_trajectory_file(self):
        """MD trajectory (.xyz) -> trajectory dialog (CIF, mobile element, temperature, frames, grid; then EnGOAT
        parameters) -> new tab with the CIF structure -> run. The free energy grid is computed in the EnGOAT process
        before the analysis (Grid_preparation/Trajectory_histogram/trajectory.py)."""

        filename = files.open_file(self, "Open MD trajectory", "XYZ trajectories (*.xyz *.extxyz);;All files (*)")
        if not filename:
            return None

        try:
            dialog = TrajectoryDialog(self, filename)
        except Exception as error:
            QMessageBox.critical(self, "Could not read the trajectory", f"{filename}\n\n{error}")
            return None
        result = dialog.exec()

        if result == TrajectoryDialog.OPEN_RESULTS:
            self.load_results(str(Path(dialog.output_folder()) / "EnGOAT_data.json"))
            return None
        if result != TrajectoryDialog.RUN:
            return None

        from Grid_preparation.Grid_sampling.pipeline import preview_metadata
        project = self.add_project(Path(dialog.trajectory_file).name)
        project.location = Path(dialog.output_folder())
        project.load_cube_data(dialog.structure.EnGOAT_atoms(), preview_metadata(dialog.structure, dialog.grid_shape()))
        self.start_EnGOAT(dialog.parameters(), project=project)
        return None

    #-----------------------------------------------------
    # ENGOAT CALCULATIONS
    #-----------------------------------------------------

    def start_EnGOAT(self, parameters, project=None):
        """Run EnGOAT in a new tab, or in `project` (a CIF structure that is already shown)"""

        # input.json next to the results, so that every run can be reproduced (as in the EnGOAT GUI)
        try:
            os.makedirs(parameters["output_dir"], exist_ok=True)
            with open(Path(parameters["output_dir"]) / "input.json", "w", encoding="utf-8") as f:
                json.dump(input_from_parameters(parameters), f, indent=4)
        except OSError as error:
            QMessageBox.critical(self, "Could not write input.json", str(error))
            return None

        if project is None:
            project = self.add_project(f"{Path(parameters['cube_file']).name} (running)")
        else:
            index = self.tabs.indexOf(project)
            self.tabs.setTabText(index, f"{self.tabs.tabText(index)} (running)")
            self.tabs.setCurrentIndex(index)
        project.location = Path(parameters["output_dir"])
        project.energy_unit = parameters.get("Analysis_unit") or project.energy_unit   #the results are shown in it
        self.show_project_unit(project)

        run = EnGOATRun(project, parameters)
        project.run = run

        run.log.connect(lambda text, project=project: self.append_output(project, text))
        run.live.connect(lambda text, project=project: self.set_live_line(project, text))
        run.progress.connect(lambda text, value, maximum, project=project: self.show_progress(project, text, value, maximum))
        run.finished.connect(lambda status, message, project=project: self.EnGOAT_finished(project, status))

        self.create_control_panel()
        self.update_menus()
        self.update_output_panel()

        self.output_dock.show()
        run.start()

        return None

    def stop_EnGOAT(self):
        project = self.current_project()

        if project is None or project.run is None or not project.run.is_running():
            return None

        if project.run.kMC_only:
            reply = QMessageBox.question(self, "Stop kMC?", "Are you sure you want to stop the kMC simulations?\n"
                                         "The temperatures that are finished are kept.")
        else:
            reply = QMessageBox.question(self, "Stop EnGOAT?", "Are you sure you want to stop the EnGOAT calculation?")
        if reply == QMessageBox.Yes:
            project.run.stop()

        return None

    def EnGOAT_finished(self, project, status):
        index = self.tabs.indexOf(project)
        if index >= 0:
            title = self.tabs.tabText(index).replace(" (running)", "")
            self.tabs.setTabText(index, title if status == "finished" else f"{title} ({status})")

        if project is self.current_project():
            self.update_output_panel()
            self.update_menus()

        return None

    def on_project_data_loaded(self, project, stage):
        """A loading stage of a project is complete: rebuild its controls if it is the visible tab"""

        if self.player is not None:                 # playing: the control panel stays as it is (built again afterwards)
            self.panel_outdated = True
            return None

        if project is self.current_project():
            if stage == "level":                    # another level: the group subpanels and labels change
                self.level_shown(project)
            elif stage != "kMC":                    # kMC results only change the Diffusion menu
                self.create_control_panel()
            self.update_menus()

        return None

    #-----------------------------------------------------
    # ENGOAT OUTPUT PANEL AND PROGRESS
    #-----------------------------------------------------

    def create_output_panel(self):

        self.output_dock = QDockWidget("EnGOAT output", self)
        self.output_dock.setObjectName("EnGOAT_output")
        self.output_dock.setAllowedAreas(Qt.BottomDockWidgetArea | Qt.RightDockWidgetArea)

        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(4, 4, 4, 4)

        self.output_text = QTextEdit()
        self.live_line_start = None                 #Position of the live line in the output (None: no live line)
        self.output_text.setReadOnly(True)
        self.output_text.setLineWrapMode(QTextEdit.NoWrap)
        output_font = QFontDatabase.systemFont(QFontDatabase.FixedFont)     # monospace font of the system (Windows, macOS, Linux)
        output_font.setPointSize(8)                                         # pt, not px: px fonts give "QFont::setPointSize: Point size <= 0" warnings
        self.output_text.setFont(output_font)
        layout.addWidget(self.output_text)

        self.output_dock.setWidget(widget)
        self.addDockWidget(Qt.BottomDockWidgetArea, self.output_dock)
        self.output_dock.hide()

        # Status bar: progress of the EnGOAT calculation of the current tab
        self.status_label = QLabel("")
        self.progress_bar = QProgressBar()
        self.progress_bar.setMaximumWidth(250)
        self.progress_bar.setTextVisible(False)
        self.stop_button = QPushButton("Stop EnGOAT")
        self.stop_button.clicked.connect(self.stop_EnGOAT)
        self.log_button = QPushButton("Show output")
        self.log_button.setCheckable(True)
        self.log_button.toggled.connect(self.output_dock.setVisible)
        self.output_dock.visibilityChanged.connect(self.log_button.setChecked)

        status_bar = self.statusBar()
        status_bar.addWidget(self.status_label, 1)
        status_bar.addPermanentWidget(self.progress_bar)
        status_bar.addPermanentWidget(self.stop_button)
        status_bar.addPermanentWidget(self.log_button)

        self.update_output_panel()

        return None

    def update_output_panel(self):
        """Show the output and progress of the current project"""

        project = self.current_project()
        run = project.run if project is not None else None

        self.output_text.setPlainText(project.log_text if project is not None else "")
        self.live_line_start = None
        self.show_live_line(project.live_line if project is not None else "")
        self.output_text.moveCursor(QTextCursor.End)

        has_run = run is not None
        self.progress_bar.setVisible(has_run)
        self.stop_button.setVisible(has_run)
        self.stop_button.setEnabled(has_run and run.status == "running")
        self.log_button.setVisible(has_run)

        if has_run:
            text, value, maximum = run.last_progress
            self.status_label.setText(text)
            self.progress_bar.setRange(0, maximum)
            self.progress_bar.setValue(value)
        else:
            self.status_label.setText("")

        return None

    def append_output(self, project, text):
        if project is self.current_project():
            self.remove_live_line()
            self.output_text.moveCursor(QTextCursor.End)
            self.output_text.insertPlainText(text)
            self.show_live_line(project.live_line)
            self.output_text.moveCursor(QTextCursor.End)
            self.output_text.ensureCursorVisible()

        return None

    # The live line (kMC progress) is the last line of the output; every update replaces it in place

    def set_live_line(self, project, text):
        if project is self.current_project():
            self.remove_live_line()
            self.show_live_line(text)
            self.output_text.moveCursor(QTextCursor.End)
            self.output_text.ensureCursorVisible()

        return None

    def remove_live_line(self):
        if self.live_line_start is not None:
            cursor = self.output_text.textCursor()
            cursor.setPosition(self.live_line_start)
            cursor.movePosition(QTextCursor.End, QTextCursor.KeepAnchor)
            cursor.removeSelectedText()
            self.live_line_start = None

        return None

    def show_live_line(self, text):
        if text:
            cursor = self.output_text.textCursor()
            cursor.movePosition(QTextCursor.End)
            self.live_line_start = cursor.position()
            cursor.insertText(text)

        return None

    def show_progress(self, project, text, value, maximum):
        if project is self.current_project():
            self.status_label.setText(text)
            self.progress_bar.setRange(0, maximum)
            self.progress_bar.setValue(value)
            self.stop_button.setEnabled(project.run.status == "running")

        return None

    #-----------------------------------------------------
    # SCREENSHOT FUNCTION
    #-----------------------------------------------------

    #-----------------------------------------------------
    # SAVE AND EXPORT FUNCTIONS
    #-----------------------------------------------------

    def save_project(self):
        """Save the state of the view next to the results (EnGOAT_view.json), so that
        File > Open results reopens the structure exactly as it is shown now"""
        project = self.current_project()
        if project is None or not project.has("cube"):
            return None

        if project.run is not None and project.run.is_running():
            QMessageBox.information(self, "EnGOAT is running", "The view can be saved once the calculation has finished.")
            return None

        try:
            path = project.save_view_state()
        except OSError as error:
            QMessageBox.critical(self, "Could not save", str(error))
            return None

        self.statusBar().showMessage(f"View saved: {path}", 5000)
        return None

    def save_screenshot(self):
        project = self.current_project()
        if project is None:
            return None
        filename = files.save_file(self, "Save screenshot", "screenshot.png", "PNG Images (*.png)", project.location)
        if not filename:
            return
        project.viewer.plotter.screenshot(filename)
        return None

    #-----------------------------------------------------
    # TABS FUNCTIONS
    #-----------------------------------------------------

    # Tab closer: stops a running calculation, closes the dialogs of the project and releases its render window
    def close_tab(self, index):
        widget = self.tabs.widget(index)
        if widget is None:
            return None

        if widget.run is not None and widget.run.is_running():
            reply = QMessageBox.question(self, "EnGOAT is running", "EnGOAT is still running for this structure.\n\nStop it and close the tab?")
            if reply != QMessageBox.Yes:
                return None

        self.stop_animation()
        for key in [key for key in self.open_dialogs if key[0] == id(widget)]:
            self.open_dialogs.pop(key).close()
        self.level_figures.pop(id(widget), None)

        widget.shutdown()
        self.tabs.removeTab(index)
        widget.deleteLater()

        return None

    def closeEvent(self, event):
        running = [self.tabs.widget(i) for i in range(self.tabs.count())
                   if self.tabs.widget(i).run is not None and self.tabs.widget(i).run.is_running()]

        if running:
            reply = QMessageBox.question(self, "EnGOAT is running", f"{len(running)} EnGOAT calculation(s) still running.\n\nStop them and quit?")
            if reply != QMessageBox.Yes:
                event.ignore()
                return None

        for i in range(self.tabs.count()):
            self.tabs.widget(i).shutdown()

        event.accept()
        return None

    # Tells you which project you are in 
    def current_project(self):
        return self.tabs.currentWidget()
    
    def on_tab_changed(self):
        self.stop_animation()
        self.show_project_unit()
        self.update_energy_reference()
        self.central_stack.setCurrentWidget(self.tabs if self.tabs.count() else self.welcome)
        self.create_control_panel()
        self.update_menus()
        self.update_output_panel()

        return None

    #-----------------------------------------------------
    # CONTROL PANEL FUNCTIONS
    #-----------------------------------------------------

    def create_control_panel(self):
        project = self.current_project()
        self.update_energy_reference(project)                           #absolute energies of this structure

        # Create all widgets
        widgets = self.controls.build_control_panel(project)
        self.panel_widgets = widgets
        self.isosurface_widgets = widgets.get("isosurface_panel")
        self.volumetric_widgets = widgets.get("volumetric_panel")

        if "UC_panel" not in widgets:
            return None

        widgets["UC_panel"]["atoms_toggle"].stateChanged.connect(lambda state: project.set_visibility("atoms", bool(state)))
        widgets["UC_panel"]["choose_atoms_button"].clicked.connect(lambda _: self.open_atom_dialog())

        widgets["UC_panel"]["bonds_toggle"].stateChanged.connect(lambda state: project.set_visibility("bonds", bool(state)))
        widgets["UC_panel"]["choose_bonds_button"].clicked.connect(lambda: self.open_bond_dialog())

        if "isosurface_panel" not in widgets:
            return None

        # Connect widgets on the isosurface panel
        widgets["isosurface_panel"]["isosurface_toggle"].stateChanged.connect(lambda state: project.set_visibility("isosurface", bool(state)))
        widgets["isosurface_panel"]["isosurface_smooth"].stateChanged.connect(lambda state: self.update_isosurface("smooth", bool(state), widgets["isosurface_panel"]))
        widgets["isosurface_panel"]["isosurface_level_slider"].valueChanged.connect(lambda value: self.update_isosurface("level", value, widgets["isosurface_panel"]))
        widgets["isosurface_panel"]["color_button"].clicked.connect(lambda: self.update_isosurface("color", ControlPanel.choose_color(project.plotting_data["isosurface"]["color"]), widgets["isosurface_panel"]))
        widgets["isosurface_panel"]["opacity_slider"].valueChanged.connect(lambda value: self.update_isosurface("opacity", value, widgets["isosurface_panel"]))

        if "volumetric_panel" not in widgets:
            return None

        # Connect the widgets of the layers (in the volumetric data panel)
        layers_widgets = widgets["volumetric_panel"]["layers"]
        for layer in project.layers:
            row = layers_widgets["rows"][layer.ID]
            row["select"].clicked.connect(lambda _, layer=layer: project.select_layer(layer))
            row["show"].stateChanged.connect(lambda state, layer=layer: project.set_layer_shown(layer, bool(state)))
            row["delete"].clicked.connect(lambda _, layer=layer: project.delete_layer(layer))
        layers_widgets["add_button"].clicked.connect(lambda _: project.add_layer())
        layers_widgets["copy_button"].clicked.connect(lambda _: project.add_layer(copy_selected=True))

        # Connect the widgets in the volumetric data panel
        volumetric_widgets = widgets["volumetric_panel"]
        volumetric_widgets["view_mode_dropdown"].currentTextChanged.connect(lambda text: project.set_view_mode(VIEW_MODES.get(text, "volume")))
        volumetric_widgets["merge_tree_button"].clicked.connect(lambda _: self.plot_merge_tree())
        volumetric_widgets["basin_types_button"].clicked.connect(lambda _: self.open_basin_types_dialog())

        level_slider = volumetric_widgets["level_slider"]
        level_slider.sliderMoved.connect(lambda level: self.controls.update_level_labels(volumetric_widgets, level))
        level_slider.valueChanged.connect(lambda level: self.show_level(level))
        volumetric_widgets["play_button"].clicked.connect(lambda _: self.play_levels())

        self.connect_group_subpanels(project, volumetric_widgets)

    def connect_group_subpanels(self, project, volumetric_widgets):
        """Connect the widgets of the tunnel system and isolated group subpanels (also after they were built again
        for another energy level)"""

        widgets = {"TuTraSt_panel": volumetric_widgets}

        # Connect widgets in tunnel system subpanels
        for tunnel_system, tunnel_system_widgets in widgets["TuTraSt_panel"]["tunnel_systems"].items():
            tunnel_system_widgets["toggle"].stateChanged.connect(lambda state, ID = tunnel_system: project.set_group_visibility("tunnel_systems", ID, bool(state)))
            tunnel_system_widgets["choose_objects_button"].clicked.connect(lambda _, ID = tunnel_system: self.open_group_dialog(f"tunnel_systems", ID))
            tunnel_system_widgets["color_button"].clicked.connect(lambda _, ID = tunnel_system, ts_w = tunnel_system_widgets: self.update_group("tunnel_systems", ID, "color", ControlPanel.choose_color(project.plotting_data["tunnel_systems"][str(ID)]["color"]), ts_w))
            tunnel_system_widgets["opacity_slider"].valueChanged.connect(lambda value, ID = tunnel_system, ts_w = tunnel_system_widgets: self.update_group("tunnel_systems", ID, "opacity", value, ts_w))

            # MEPs section; the radio buttons use the "checked and f()" to only parse the checked button data
            tunnel_system_widgets["MEP_toggle"].stateChanged.connect(lambda state, ID = tunnel_system: project.set_group_visibility("MEPs", ID, bool(state)))
            for direction, direction_radio in tunnel_system_widgets["MEP_radio_button"].items():
                direction_radio.toggled.connect(lambda checked, d=direction, ID = tunnel_system, ts_w = tunnel_system_widgets: checked and self.update_group("tunnel_systems", ID, "MEP", d, ts_w))
            tunnel_system_widgets["plot_E_diagram_button"].clicked.connect(lambda _, ID = tunnel_system: self.plot_E_diagram(ID))

        # Connect the widgets of the isolated groups entry (all isolated groups at once)
        iso_widgets = widgets["TuTraSt_panel"]["isolated_groups"]
        if iso_widgets is not None:
            first_ID = lambda: str(next(iter(project.isolated_groups)))
            iso_widgets["toggle"].stateChanged.connect(lambda state: project.set_all_isolated_groups("visible", bool(state)))
            iso_widgets["choose_objects_button"].clicked.connect(lambda _: self.open_isolated_groups_dialog())
            iso_widgets["color_button"].clicked.connect(lambda _: self.update_isolated_groups("color", ControlPanel.choose_color(project.plotting_data["isolated_groups"][first_ID()]["color"]), iso_widgets))
            iso_widgets["opacity_slider"].valueChanged.connect(lambda value: self.update_isolated_groups("opacity", value, iso_widgets))


    def open_dialog(self, key, dialog_factory):
        key = (id(self.current_project()), key)          # every project has its own dialogs
        dialog = self.open_dialogs.get(key)

        if dialog is not None:
            dialog.raise_()
            dialog.activateWindow()
            return None

        dialog = dialog_factory()
        self.open_dialogs[key] = dialog

        dialog.finished.connect(
            lambda: self.open_dialogs.pop(key, None)
        )

        dialog.show()
        dialog.raise_()
        dialog.activateWindow()

        return None
    
    def open_basin_types_dialog(self):
        """Color basins by type (gui/dialogs/basin_types_dialog.py)"""
        project = self.current_project()
        self.open_dialog("basin_types", lambda: BasinTypesDialog(project, self))
        return None

    def open_atom_dialog(self):
        project = self.current_project()
        self.open_dialog(
            "atoms",
            lambda: AtomsDialog(project),
        )
    
        return None
    
    def open_bond_dialog(self):
        project = self.current_project()
        self.open_dialog(
            "bonds",
            lambda: BondsDialog(project))

        return None
    
    def open_group_dialog(self, group_type, ID):
        project = self.current_project()
        key = f"group_{group_type}_{ID}"
    
        self.open_dialog(
            key,
            lambda: GroupDialog(project, group_type, ID),
        )

        return None

    def update_isosurface(self, attribute, value, iso_widgets):
        project = self.current_project()

        # Change the plotting data
        isosurface_plotting_data = project.plotting_data["isosurface"]
        isosurface_plotting_data[attribute] = value
        project.set_plotting_data("isosurface", isosurface_plotting_data)

        # Update the label
        iso_widgets["isosurface_level_label"].setText(energy_label(project, isosurface_plotting_data["level"]))

        # Update the color button
        ControlPanel.set_button_color(iso_widgets["color_button"], isosurface_plotting_data["color"])

        return None

    def update_isolated_groups(self, attribute, value, iso_widgets):
        project = self.current_project()
        project.set_all_isolated_groups(attribute, value)
        ControlPanel.set_button_color(iso_widgets["color_button"], project.plotting_data["isolated_groups"][str(next(iter(project.isolated_groups)))]["color"])
        return None

    def open_isolated_groups_dialog(self):
        project = self.current_project()
        self.open_dialog(
            "group_isolated_groups",
            lambda: IsolatedGroupsDialog(project, open_group=lambda ID: self.open_group_dialog("isolated_groups", ID)),
        )
        return None

    def update_group(self, group_type, ID, attribute, value, group_widgets):
        project = self.current_project()

        project.set_group_style(group_type, ID, attribute, value)

        # Update the color button
        ControlPanel.set_button_color(group_widgets["color_button"], project.plotting_data[group_type][str(ID)]["color"])

        return None

    def plot_merge_tree(self):
        """Merge tree of the final result (basin and TS IDs are the same at every level) in the colors of the selected
        layer: the tunnel systems / isolated groups with a shown basin (all of them if none is shown), and a line at
        the layer's level"""
        project = self.current_project()

        final = project.final_data["EnGOAT_data"]
        visible = {group_type: {ID: any(project.visibility["individual_basins"][str(B)] for B in group["basin_list"])
                                for ID, group in final[group_type].items()}
                   for group_type in ("tunnel_systems", "isolated_groups")}
        if not any(shown for group in visible.values() for shown in group.values()):
            visible = {group_type: {ID: True for ID in final[group_type]} for group_type in ("tunnel_systems", "isolated_groups")}
        source = SimpleNamespace(visibility=visible,
                                 tunnel_systems=final["tunnel_systems"], isolated_groups=final["isolated_groups"],
                                 basin_data=final["basin_data"], TS_data=final["TS_data"],
                                 plotting_data=project.plotting_data)

        result = create_merge_trees(source, level_energy=project.level_energy(project.selected_layer.level))
        if result is not None:
            self.level_figures.setdefault(id(project), {})["merge_tree"] = result[0]

        return None

    #-----------------------------------------------------
    # ENERGY LEVELS AND LAYERS (gui/layers.py, FES_analysis/levels.py)
    #-----------------------------------------------------

    def show_level(self, level):
        """Slider released / animation frame: the selected layer at another energy level"""
        project = self.current_project()
        if project is None or project.selected_layer is None:
            return None
        project.set_layer_level(level)           # -> data_loaded("level") -> level_shown()

        return None

    def level_shown(self, project):
        """The selected layer shows another level: the group subpanels, the labels and the open plots follow;
        the dialogs of the old groups are closed (the Diffusion and Arrhenius windows stay: kMC belongs to the final
        result)"""

        for key in [key for key in self.open_dialogs if key[0] == id(project) and key[1].startswith("group_")]:
            self.open_dialogs.pop(key).close()

        volumetric_widgets = self.volumetric_widgets
        if volumetric_widgets is not None:
            volumetric_widgets.update(self.controls.build_group_subpanels())
            self.connect_group_subpanels(project, volumetric_widgets)
            slider = volumetric_widgets["level_slider"]
            slider.blockSignals(True)
            slider.setValue(project.selected_layer.level)
            slider.blockSignals(False)
            self.controls.update_level_labels(volumetric_widgets)
        self.controls.update_layer_rows()

        E = project.level_energy(project.selected_layer.level)
        set_level_line(self.level_figures.get(id(project), {}).get("merge_tree"), E)

        return None

    # --- Play (▶) and GIF files (gui/animation.py) ---

    def stop_animation(self):
        if self.player is not None:
            self.player.stop()
        return None

    def set_panel_frozen(self, frozen, keep=None):
        """Lock the control panel, the menus and the tabs while the flooding plays (keep: the ■ button stays usable).
        Unlocking restores what was enabled before."""

        if frozen:
            controls = []                           #only the controls, never their containers: a disabled container
                                                    #would make its children report "disabled" and stay so afterwards
            def walk(item):
                if isinstance(item, dict):
                    for value in item.values():
                        walk(value)
                elif isinstance(item, (list, tuple)):
                    for value in item:
                        walk(value)
                elif isinstance(item, CONTROL_TYPES) and item is not keep and item not in controls:
                    controls.append(item)

            walk(getattr(self, "panel_widgets", {}))
            self.frozen_widgets = [(item, item.isEnabled()) for item in controls]     #states before anything is disabled
            for item in controls:
                item.setEnabled(False)
        else:
            for item, enabled in getattr(self, "frozen_widgets", []):
                try:
                    item.setEnabled(enabled)
                except RuntimeError:                # deleted meanwhile
                    pass
            self.frozen_widgets = []
            if getattr(self, "panel_outdated", False):  # data arrived while playing (a running calculation)
                self.panel_outdated = False
                self.create_control_panel()

        for menu in self.menus.values():
            menu["menu"].setEnabled(not frozen)
        self.tabs.tabBar().setEnabled(not frozen)
        if not frozen:
            self.update_menus()

        return None

    def prepare_playback(self, project, levels):
        """Build all frames of the playback first (progress dialog): playing is then only switching frames"""
        dialog = QProgressDialog("Preparing the animation...", "Cancel", 0, len(levels), self)
        dialog.setWindowModality(Qt.WindowModal)
        dialog.setMinimumDuration(300)

        def progress(done, total):
            dialog.setValue(done)
            QApplication.processEvents()
            return not dialog.wasCanceled()

        prepared = project.start_playback(levels, progress)
        dialog.close()
        return prepared

    def play_levels(self):
        """▶: the flooding of the selected layer, from the lowest level up to its level, with the objects that are shown
        now (in their colors); the other layers, atoms and the isosurface stay. The control panel is locked; at the end
        (or ■) everything is as before."""
        project = self.current_project()
        if self.player is not None:             # ■: stop
            self.stop_animation()
            return None

        low, _ = project.level_range()
        end = project.selected_layer.level
        if end <= low:
            return None
        levels = animation.level_steps(low, end)

        button = self.volumetric_widgets["play_button"]
        self.set_panel_frozen(True, keep=button)
        if not self.prepare_playback(project, levels):
            self.set_panel_frozen(False)
            return None
        button.setText("■")

        def frame(index):
            project.playback_frame(index)
            project.viewer.set_overlay_text(f"E = {units.energy_with_unit(project.level_energy(levels[index]), 1)}")

        def finished():
            self.player = None
            project.stop_playback()
            project.viewer.set_overlay_text("")
            try:
                button.setText("▶")
            except RuntimeError:
                pass
            self.set_panel_frozen(False)

        self.player = animation.Player(range(len(levels)), frame, animation.LEVELS_INTERVAL, finished=finished,
                                       hold=animation.HOLD_LAST)
        self.player.start()

        return None

    def export_data(self):
        """File > Export data...: the chosen files, results, visualization data and flooding GIF
        (gui/dialogs/export_dialog.py), copied to the chosen folder (the output folder by default)"""
        project = self.current_project()
        self.stop_animation()
        dialog = ExportDialog(project, self)
        if dialog.exec() != QDialog.Accepted:
            return None
        choice = dialog.choices()
        folder = choice["folder"]
        stem = Path(project.location).name if project.location is not None else "EnGOAT"
        written = []
        try:
            folder.mkdir(parents=True, exist_ok=True)
            from_unit, to_unit = choice["cube_unit"]
            for path in choice["files"]:
                if from_unit == to_unit:
                    written.append(copy_file(path, folder / path.name))
                else:
                    written.append(convert_cube(path, folder / f"{path.stem}_{unit_suffix(to_unit)}.cube", from_unit, to_unit))
            if choice["results"]:
                written.append(self.export_results(project, folder, matrices=False))
            if choice["visualization"]:
                target = folder / f"{stem}_visualization"
                target.mkdir(exist_ok=True)
                self.export_results(project, target, matrices=True)
                if choice["view"]:
                    project.save_view_state(target)
                written.append(target)
        except OSError as error:
            QMessageBox.critical(self, "Could not export", str(error))
            return None

        gif = choice["gif"]
        if gif is not None:
            name = "isosurface" if gif == "isosurface" else f"layer{gif.ID}_flooding"
            path = folder / f"{stem}_{name}.gif"
            done = self.write_isosurface_gif(project, path) if gif == "isosurface" else self.write_layer_gif(project, gif, path)
            if done:
                written.append(path)

        if written:
            self.statusBar().showMessage(f"Exported to {folder}: " + ", ".join(Path(p).name for p in written), 8000)
        return None

    @staticmethod
    def export_results(project, folder, matrices):
        """EnGOAT_data.json (and the NumPy_matrices folder) in folder: copies of the saved files (written from the
        results if there are none)"""
        source = Path(project.location) if project.location is not None else None
        files = [data_model.DATA_FILE] + ([str(Path(data_model.MATRIX_FOLDER) / name) for name in data_model.MATRIX_FILES.values()]
                                          if matrices else [])
        if source is not None and all((source / name).exists() for name in files[:1]):
            for name in files:
                if (source / name).exists():
                    (folder / name).parent.mkdir(parents=True, exist_ok=True)
                    copy_file(source / name, folder / name)
        else:
            data_model.save(project.final_data["EnGOAT_data"], project.final_data["matrices"] if matrices else None,
                            folder=str(folder))
        return folder / data_model.DATA_FILE

    def write_layer_gif(self, project, layer, path):
        """GIF of what ▶ plays for a layer (the layer growing up to its level, everything else static)"""
        low, _ = project.level_range()
        if layer.level <= low:
            QMessageBox.information(self, "Flooding GIF", f"{layer.name()} is at the lowest level: there is nothing to play.")
            return False
        selected = project.selected_layer
        project.select_layer(layer)                     #the playback is of the selected layer
        levels = animation.level_steps(low, layer.level)
        written = False
        if self.prepare_playback(project, levels):
            try:
                written = animation.save_gif(str(path), project.viewer, range(len(levels)),
                                             lambda index: (project.playback_frame(index),
                                                            project.viewer.set_overlay_text(f"E = {units.energy_with_unit(project.level_energy(levels[index]), 1)}")),
                                             animation.GIF_FRAME_TIME, parent=self, title="Saving the flooding GIF")
            except (OSError, ValueError, ImportError) as error:
                QMessageBox.critical(self, "Could not save the GIF", str(error))
            finally:
                project.stop_playback()
                project.viewer.set_overlay_text("")
        project.select_layer(selected)
        return written

    def write_isosurface_gif(self, project, path):
        """GIF of the isosurface flooding from the lowest level up to the level of the selected layer (the final level
        before the TuTraSt analysis); everything else static"""
        end = project.selected_layer.level if project.selected_layer is not None else project.metadata["N_levels"]
        shown = (project.visibility["isosurface"], project.plotting_data["isosurface"]["level"])

        def frame(level):
            project.visibility["isosurface"] = True
            project.plotting_data["isosurface"]["level"] = level
            project.viewer.update_all_actors()
            project.viewer.set_overlay_text(f"E = {units.energy_with_unit(project.level_energy(level), 1)}")

        written = False
        try:
            written = animation.save_gif(str(path), project.viewer, animation.level_steps(1, end), frame,
                                         animation.GIF_FRAME_TIME, parent=self, title="Saving the isosurface GIF")
        except (OSError, ValueError, ImportError) as error:
            QMessageBox.critical(self, "Could not save the GIF", str(error))
        finally:
            project.visibility["isosurface"], project.plotting_data["isosurface"]["level"] = shown
            project.viewer.set_overlay_text("")
            project.viewer.update_all_actors()
        return written

    def plot_E_diagram(self, ID):
        project = self.current_project()
        
        direction = project.plotting_data["tunnel_systems"][ID]["MEP"]
        if direction is None:       # no MEP for this tunnel system
            return None
        MEP = project.tunnel_systems[ID]["MEPs"][direction]

        # In the colors of the basins and transition states as drawn (a shown MEP: TS black, View > Color MEPs)
        plot_MEP_energy_diagram(MEP, direction, project.MEP_plotting_data(ID), project.basin_data, project.TS_data, project.metadata["grid_shape"])

        return None
        
    #-----------------------------------------------------
    # DROPDOWN MENU FUNCTIONS
    #-----------------------------------------------------

    def create_menus(self):

        menubar = self.menuBar()
        menubar.setNativeMenuBar(False)

        menus = {}

        # --- File menu ---

        file_menu = menubar.addMenu("File")
        
        file_actions = {}

        # New calculation submenu: from a cube file (EnGOAT), a CIF file (energy grid, then EnGOAT) or an MD
        # trajectory (free energy grid, then EnGOAT); Open results: an earlier calculation
        self.new_calculation_menu = QMenu("New calculation", self)
        self.new_calculation_menu.setToolTipsVisible(True)

        load_cube_action = QAction("From cube file...", self)
        load_cube_action.setToolTip("Analyse the energy grid of a cube file")
        load_cif_action = QAction("From CIF file...", self)
        load_cif_action.setToolTip("Compute the energy grid of a probe in the structure (UFF or MACE), then analyse it")
        load_trajectory_action = QAction("From MD trajectory...", self)
        load_trajectory_action.setToolTip("Free energy grid of the mobile atoms of an MD trajectory (.xyz) with the CIF "
                                          "of the structure, then EnGOAT")
        open_results_action = QAction("Open results...", self)
        open_results_action.setShortcut("Ctrl+O")
        open_results_action.setToolTip("Open the results of an earlier calculation (EnGOAT_data.json)")

        self.new_calculation_menu.addAction(load_cube_action)
        self.new_calculation_menu.addAction(load_cif_action)
        self.new_calculation_menu.addAction(load_trajectory_action)

        rerun_action = QAction("Rerun FES Analysis...", self)
        rerun_action.setToolTip("The analysis again on the energy grid of this calculation, with new parameters")

        save_action = QAction("Save view", self)
        save_action.setShortcut("Ctrl+S")
        save_action.setToolTip("Save the current view as EnGOAT_view.json in the output folder "
                               "(reopen with File > Open results)")
        save_screenshot_action = QAction("Screenshot", self)
        export_action = QAction("Export data...", self)
        export_action.setToolTip("Cube files, results, visualization data and flooding GIFs, to a folder of your choice")

        file_actions["load_cube"] = load_cube_action
        file_actions["load_cif"] = load_cif_action
        file_actions["load_trajectory"] = load_trajectory_action
        file_actions["open_results"] = open_results_action
        file_actions["rerun"] = rerun_action
        file_actions["save"] = save_action
        file_actions["save_screenshot"] = save_screenshot_action
        file_actions["export_data"] = export_action

        quit_action = QAction("Quit", self)
        quit_action.setShortcut("Ctrl+Q")
        file_actions["quit"] = quit_action

        file_menu.setToolTipsVisible(True)
        file_menu.addMenu(self.new_calculation_menu)
        file_menu.addAction(open_results_action)
        file_menu.addSeparator()
        file_menu.addAction(rerun_action)
        file_menu.addSeparator()
        file_menu.addAction(save_action)
        file_menu.addAction(save_screenshot_action)
        file_menu.addAction(export_action)
        file_menu.addSeparator()
        file_menu.addAction(quit_action)

        load_cube_action.triggered.connect(self.load_cube_file)
        load_cif_action.triggered.connect(self.load_CIF_file)
        load_trajectory_action.triggered.connect(self.load_trajectory_file)
        open_results_action.triggered.connect(lambda: self.load_results())
        rerun_action.triggered.connect(lambda: self.rerun_EnGOAT())
        save_action.triggered.connect(lambda: self.save_project())
        save_screenshot_action.triggered.connect(self.save_screenshot)
        export_action.triggered.connect(lambda: self.export_data())
        quit_action.triggered.connect(self.close)

        menus["file"] = {"menu": file_menu, "actions": file_actions}

        # --- View menu: how things are shown, not what is computed: energies (gui/units.py), colors
        # (gui/coloring.py), the unit cell, the rendering quality of the 3D view (gui/render_quality.py) ---

        view_menu = menubar.addMenu("View")
        view_menu.setToolTipsVisible(True)

        view_menu.addMenu(self.create_energy_unit_menu())
        absolute_action = QAction("Absolute energies", self)
        absolute_action.setCheckable(True)
        absolute_action.setChecked(units.absolute())
        absolute_action.setToolTip("Show the energies on the absolute scale of the cube file (shifted by its minimum) "
                                   "instead of relative to the global minimum")
        absolute_action.toggled.connect(self.set_absolute_energies)
        view_menu.addAction(absolute_action)
        view_menu.addSeparator()

        view_menu.addMenu(self.create_color_scheme_menu())
        view_menu.addMenu(self.create_MEP_coloring_menu())
        view_menu.addSeparator()

        # unit cell: act on the current tab (enabled and checked by update_menus)
        show_uc_outline_action = QAction("Show unit cell outline", self)
        show_uc_outline_action.setCheckable(True)
        show_uc_outline_action.toggled.connect(lambda state: self.set_unit_cell_visibility("UC_outline", state))
        show_uc_parameters_action = QAction("Show unit cell parameters", self)
        show_uc_parameters_action.setCheckable(True)
        show_uc_parameters_action.toggled.connect(lambda state: self.set_unit_cell_visibility("UC_parameters", state))
        create_supercell_action = QAction("Create a supercell...", self)
        create_supercell_action.triggered.connect(lambda _: self.open_supercell_dialog())
        for action in (show_uc_outline_action, show_uc_parameters_action, create_supercell_action):
            action.setEnabled(False)
            view_menu.addAction(action)
        view_menu.addSeparator()

        view_menu.addMenu(self.create_render_quality_menu())
        view_menu.aboutToShow.connect(self.update_unit_cell_actions)

        menus["view"] = {"menu": view_menu, "actions": {"absolute_energies": absolute_action,
                                                        "show_uc_outline": show_uc_outline_action,
                                                        "show_uc_parameters": show_uc_parameters_action,
                                                        "create_supercell": create_supercell_action}}

        # --- Diffusion menu (filled by update_menus) ---

        diffusion_menu = menubar.addMenu("Diffusion")

        diffusion_menu.setEnabled(False)

        menus["diffusion"] = {"menu": diffusion_menu, "actions": {}}

        # --- Help menu ---

        help_menu = menubar.addMenu("Help")
        github_action = QAction("EnGOAT on GitHub", self)
        github_action.setToolTip(GITHUB_URL)
        github_action.triggered.connect(lambda: QDesktopServices.openUrl(QUrl(GITHUB_URL)))
        issues_action = QAction("Report a problem", self)
        issues_action.setToolTip(GITHUB_URL + "/issues")
        issues_action.triggered.connect(lambda: QDesktopServices.openUrl(QUrl(GITHUB_URL + "/issues")))
        about_action = QAction("About EnGOAT", self)
        about_action.triggered.connect(self.show_about)
        help_menu.addAction(github_action)
        help_menu.addAction(issues_action)
        help_menu.addSeparator()
        help_menu.addAction(about_action)

        menus["help"] = {"menu": help_menu, "actions": {"github": github_action, "issues": issues_action,
                                                        "about": about_action}}

        # --- save menus ---

        self.menus = menus

        return None
    
    def show_about(self):
        QMessageBox.about(self, "About EnGOAT", f"""
            <h3 style="margin-bottom: 0">EnGOAT</h3>
            <p style="margin-top: 2px"><i>Energy GeOmetry Analysis Toolkit</i></p>
            <p>EnGOAT shows where mobile atoms, ions and molecules sit in crystalline materials, and how they
            move through them. It turns a potential or free energy surface into basins, transition states and
            diffusion pathways, and computes the self-diffusion coefficients from them.</p>
            <p><b>Workflow</b></p>
            <ul>
                <li><b>Grid preparation</b>: energy grids from CIF files (UFF or MACE), the multi-particle
                    correction, and free energy grids from MD trajectories</li>
                <li><b>TuTraSt analysis</b>: basins, transition states and tunnel systems</li>
                <li><b>Geometry and graph analysis</b>: volumes, surfaces, minimum energy pathways, merge trees</li>
                <li><b>Kinetic Monte Carlo</b>: diffusion coefficients and Arrhenius plots</li>
            </ul>
            <p>Source code, new versions and help: <a href="{GITHUB_URL}">{GITHUB_URL}</a><br>
            Found a problem? <a href="{GITHUB_URL}/issues">Report it on GitHub</a>.</p>
            """)

    def create_color_scheme_menu(self):
        """View > Color scheme: the colors of Color basins by type and of the MEPs, and the default color of the
        basins, transition states, tunnel systems and isolated groups"""
        menu = QMenu("Color scheme", self)
        menu.setToolTip("Colors of the basin types and the MEPs, and the default color of basins and groups")
        group = QActionGroup(self)
        group.setExclusive(True)
        for name, (label, _) in PALETTES.items():
            action = QAction(label, self)
            action.setCheckable(True)
            action.setChecked(name == coloring.scheme())
            action.triggered.connect(lambda _, name=name: self.set_color_scheme(name))
            group.addAction(action)
            menu.addAction(action)
        return menu

    def update_unit_cell_actions(self):
        """The unit cell items of the View menu show the state of the current tab (also when the menu opens: the control
        panel can switch the unit cell outline too); True if the tab has a structure"""
        project = self.current_project()
        view_actions = self.menus["view"]["actions"]
        has_structure = project is not None and project.has("cube")
        for key, visibility in (("show_uc_outline", "UC_outline"), ("show_uc_parameters", "UC_parameters")):
            action = view_actions[key]
            action.setEnabled(has_structure)
            action.blockSignals(True)                       #showing the state of this tab, not changing it
            action.setChecked(has_structure and bool(project.visibility[visibility]))
            action.blockSignals(False)
        view_actions["create_supercell"].setEnabled(has_structure)
        return has_structure

    def set_unit_cell_visibility(self, key, state):
        """View > Show unit cell outline / parameters, for the current tab"""
        project = self.current_project()
        if project is not None and project.has("cube"):
            project.set_visibility(key, state)
        return None

    def create_render_quality_menu(self):
        """View > Rendering quality: high quality, or fast for computers on which the 3D view lags (kept between
        sessions)"""
        menu = QMenu("Rendering quality", self)
        menu.setToolTipsVisible(True)
        tips = {"high": "Exact transparency (depth peeling), smoothed edges and atom outlines",
                "fast": "For computers on which the 3D view lags: no depth peeling, no smoothed edges, no atom outlines, "
                        "coarser atom spheres (for structures opened afterwards)"}
        group = QActionGroup(self)
        group.setExclusive(True)
        for mode, label in render_quality.MODES.items():
            action = QAction(label, self)
            action.setCheckable(True)
            action.setChecked(mode == render_quality.mode())
            action.setToolTip(tips[mode])
            action.triggered.connect(lambda _, mode=mode: self.set_render_quality(mode))
            group.addAction(action)
            menu.addAction(action)
        return menu

    def set_render_quality(self, mode):
        """View > Rendering quality, applied at once to the 3D view of every tab"""
        if mode == render_quality.mode():
            return None
        render_quality.set_mode(mode)
        for index in range(self.tabs.count()):
            viewer = getattr(self.tabs.widget(index), "viewer", None)
            if viewer is not None:
                viewer.apply_render_quality()
        self.statusBar().showMessage(f"Rendering quality: {render_quality.MODES[mode]}", 4000)
        return None

    def create_MEP_coloring_menu(self):
        """View > Color MEPs: the basins of a shown MEP by symmetry type, each in its own color, or not colored"""
        menu = QMenu("Color MEPs", self)
        menu.setToolTipsVisible(True)
        tips = {"symmetry": "Basins that are equivalent by symmetry get the same color (as in Color basins by type)",
                "basins": "Every basin of the path gets its own color, in the order of the path",
                "off": "The basins of the path keep their own colors"}
        group = QActionGroup(self)
        group.setExclusive(True)
        for mode, label in coloring.MEP_MODES.items():
            action = QAction(label, self)
            action.setCheckable(True)
            action.setChecked(mode == coloring.MEP_mode())
            action.setToolTip(tips[mode])
            action.triggered.connect(lambda _, mode=mode: self.set_MEP_coloring(mode))
            group.addAction(action)
            menu.addAction(action)
        return menu

    def set_color_scheme(self, name):
        """Another color scheme, drawn at once in every tab: the objects that still have the default color get the new
        one, the basins colored by type and the MEPs the colors of the new scheme (Project.replace_scheme_colors); the
        open dialogs are closed (they open again with the new colors)"""
        if name == coloring.scheme():
            return None
        old = coloring.default_color()
        coloring.set_scheme(name)
        for key in list(self.open_dialogs):
            self.open_dialogs.pop(key).close()
        for index in range(self.tabs.count()):
            project = self.tabs.widget(index)
            if getattr(project, "viewer", None) is not None:
                project.replace_scheme_colors(old, coloring.default_color())
                if project.has("TuTraSt"):
                    project.MEP_changed.emit()                          #the energy diagrams of the tunnel systems
        self.create_control_panel()
        self.statusBar().showMessage(f"Color scheme: {PALETTES[name][0]}", 4000)
        return None

    def set_MEP_coloring(self, mode):
        """View > Color MEPs, for the MEPs of every tab"""
        coloring.set_MEP_mode(mode)
        for index in range(self.tabs.count()):
            project = self.tabs.widget(index)
            if getattr(project, "viewer", None) is not None and project.has("TuTraSt"):
                project.viewer.update_all_actors()
                project.MEP_changed.emit()                              #the energy diagrams of the tunnel systems
        return None

    def create_energy_unit_menu(self):
        """View > Energy unit: the unit of all energies shown (dialogs, control panel, 3D view, plots; gui/units.py)"""
        menu = QMenu("Energy unit", self)
        menu.setToolTip("Unit of the energies shown in the dialogs, the control panel, the 3D view and the plots")
        group = QActionGroup(self)
        group.setExclusive(True)
        self.energy_unit_actions = {}
        for name in units.UNITS:
            action = QAction(name, self)
            action.setCheckable(True)
            action.setChecked(name == units.unit())
            action.triggered.connect(lambda _, name=name: self.set_energy_unit(name))
            group.addAction(action)
            menu.addAction(action)
            self.energy_unit_actions[name] = action
        return menu

    def set_energy_unit(self, name):
        """Show the energies of the current tab in another unit (every tab has its own; the unit chosen last is also
        that of results without their own unit): the open dialogs and plots are closed (they open again in the new
        unit), the control panel and the energy labels of the 3D view are rebuilt"""
        project = self.current_project()
        if project is not None:
            project.energy_unit = name
        if name == units.unit():
            return None
        units.set_unit(name)
        self.refresh_energy_display()
        self.statusBar().showMessage(f"Energies are shown in {name}.", 4000)
        return None

    def set_absolute_energies(self, on):
        """View > Absolute energies: energies of states relative to the global minimum of the grid (EnGOAT's own
        scale), or on the absolute scale of the cube file, i.e. shifted by its minimum (E_min_cube)"""
        if bool(on) == units.absolute():
            return None
        units.set_absolute(on)
        self.refresh_energy_display()
        if on:
            self.statusBar().showMessage(f"Absolute energies: shifted by the cube minimum, "
                                         f"{units.with_unit(units.reference())}.", 6000)
        else:
            self.statusBar().showMessage("Energies relative to the global minimum of the grid.", 4000)
        return None

    def show_project_unit(self, project=None):
        """Switch the display unit to that of a tab (default: the current one): the energy labels of its 3D view are
        made again if they were made in another unit, and the View > Energy unit menu shows the unit"""
        project = self.current_project() if project is None else project
        if project is None or project is not self.current_project():
            return None
        name = getattr(project, "energy_unit", None) or units.unit()
        if name != units.unit():
            units.set_unit(name, remember=False)
            if getattr(project, "viewer", None) is not None and project.has("TuTraSt"):
                project.viewer.update_energy_labels()
        for unit_name, action in getattr(self, "energy_unit_actions", {}).items():
            action.setChecked(unit_name == units.unit())
        return None

    def update_energy_reference(self, project=None):
        """The cube minimum of a structure (default: the current one) as the reference of the absolute energies
        (gui/units.py). Results without it (older versions) are shown relative to their minimum."""
        project = self.current_project() if project is None else project
        metadata = getattr(project, "metadata", None) if project is not None else None
        previous = units.reference()
        units.set_reference(metadata.get("E_min_cube") if isinstance(metadata, dict) else None)
        if (units.absolute() and units.reference() != previous and getattr(project, "viewer", None) is not None
                and project.has("TuTraSt")):
            project.viewer.update_energy_labels()                       #labels made with another structure's minimum
        return units.reference()

    def refresh_energy_display(self):
        """After a change of the energy unit or scale: the open dialogs and plots are closed (they open again with the
        new energies), the control panel and the energy labels of the 3D views are rebuilt"""
        self.stop_animation()
        for key in list(self.open_dialogs):
            self.open_dialogs.pop(key).close()
        import matplotlib.pyplot as plt
        plt.close("all")
        self.level_figures.clear()
        shown = units.unit()
        for index in range(self.tabs.count()):
            project = self.tabs.widget(index)
            if getattr(project, "viewer", None) is not None and project.has("TuTraSt"):
                self.update_energy_reference(project)                  #each structure has its own cube minimum
                units.set_unit(project.energy_unit or shown, remember=False)   #and its own unit
                project.viewer.update_energy_labels()
        units.set_unit(shown, remember=False)
        self.update_energy_reference()
        self.create_control_panel()
        self.update_menus()
        return None

    def update_menus(self):
        project = self.current_project()

        # --- File menu: Save / Screenshot / Export data need a project; Save and Export a finished one ---
        file_actions = self.menus["file"]["actions"]
        running = project is not None and project.run is not None and project.run.is_running()
        file_actions["save"].setEnabled(project is not None and project.has("cube") and not running)
        file_actions["save_screenshot"].setEnabled(project is not None and project.has("cube"))
        file_actions["export_data"].setEnabled(project is not None and project.has("TuTraSt") and not running)
        file_actions["rerun"].setEnabled(project is not None and project.has("cube") and not running
                                         and project.location is not None)

        # --- View menu: the unit cell items act on the current tab ---
        has_structure = self.update_unit_cell_actions()

        if not has_structure:
            self.menus["diffusion"]["menu"].clear()
            self.menus["diffusion"]["menu"].setEnabled(False)

            return None

        # --- Diffusion menu: kMC results, the MD diffusion (trajectory input), Run kMC simulations ---

        menu = self.menus["diffusion"]["menu"]
        menu.clear()
        MD_data = self.MD_diffusion(project)
        menu.setEnabled(project.kMC_data is not None or MD_data is not None or project.has("TuTraSt"))
        menu.setToolTipsVisible(True)
        diffusion_actions = {}

        if project.kMC_data is not None:
            for temperature in project.kMC_data:
                action = QAction(f"T = {float(temperature):g}", self)
                action.triggered.connect(lambda _, temperature=temperature: self.open_diffusion_dialog(temperature))
                menu.addAction(action)
                diffusion_actions[temperature] = action

            action = QAction(f"Arrhenius plot", self)
            action.triggered.connect(lambda _: self.open_arrhenius_dialog())
            action.setEnabled(len(project.kMC_data) >= 2)
            menu.addAction(action)

        if MD_data is not None:
            if not menu.isEmpty():
                menu.addSeparator()
            self.add_MD_diffusion_action(MD_data)

        if project.has("TuTraSt"):
            if not menu.isEmpty():
                menu.addSeparator()
            action = QAction("Run kMC simulations...", self)
            reason = self.kMC_unavailable(project)
            action.setEnabled(reason is None)
            action.setToolTip(reason or "More kMC simulations on these results (other temperatures, steps or runs)")
            action.triggered.connect(lambda _: self.open_kMC_dialog())
            menu.addAction(action)
            diffusion_actions["run_kMC"] = action

        self.menus["diffusion"]["actions"] = diffusion_actions

        return None

    def open_diffusion_dialog(self, temperature):
        project = self.current_project()
    
        self.open_dialog(
            f"diffusion_{temperature}",
            lambda: DiffusionDialog(project, temperature, parent=self)
        )
    
        return None

    def MD_diffusion(self, project):
        """MD_diffusion.json in the output folder of a structure (MD trajectory input), or None"""
        location = getattr(project, "location", None)
        if location is None:
            return None
        path = Path(location) / "MD_diffusion.json"
        if not path.exists():
            return None
        try:
            with open(path, encoding="utf-8") as f:
                return json.load(f)
        except (OSError, ValueError):
            return None

    def add_MD_diffusion_action(self, MD_data):
        action = QAction(f"MD diffusion (T = {float(MD_data.get('temperature', 0)):g})", self)
        action.setToolTip("Diffusion coefficients and MSDs of the MD trajectory itself")
        action.triggered.connect(lambda _: self.open_MD_diffusion_dialog())
        self.menus["diffusion"]["menu"].addAction(action)
        return action

    def open_MD_diffusion_dialog(self):
        project = self.current_project()
        MD_data = self.MD_diffusion(project)
        if MD_data is None:
            return None
        self.open_dialog(
            "MD diffusion",
            lambda: DiffusionDialog(project, MD_data.get("temperature", 0), parent=self, MD_data=MD_data)
        )
        return None

    def kMC_unavailable(self, project):
        """Why Run kMC simulations cannot be used for a project now, or None"""
        if project.run is not None and project.run.is_running():
            return "Wait until the calculation of this tab is finished"
        if project.location is None or not (Path(project.location) / "EnGOAT_data.json").exists():
            return "The results of this tab are not saved in a folder (EnGOAT_data.json)"
        if not project.final_data["EnGOAT_data"]["tunnel_systems"]:
            return "No tunnel systems: there is no diffusion to simulate"
        return None

    def open_kMC_dialog(self):
        """Diffusion > Run kMC simulations: kMC at new temperatures (or with more steps / runs) on the results of this
        tab, without repeating the analysis (gui/dialogs/kmc_dialog.py)"""
        project = self.current_project()
        if project is None or self.kMC_unavailable(project) is not None:
            return None
        dialog = KMCDialog(project, parent=self)
        if not dialog.exec():
            return None
        self.start_kMC(project, dialog.parameters())
        return None

    def start_kMC(self, project, parameters):
        """kMC simulations in a separate process; every finished temperature is added to the Diffusion menu.
        The tab gets no "(stopped)" or "(failed)": its analysis is complete either way (status bar and output panel)."""
        index = self.tabs.indexOf(project)
        self.tabs.setTabText(index, f"{self.tabs.tabText(index)} (running)")

        run = EnGOATRun(project, parameters, kMC_only=True)
        project.run = run
        run.log.connect(lambda text, project=project: self.append_output(project, text))
        run.live.connect(lambda text, project=project: self.set_live_line(project, text))
        run.progress.connect(lambda text, value, maximum, project=project: self.show_progress(project, text, value, maximum))
        run.finished.connect(lambda status, message, project=project: self.EnGOAT_finished(project, "finished"))

        self.update_menus()
        self.update_output_panel()
        self.output_dock.show()
        run.start()
        return None

    def open_arrhenius_dialog(self):
        project = self.current_project()

        self.open_dialog(
            f"Arrhenius Plot",
            lambda: ArrheniusDialog(project, parent=self)
        )
        return None

    def open_supercell_dialog(self):
        project = self.current_project()

        self.open_dialog(
            "supercell",
            lambda: SupercellDialog(project, parent=self)
        )

        return None
