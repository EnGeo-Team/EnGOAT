"""
Dialog for an MD trajectory (File > New calculation > From MD trajectory): free energy grid and TuTraSt parameters.

    Structure (always shown)    trajectory (.xyz), CIF file (framework, cell, symmetry), output folder, and what was
                                read: the CIF (formula, space group, cell) and the first frame (atoms, frames, supercell)
    page 1  Mobile atoms        element (default Li), MD temperature, frames to use (empty: all), time between frames
                                (optional: MD diffusion coefficients, Diffusion > MD diffusion)
            Grid                number of grid points along a, b and c (default: closest to 0.2 A among the counts
                                that keep all symmetry operations of the framework), symmetry averaging of the counts
            Alignment           optional: supercell and the MD coordinates of the CIF origin (empty: detected / matched
                                to the framework; needed e.g. for a trajectory of the mobile atoms only)
    page 2  TuTraSt parameters  TuTraSt and kMC (EnGOATParameters with CIF_DEFAULTS, mass from the element)

The free energy grid is computed in the EnGOAT process before the analysis (Grid_preparation/Trajectory_histogram/trajectory.py).
Run EnGOAT returns RUN; parameters() then gives the keyword arguments of EnGOAT.run() including "sampling".
Open existing results returns OPEN_RESULTS (EnGOAT_data.json already in the output folder).
"""
import os
from pathlib import Path

import numpy as np
from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QFormLayout, QGroupBox, QLabel, QLineEdit, QPushButton, QSpinBox,
    QMessageBox, QStackedWidget, QWidget, QCheckBox, QDoubleSpinBox, QSizePolicy
)

from gui.dialogs.engoat_dialog import EnGOATParameters, DEFAULTS, CIF_DEFAULTS, STYLE, fit_to_contents, two_columns
from gui.dialogs.cif_dialog import read_structure
from Grid_preparation import grid as grid_tools
from Grid_preparation.Trajectory_histogram import trajectory as traj_tools
from gui import files




def find_CIF(trajectory_file):
    """The only CIF file in the folder of the trajectory (or its parent folder), or None"""
    for folder in (Path(trajectory_file).parent, Path(trajectory_file).parent.parent):
        files = sorted(folder.glob("*.cif"))
        files = [f for f in files if not f.stem.endswith("_P1")]       #EnGOAT's own expanded copies
        if len(files) == 1:
            return str(files[0])
    return None


class TrajectoryDialog(QDialog):
    RUN = 1                                         #result codes of exec()
    OPEN_RESULTS = 2

    def __init__(self, parent, trajectory_file):
        super().__init__(parent)
        self.setWindowTitle("New calculation – MD trajectory")
        self.setMinimumWidth(540)
        self.setStyleSheet(STYLE)
        self.trajectory_file = str(trajectory_file)
        self.CIF_file = None
        self.structure = None
        self.trajectory_info = None
        self.mass_element = None                    #element whose mass is in the particle mass field

        self.create_ui()
        self.set_trajectory(self.trajectory_file)
        CIF_file = find_CIF(self.trajectory_file)
        if CIF_file:
            self.set_CIF(CIF_file, quiet=True)

    # ------------------------------------------------------------------
    # UI
    # ------------------------------------------------------------------

    def create_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        # --- Files ---
        file_group = QGroupBox("Structure")
        file_layout = QFormLayout(file_group)
        self.trajectory_edit, row = self.file_row(self.browse_trajectory)
        file_layout.addRow("Trajectory (.xyz):", row)
        self.cif_edit, row = self.file_row(self.browse_CIF_file)
        self.cif_edit.setPlaceholderText("required: framework atoms, unit cell and symmetry")
        file_layout.addRow("CIF file:", row)
        self.output_edit = QLineEdit()
        output_button = QPushButton("Browse")
        output_button.clicked.connect(self.browse_output_folder)
        output_row = QHBoxLayout()
        output_row.addWidget(self.output_edit)
        output_row.addWidget(output_button)
        file_layout.addRow("Output folder:", output_row)
        self.structure_info = QLabel("")
        self.structure_info.setObjectName("hint")
        self.structure_info.setWordWrap(True)
        file_layout.addRow(self.structure_info)
        layout.addWidget(file_group)

        self.step_label = QLabel()                              #Step 1 of 2: ... (show_page)
        self.step_label.setStyleSheet("font-weight: bold;")
        layout.addWidget(self.step_label)
        self.pages = QStackedWidget()
        layout.addWidget(self.pages, 1)

        # --- Page 1: mobile atoms and grid ---
        page = QWidget()
        page_layout = QVBoxLayout(page)
        page_layout.setContentsMargins(0, 0, 0, 0)
        page_layout.setSpacing(8)
        self.pages.addWidget(page)

        mobile_group = QGroupBox("Mobile atoms")
        mobile_form = QFormLayout(mobile_group)
        self.element_edit = QLineEdit("Li")
        self.element_edit.setToolTip("Element of the diffusing atoms (all atoms of this element in the trajectory); "
                                     "all other atoms are the framework")
        self.element_edit.editingFinished.connect(self.update_info)
        self.temperature = QDoubleSpinBox()
        self.temperature.setRange(1.0, 100000.0)
        self.temperature.setDecimals(1)
        self.temperature.setSuffix(" K")
        self.temperature.setValue(300.0)
        self.temperature.setToolTip("Temperature of the MD simulation: F = -RT ln P")
        mobile_form.addRow(two_columns([("Element:", self.element_edit), ("MD temperature:", self.temperature)]))

        frames_row = QHBoxLayout()
        self.first_frame = QLineEdit()
        self.first_frame.setPlaceholderText("first")
        self.last_frame = QLineEdit()
        self.last_frame.setPlaceholderText("last")
        self.every_frame = QSpinBox()
        self.every_frame.setRange(1, 1000000)
        self.every_frame.setPrefix("every ")
        for widget in (self.first_frame, self.last_frame):
            widget.setToolTip("Frame number (1 = the first frame of the file); empty: from the start / to the end")
        frames_row.addWidget(QLabel("from"))
        frames_row.addWidget(self.first_frame)
        frames_row.addWidget(QLabel("to"))
        frames_row.addWidget(self.last_frame)
        frames_row.addWidget(self.every_frame)
        mobile_form.addRow("Frames:", frames_row)

        self.time_between = QLineEdit()
        self.time_between.setPlaceholderText("optional: MD diffusion coefficients")
        self.time_between.setToolTip("Time between two frames of the file in fs (MD time step x dump interval). "
                                     "With it, the MSD and the diffusion coefficients of the MD are computed too "
                                     "(Diffusion > MD diffusion).")
        time_row = QHBoxLayout()
        time_row.addWidget(self.time_between)
        time_row.addWidget(QLabel("fs"))
        mobile_form.addRow("Time between frames:", time_row)
        page_layout.addWidget(mobile_group)

        grid_group = QGroupBox("Grid")
        grid_form = QFormLayout(grid_group)
        points_row = QHBoxLayout()
        self.N_spins = []
        for axis in "abc":
            spin = QSpinBox()
            spin.setRange(2, 2000)
            spin.setPrefix(f"{axis}: ")
            spin.valueChanged.connect(self.update_spacing)
            points_row.addWidget(spin, 1)
            self.N_spins.append(spin)
        default_button = QPushButton(f"Default ({traj_tools.DEFAULT_SPACING:g} Å)")
        default_button.clicked.connect(self.set_default_grid)
        points_row.addWidget(default_button)
        grid_form.addRow("Grid points:", points_row)
        self.spacing_label = QLabel("")
        self.spacing_label.setObjectName("hint")
        self.spacing_label.setWordWrap(True)
        grid_form.addRow("", self.spacing_label)
        self.symmetry = QCheckBox("Average the counts over symmetry-equivalent grid points")
        self.symmetry.setChecked(True)
        self.symmetry.setToolTip("Space group of the CIF framework; the counts of all points of a symmetry orbit are "
                                 "averaged before F = -RT ln P (much less noise)")
        grid_form.addRow(self.symmetry)
        page_layout.addWidget(grid_group)

        alignment_group = QGroupBox("Alignment with the CIF (optional)")
        alignment_form = QFormLayout(alignment_group)
        self.supercell_edit = QLineEdit()
        self.supercell_edit.setPlaceholderText("detected, e.g. 2 2 1")
        self.supercell_edit.setToolTip("Repetitions of the CIF cell in the MD box along a, b and c. Empty: from the "
                                       "Lattice of the file or from the framework atoms (only needed if that fails, "
                                       "e.g. for a trajectory of the mobile atoms only)")
        self.supercell_edit.editingFinished.connect(self.update_info)
        alignment_form.addRow("Supercell:", self.supercell_edit)
        self.origin_edit = QLineEdit()
        self.origin_edit.setPlaceholderText("matched to the framework, e.g. -7.3 -7.3 0")
        self.origin_edit.setToolTip("The point of the MD coordinates (x y z in Å) at which the origin of the CIF cell "
                                    "lies. Empty: found by matching the framework atoms to the CIF (without "
                                    "framework atoms: 0 0 0)")
        origin_row = QHBoxLayout()
        origin_row.addWidget(self.origin_edit)
        origin_row.addWidget(QLabel("Å"))
        alignment_form.addRow("CIF origin in the MD:", origin_row)
        alignment_note = QLabel("Only needed if the trajectory has no framework atoms (e.g. only Li), or if the "
                                "automatic alignment fails.")
        alignment_note.setObjectName("hint")
        alignment_note.setWordWrap(True)
        alignment_form.addRow(alignment_note)
        page_layout.addWidget(alignment_group)
        page_layout.addStretch()

        # --- Page 2: TuTraSt parameters (TuTraSt and kMC) ---
        parameter_page = QWidget()
        parameter_layout = QVBoxLayout(parameter_page)
        parameter_layout.setContentsMargins(0, 0, 0, 0)
        parameter_layout.setSpacing(8)
        self.grid_summary = QLabel("")
        self.grid_summary.setObjectName("hint")
        self.grid_summary.setWordWrap(True)
        parameter_layout.addWidget(self.grid_summary)
        self.settings = EnGOATParameters(parameter_page, fixed_unit=True, mass_from_probe=True)
        self.settings.set_parameters({**DEFAULTS, **CIF_DEFAULTS})
        parameter_layout.addWidget(self.settings)
        parameter_layout.addStretch()
        self.pages.addWidget(parameter_page)

        # --- Buttons ---
        button_layout = QHBoxLayout()
        self.back_button = QPushButton("Back")
        self.back_button.clicked.connect(lambda: self.show_page(0))
        button_layout.addWidget(self.back_button)
        self.open_results_button = QPushButton("Open existing results")
        self.open_results_button.setToolTip("Show the results of an earlier run (EnGOAT_data.json in the output folder) without running EnGOAT")
        self.open_results_button.clicked.connect(lambda: self.done(self.OPEN_RESULTS))
        button_layout.addWidget(self.open_results_button)
        button_layout.addStretch()
        cancel_button = QPushButton("Cancel")
        cancel_button.clicked.connect(self.reject)
        button_layout.addWidget(cancel_button)
        self.next_button = QPushButton("Next: TuTraSt and kMC parameters")
        self.next_button.clicked.connect(self.next_clicked)
        button_layout.addWidget(self.next_button)
        self.run_button = QPushButton("Run EnGOAT")
        self.run_button.clicked.connect(self.run_clicked)
        button_layout.addWidget(self.run_button)
        layout.addLayout(button_layout)

        self.output_edit.textChanged.connect(self.update_open_results_button)
        self.show_page(0)

    def file_row(self, browse):
        edit = QLineEdit()
        edit.setReadOnly(True)
        button = QPushButton("Browse")
        button.clicked.connect(browse)
        row = QHBoxLayout()
        row.addWidget(edit)
        row.addWidget(button)
        return edit, row

    # ------------------------------------------------------------------
    # Files
    # ------------------------------------------------------------------

    def set_trajectory(self, trajectory_file):
        self.trajectory_file = str(trajectory_file)
        self.trajectory_edit.setText(self.trajectory_file)
        self.output_edit.setText(files.default_output_folder(self.trajectory_file))
        T = traj_tools.temperature_from_name(self.trajectory_file)
        if T is not None:
            self.temperature.setValue(T)
        self.update_info()

    def set_CIF(self, CIF_file, quiet=False):
        try:
            structure, symbol, number, _ = read_structure(CIF_file)
        except Exception as error:
            if not quiet:
                QMessageBox.critical(self, "Could not read the CIF file", f"{CIF_file}\n\n{error}")
            return
        self.CIF_file, self.structure = str(CIF_file), structure
        self.space_group = f"{symbol} (No. {number})"
        self.cif_edit.setText(self.CIF_file)
        self.update_info()
        self.set_default_grid()

    def browse_trajectory(self):
        file_path = files.open_file(self, "Open MD trajectory", "XYZ trajectories (*.xyz *.extxyz);;All files (*)",
                                    self.trajectory_file)
        if file_path:
            self.set_trajectory(file_path)

    def browse_CIF_file(self):
        file_path = files.open_file(self, "Open CIF file", "CIF files (*.cif);;All files (*)",
                                    self.CIF_file or self.trajectory_file)
        if file_path:
            self.set_CIF(file_path)

    def browse_output_folder(self):
        folder = files.open_folder(self, "Select output folder", self.output_edit.text())
        if folder:
            self.output_edit.setText(folder)

    def element(self):
        try:
            return traj_tools.element_symbol(self.element_edit.text().strip() or "Li")
        except ValueError:
            return None

    def update_info(self):
        """What was read: the CIF and the first frame of the trajectory (supercell, mobile atoms)"""
        lines = []
        element = self.element()
        if self.structure is not None:
            a, b, c, alpha, beta, gamma = self.structure.cellpar
            lines.append(f"CIF: {self.structure.formula()} ({len(self.structure.elements)} atoms), {self.space_group}, "
                         f"a = {a:.4f}, b = {b:.4f}, c = {c:.4f} Å, α = {alpha:.2f}°, β = {beta:.2f}°, γ = {gamma:.2f}°")
        self.trajectory_info = None
        try:
            if self.structure is not None and element:
                try:
                    supercell = self.supercell()
                except ValueError:
                    supercell = None
                self.trajectory_info = info = traj_tools.inspect(self.trajectory_file, self.structure, element,
                                                                 supercell)
                composition = ", ".join(f"{e}{n}" for e, n in info["elements"].items())
                lines.append(f"Trajectory: {info['n_atoms']} atoms per frame ({composition}), about "
                             f"{info['frames']:,} frames; supercell {' × '.join(map(str, info['repeats']))} of the "
                             f"CIF cell ({info['supercell_note']})")
                if info["n_mobile"] == 0:
                    lines.append(f"No {element} atoms in the trajectory.")
            else:
                reader = traj_tools.XYZReader(self.trajectory_file)
                lines.append(f"Trajectory: {reader.n_atoms} atoms per frame, about {reader.estimated_frames():,} frames")
                if self.structure is None:
                    lines.append("Choose the CIF file of the structure (framework atoms, unit cell, symmetry).")
        except Exception as error:
            lines.append(f"Could not read the trajectory: {error}")
        if element is None:
            lines.append(f"'{self.element_edit.text()}' is not an element.")
        self.structure_info.setText("\n".join(lines))
        fit_to_contents(self)

    # ------------------------------------------------------------------
    # Grid
    # ------------------------------------------------------------------

    def set_default_grid(self):
        if self.structure is None:
            return
        element = self.element() or "Li"
        host = self.structure.without([element]) if element in self.structure.elements else self.structure
        try:
            _, _, ops = grid_tools.symmetry(host)
            self.denominators = grid_tools.translation_denominators(ops)
        except Exception:
            self.denominators = [1, 1, 1]
        shape = grid_tools.default_shape(np.linalg.norm(self.structure.cell, axis=1), self.denominators,
                                         spacing=traj_tools.DEFAULT_SPACING)
        for spin, n, d in zip(self.N_spins, shape, self.denominators):
            spin.setSingleStep(d)
            spin.setValue(int(n))
        self.update_spacing()

    def grid_shape(self):
        return [spin.value() for spin in self.N_spins]

    def update_spacing(self, *_):
        if self.structure is None:
            self.spacing_label.setText("")
            return
        shape = self.grid_shape()
        lengths = np.linalg.norm(self.structure.cell, axis=1)
        text = "Spacing " + " × ".join(f"{length / n:.3f}" for length, n in zip(lengths, shape)) + " Å"
        lowered = [axis for axis, n, d in zip("abc", shape, getattr(self, "denominators", [1, 1, 1])) if n % d]
        if lowered:
            text += f" (fewer symmetry operations along {', '.join(lowered)})"
        if self.trajectory_info:
            n = self.trajectory_info["n_mobile"] * self.trajectory_info["frames"]
            text += f"; about {n / np.prod(shape):.1f} counts per grid point (before symmetry)"
        self.spacing_label.setText(text)

    # ------------------------------------------------------------------
    # Pages
    # ------------------------------------------------------------------

    def show_page(self, page):
        self.page = page
        self.pages.setCurrentIndex(page)
        self.step_label.setText(("Step 1 of 2: Free energy grid", "Step 2 of 2: TuTraSt and kMC parameters")[page])
        for index in range(self.pages.count()):
            policy = QSizePolicy.Policy.Preferred if index == page else QSizePolicy.Policy.Ignored
            self.pages.widget(index).setSizePolicy(policy, policy)
        fit_to_contents(self)
        self.back_button.setVisible(page == 1)
        self.open_results_button.setVisible(page == 1)
        self.next_button.setVisible(page == 0)
        self.run_button.setVisible(page == 1)
        self.next_button.setDefault(page == 0)
        self.run_button.setDefault(page == 1)
        self.update_open_results_button()

    def update_open_results_button(self):
        folder = self.output_edit.text().strip()
        self.open_results_button.setEnabled(bool(folder) and (Path(folder) / "EnGOAT_data.json").exists())

    def output_folder(self):
        return self.output_edit.text().strip() or files.default_output_folder(self.trajectory_file)

    # ------------------------------------------------------------------

    def frames(self):
        """{"first", "last", "every"} (None: from the start / to the end); ValueError for invalid numbers"""
        values = {}
        for key, edit in (("first", self.first_frame), ("last", self.last_frame)):
            text = edit.text().strip()
            if text:
                value = int(text)
                if value < 1:
                    raise ValueError("Frame numbers start at 1.")
                values[key] = value
        if values.get("first") and values.get("last") and values["last"] < values["first"]:
            raise ValueError("The last frame is before the first frame.")
        if self.every_frame.value() > 1:
            values["every"] = self.every_frame.value()
        return values

    def time_between_frames(self):
        text = self.time_between.text().strip()
        if not text:
            return None
        value = float(text)
        if value <= 0:
            raise ValueError("The time between frames must be positive.")
        return value

    @staticmethod
    def three_numbers(edit, kind, name):
        """None (empty field) or three numbers of the field; ValueError otherwise"""
        text = edit.text().replace(",", " ").split()
        if not text:
            return None
        try:
            values = [kind(x) for x in text]
        except ValueError:
            raise ValueError(f"{name}: three {'whole ' if kind is int else ''}numbers, e.g. "
                             f"{'2 2 1' if kind is int else '0 0 0'}.")
        if len(values) != 3:
            raise ValueError(f"{name}: three numbers (a, b, c / x, y, z).")
        return values

    def supercell(self):
        values = self.three_numbers(self.supercell_edit, int, "Supercell")
        if values is not None and min(values) < 1:
            raise ValueError("Supercell: the repetitions must be at least 1.")
        return values

    def origin(self):
        return self.three_numbers(self.origin_edit, float, "CIF origin in the MD")

    def sampling(self):
        return traj_tools.default_trajectory(self.trajectory_file, self.CIF_file, self.output_folder(),
                                             element=self.element() or "Li", temperature=self.temperature.value(),
                                             frames=self.frames(), grid_shape=self.grid_shape(),
                                             symmetry=self.symmetry.isChecked(),
                                             time_between_frames_fs=self.time_between_frames(),
                                             supercell=self.supercell(), origin=self.origin())

    def check(self):
        """None if the input can be used, otherwise the reason"""
        if self.structure is None:
            return "Please choose the CIF file of the structure."
        element = self.element()
        if element is None:
            return f"'{self.element_edit.text()}' is not an element."
        if self.trajectory_info is None:
            return "The trajectory could not be read."
        if self.trajectory_info["n_mobile"] == 0:
            return f"There are no {element} atoms in the trajectory."
        try:
            self.frames()
            self.time_between_frames()
            self.supercell()
            self.origin()
        except ValueError as error:
            return str(error)
        return None

    def next_clicked(self):
        problem = self.check()
        if problem:
            QMessageBox.warning(self, "Missing input", problem)
            return
        element = self.element()
        mass = traj_tools.element_mass(element)
        if element != self.mass_element:            #particle mass of the element (kept if edited for the same one)
            self.settings.particle_mass.setText(f"{mass:g}")
            self.mass_element = element
        sampling = self.sampling()
        Na, Nb, Nc = self.grid_shape()
        frames = sampling["frames"]
        frame_text = ("all frames" if not frames else
                      f"frames {frames.get('first', 1)} to {frames.get('last', 'the end')}"
                      + (f", every {frames['every']}" if frames.get("every") else ""))
        summary = (f"Free energy grid of {element} from the MD trajectory at {self.temperature.value():g} K "
                   f"({frame_text}), on a {Na} x {Nb} x {Nc} grid of the CIF unit cell, before the analysis "
                   f"({Path(sampling['cube_file']).name}).")
        if sampling["time_between_frames_fs"]:
            summary += " The MD diffusion coefficients are computed too (Diffusion > MD diffusion)."
        self.grid_summary.setText(summary)
        self.show_page(1)

    def parameters(self):
        """Keyword arguments of EnGOAT.run(), with the trajectory parameters (raises ValueError for invalid input)"""
        sampling = self.sampling()
        return {"cube_file": sampling["cube_file"], "output_dir": self.output_folder(),
                **self.settings.parameters(), "sampling": sampling}

    def run_clicked(self):
        problem = self.check()
        if problem:
            QMessageBox.warning(self, "Missing input", problem)
            return
        try:
            self.parameters()
        except ValueError as error:
            QMessageBox.warning(self, "Invalid input", f"Please check the input values.\n\n{error}")
            return
        self.done(self.RUN)
