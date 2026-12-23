"""
File > Export data...: what to export, and where (the output folder by default).

    Single-particle cube file        the energy grid before the multi-particle correction (if there is one)
    Multi-particle cube file         single particle + multi-particle correction (if it was applied)
    Energy unit                      of the exported cube files; another unit than the one of the calculation
                                     writes a converted copy, <name>_<unit>.cube (convert_cube)
    EnGOAT_data.json                 the results
    Visualization data               a folder <name>_visualization with EnGOAT_data.json and NumPy_matrices
                                     (opens in EnGOAT with File > Open results), optionally the view
    Flooding GIF                     the flooding of a layer (what ▶ plays), or of the isosurface

The files are copied (main_window.export_data); in the output folder itself they are there already.
"""
import json
from pathlib import Path

import numpy as np

from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QGroupBox, QHBoxLayout, QLabel, QLineEdit,
    QPushButton, QVBoxLayout
)

from FES_analysis.Read_cube_data import ENERGY_CONVERSION
from gui.dialogs.engoat_dialog import STYLE
from gui import units                   #display energy unit (View > Energy unit)
from gui import files

DERIVED = ("_multiparticle", "_correction", "_symmetrized", "_single-particle")


def find_cube_files(folder):
    """{"single_particle": Path or None, "multiparticle": Path or None} of a result folder (input.json: the cube that
    was read; the CIF grid sampling and the multi-particle correction write theirs next to the results)"""
    folder = Path(folder)
    cubes = sorted(folder.glob("*.cube"))
    found = {"single_particle": None, "multiparticle": next((c for c in cubes if c.stem.endswith("_multiparticle")), None)}

    single = [c for c in cubes if c.stem.endswith("_single-particle")]
    if not single:
        try:
            from FES_analysis import input_file
            with open(folder / "input.json", encoding="utf-8") as f:
                cube = input_file.single_particle_cube(json.load(f), folder)
            if cube is not None and cube.exists() and not cube.stem.endswith("_multiparticle"):
                single = [cube]
        except (OSError, KeyError, ValueError, TypeError):
            pass
    if not single:
        single = [c for c in cubes if not c.stem.endswith(DERIVED)]
    found["single_particle"] = single[0] if single else None
    return found


def cube_energy_unit(folder):
    """Energy unit of the cube files of a result folder: the one of the calculation (input.json, TuTraSt E_unit; the
    engine writes its cube files in it, the CIF grid sampling in kJ/mol)"""
    try:
        from FES_analysis import input_file
        with open(Path(folder) / "input.json", encoding="utf-8") as f:
            unit = input_file.energy_unit(json.load(f))
        return unit if unit in ENERGY_CONVERSION else "kJ/mol"
    except (OSError, KeyError, TypeError, ValueError):
        return "kJ/mol"


def unit_suffix(unit):
    """File name part of an energy unit: kJ/mol -> kJmol"""
    return unit.replace("/", "")


def convert_cube(source, target, from_unit, to_unit):
    """Copy of a cube file with its energies in another unit (header unchanged, except the unit named in the two
    title lines). The values are written as usual in cube files: six per line, a new line after each row of the
    last grid axis."""
    factor = ENERGY_CONVERSION[from_unit] / ENERGY_CONVERSION[to_unit]
    with open(source, encoding="utf-8", errors="replace") as f:
        lines = f.read().replace("\r", "").split("\n")

    n_atoms_signed = int(float(lines[2].split()[0]))
    n_header = 6 + abs(n_atoms_signed)
    if n_atoms_signed < 0:                      # Gaussian data set line(s): "number of data sets, their IDs"
        values = lines[n_header].split()
        n_header += 1
        while len(values) < int(values[0]) + 1:
            values += lines[n_header].split()
            n_header += 1
    header = lines[:n_header]
    for i in (0, 1):
        header[i] = header[i].replace(from_unit, to_unit)
    n_last = abs(int(float(header[5].split()[0])))

    text = " ".join(lines[n_header:]).replace("D", "E").replace("d", "e")
    energies = np.array(text.split(), dtype=float) * factor

    with open(target, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(header) + "\n")
        for row in energies.reshape(-1, n_last):
            for start in range(0, n_last, 6):
                f.write("".join(f" {value:13.6E}" for value in row[start:start + 6]) + "\n")
    return Path(target)


class ExportDialog(QDialog):

    def __init__(self, project, parent=None):
        super().__init__(parent)
        self.project = project
        self.setWindowTitle("Export data")
        self.setStyleSheet(STYLE)
        self.setMinimumWidth(520)

        layout = QVBoxLayout(self)
        layout.setSpacing(10)

        # --- Destination ---
        folder_group = QGroupBox("Export to")
        folder_row = QHBoxLayout(folder_group)
        self.folder_edit = QLineEdit()
        self.folder_edit.setText(str(project.location or Path.cwd()))
        self.folder_edit.setToolTip("Default: the output folder of the calculation")
        browse = QPushButton("Browse...")
        browse.clicked.connect(self.browse)
        folder_row.addWidget(self.folder_edit, 1)
        folder_row.addWidget(browse)
        layout.addWidget(folder_group)

        # --- What ---
        what_group = QGroupBox("Export")
        what = QVBoxLayout(what_group)

        self.cubes = find_cube_files(project.location) if project.location else {"single_particle": None, "multiparticle": None}
        self.single_particle = self.file_checkbox("Single-particle cube file", self.cubes["single_particle"])
        self.multiparticle = self.file_checkbox("Multi-particle corrected cube file", self.cubes["multiparticle"])
        what.addWidget(self.single_particle)
        what.addWidget(self.multiparticle)

        self.cube_unit = cube_energy_unit(project.location) if project.location else "kJ/mol"
        unit_row = QHBoxLayout()
        unit_row.addSpacing(24)
        unit_row.addWidget(QLabel("Energy unit of the cube files:"))
        self.unit = QComboBox()
        self.unit.addItems(list(ENERGY_CONVERSION))
        self.unit.setCurrentText(self.cube_unit)
        self.unit.setToolTip(f"The cube files of this calculation are in {self.cube_unit}; another unit writes a "
                             f"converted copy, <name>_<unit>.cube")
        unit_row.addWidget(self.unit)
        unit_row.addStretch(1)
        what.addLayout(unit_row)
        self.single_particle.toggled.connect(self.update_unit)
        self.multiparticle.toggled.connect(self.update_unit)
        self.update_unit()

        self.results = QCheckBox("Results (EnGOAT_data.json)")
        self.results.setChecked(True)
        what.addWidget(self.results)

        self.visualization = QCheckBox("Visualization data (EnGOAT_data.json + NumPy matrices, in a folder)")
        self.visualization.setToolTip("Opens in EnGOAT with File > Open results")
        self.view = QCheckBox("Include the current view (EnGOAT_view.json)")
        self.view.setChecked(True)
        self.visualization.toggled.connect(self.view.setEnabled)
        self.view.setEnabled(False)
        what.addWidget(self.visualization)
        what.addLayout(indented(self.view))

        gif_row = QHBoxLayout()
        self.gif = QCheckBox("Flooding GIF of")
        self.gif_source = QComboBox()
        for layer in project.layers:
            self.gif_source.addItem(f"{layer.name()} ({units.energy_with_unit(project.level_energy(layer.level), 1)})", layer)
        if project.has("levels"):
            self.gif_source.addItem("the isosurface", "isosurface")
        if project.selected_layer in project.layers:
            self.gif_source.setCurrentIndex(project.layers.index(project.selected_layer))
        self.gif_source.setEnabled(False)
        self.gif.toggled.connect(self.gif_source.setEnabled)
        self.gif.setEnabled(self.gif_source.count() > 0)
        gif_row.addWidget(self.gif)
        gif_row.addWidget(self.gif_source, 1)
        what.addLayout(gif_row)

        layout.addWidget(what_group)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText("Export")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.adjustSize()

    @staticmethod
    def file_checkbox(text, path):
        checkbox = QCheckBox(f"{text} ({path.name})" if path else f"{text} (none)")
        checkbox.setEnabled(path is not None)
        checkbox.setChecked(False)
        return checkbox

    def update_unit(self):
        """The unit can be chosen when a cube file is exported"""
        self.unit.setEnabled(self.single_particle.isChecked() or self.multiparticle.isChecked())
        return None

    def browse(self):
        folder = files.open_folder(self, "Export data to", self.folder_edit.text())
        if folder:
            self.folder_edit.setText(folder)
        return None

    def choices(self):
        """What to export: {"folder", "files": [Paths to copy], "cube_unit": (unit of the files, unit to export),
        "results", "visualization", "view", "gif": layer,
        "isosurface" or None}"""
        files = [self.cubes[key] for key, checkbox in (("single_particle", self.single_particle),
                                                       ("multiparticle", self.multiparticle))
                 if checkbox.isChecked() and self.cubes[key] is not None]
        return {
            "folder": Path(self.folder_edit.text().strip() or ".").expanduser(),
            "files": files,
            "cube_unit": (self.cube_unit, self.unit.currentText()),
            "results": self.results.isChecked(),
            "visualization": self.visualization.isChecked(),
            "view": self.visualization.isChecked() and self.view.isChecked(),
            "gif": self.gif_source.currentData() if self.gif.isChecked() else None,
        }


def indented(widget, indent=24):
    row = QHBoxLayout()
    row.addSpacing(indent)
    row.addWidget(widget, 1)
    return row
