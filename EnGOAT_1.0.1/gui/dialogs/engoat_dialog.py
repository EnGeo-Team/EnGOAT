"""
TuTraSt parameters (TuTraSt + kMC), used in two places:

    EnGOATDialog        File > New calculation > From cube file: cube file, output folder and the parameters.
                        When the folder of the cube file contains an input.json, the parameters are taken from there.
    EnGOATParameters    the parameter part on its own (a widget); the CIF dialog shows it on its second page
                        (gui/dialogs/cif_dialog.py), with CIF_DEFAULTS.
    KMCSettings         the kMC box (temperatures, steps, runs, particle mass); also in Diffusion > Run kMC simulations
                        (gui/dialogs/kmc_dialog.py).

Based on the stand-alone EnGOAT GUI (EnGOAT/GUI.py), styled like the other dialogs of the tool.
Run returns EnGOATDialog.RUN; parameters() then gives the keyword arguments of EnGOAT.run().
"Open existing results" returns OPEN_RESULTS (EnGOAT_data.json already in the output folder).
"""
import json
import os
from pathlib import Path

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import (
    QDialog, QGridLayout, QWidget, QVBoxLayout, QHBoxLayout, QFormLayout, QGroupBox, QLabel, QLineEdit,
    QPushButton, QComboBox, QCheckBox, QListWidget, QMessageBox,
    QDoubleSpinBox, QSpinBox, QAbstractItemView
)


from FES_analysis import defaults
from FES_analysis.defaults import is_on, on_off, symmetry_mode
from FES_analysis.energy_units import ENERGY_CONVERSION
from gui import files

ENERGY_UNITS = list(ENERGY_CONVERSION)
STEP_DECIMALS = {"kJ/mol": 3, "kcal/mol": 3, "eV": 5, "Ry": 6, "Hartree": 6}    #of the energy step field

DEFAULTS = {                        #the same for cube, CIF and trajectory input: FES_analysis/defaults.py
    "E_unit": "kJ/mol",                 #of the cube file
    "Analysis_unit": defaults.TUTRAST["Analysis_unit"],     #of E_step and E_cutoff (defaults: kJ/mol)
    "E_step": defaults.TUTRAST["E_step"],
    "E_cutoff": defaults.TUTRAST["E_cutoff"],
    "E_threshold": defaults.TUTRAST["E_threshold"],     #"E_step" or an energy (in the analysis unit)
    "Dynamic_E_step": on_off(defaults.TUTRAST["Dynamic_E_step"]),
    "Dynamic_E_cutoff": on_off(defaults.TUTRAST["Dynamic_E_cutoff"]),
    "Apply_symmetry": on_off(defaults.TUTRAST["Apply_symmetry"]),
    "Small_basins": defaults.TUTRAST["Small_basins"],
    "run_kMC": defaults.KMC["run"],
    "temperatures": list(defaults.KMC["temperatures"]),
    "kMC_steps": defaults.KMC["steps"],
    "kMC_runs": defaults.KMC["runs"],
    "particle_mass": defaults.DEFAULT_MASS,
    "Multiparticle": None,              #cube files only (CIF files: in the grid sampling)
}

MP_DEFAULTS = {"loading": 1, "probe": "CH4"}    #multi-particle correction of a cube file: off, N = 1

CIF_DEFAULTS = {                    #energy grid computed from a CIF file: as DEFAULTS, always in kJ/mol
    "E_unit": "kJ/mol",               #(particle mass from the probe)
}

STYLE = """
    QGroupBox {
        font-weight: bold;
        border: 1px solid #c8c8c8;
        border-radius: 6px;
        margin-top: 8px;
        padding-top: 8px;
    }
    QGroupBox::title {
        subcontrol-origin: margin;
        left: 10px;
        padding: 0 4px;
    }
    QLabel#hint { color: #777777; font-size: 8pt; }
    QPushButton#run_button, QPushButton#next_button { font-weight: bold; min-height: 32px; }
"""




def default_output_folder(cube_file):
    """<folder of the cube file>/<cube name>: all results of the run. A cube file that already lies in an EnGOAT
    output folder (a CIF run, or results next to it) keeps that folder."""
    cube_path = Path(cube_file)
    folder = cube_path.parent
    if any((folder / name).exists() for name in ("EnGOAT_data.json", "input.json", "sampling.json", "trajectory.json")):
        return folder
    return Path(files.default_output_folder(cube_path))

MULTIPARTICLE_TOOLTIP = ("Probe-probe interactions at the given loading: grid Monte Carlo of all N ions per unit cell in a "
                         "supercell (Coulomb with Ewald summation + Lennard-Jones; charge 0: Lennard-Jones only). The "
                         "free energy -kT ln P of the ion positions replaces the single-particle energies; points the "
                         "ions never reach become walls.")


def multiparticle_fields(defaults):
    """Loading, charge, temperature, MC cycles and supercell fields of the multi-particle correction (the cube and the
    CIF windows)"""
    loading = QSpinBox()
    loading.setRange(1, 10000)
    loading.setToolTip("Ions per unit cell; all of them are simulated in the supercell")

    charge = QDoubleSpinBox()
    charge.setDecimals(2)
    charge.setRange(0.0, 4.0)
    charge.setSingleStep(0.05)
    charge.setSuffix(" e")
    charge.setSpecialValueText("0 (LJ only)")
    charge.setValue(defaults["charge"])

    temperature = QDoubleSpinBox()
    temperature.setDecimals(0)
    temperature.setRange(1, 10000)
    temperature.setSingleStep(100)
    temperature.setSuffix(" K")
    temperature.setValue(defaults["temperature"])

    cycles = QSpinBox()
    cycles.setRange(100, 10_000_000)
    cycles.setSingleStep(100000)
    cycles.setValue(defaults["cycles"])
    cycles.setToolTip("Sampled cycles in total. They are shared out over parallel Monte Carlo chains (one per core); "
                      "every chain first equilibrates for 10 000 cycles of its own")

    supercell = QDoubleSpinBox()
    supercell.setDecimals(1)
    supercell.setRange(3.0, 100.0)
    supercell.setSingleStep(1.0)
    supercell.setSuffix(" Å")
    supercell.setValue(defaults["supercell"])
    supercell.setToolTip("Smallest length of the simulation cell: the unit cell is repeated until all lattice planes of "
                         "the supercell are at least this far apart")
    return loading, charge, temperature, cycles, supercell


def two_columns(pairs):
    """(label, widget) pairs in two columns: label widget | label widget (None: an empty place)"""
    grid = QGridLayout()
    grid.setHorizontalSpacing(8)
    grid.setVerticalSpacing(6)
    for index, pair in enumerate(pairs):
        if pair is None:
            continue
        text, widget = pair
        row, column = divmod(index, 2)
        grid.addWidget(QLabel(text), row, 2 * column)
        grid.addWidget(widget, row, 2 * column + 1)
    grid.setColumnStretch(1, 1)
    grid.setColumnStretch(3, 1)
    return grid


def fit_to_contents(dialog):
    """Resize a dialog to its contents (after a box is shown or hidden, or another page is shown): the height of
    what is shown (at most 92 % of the screen); the width only grows, so that a width set by the user stays."""

    def fit():
        layout = dialog.layout()
        if layout is not None:
            layout.activate()
        hint = dialog.sizeHint()
        width = max(hint.width(), dialog.minimumWidth(), dialog.width() if dialog.isVisible() else 0)
        height = max(hint.height(), dialog.minimumSizeHint().height())
        if layout is not None and layout.hasHeightForWidth():          #wrapped labels: their height at this width
            height = max(height, layout.totalHeightForWidth(width))
        screen = dialog.screen()
        if screen is not None:
            height = min(height, int(0.92 * screen.availableGeometry().height()))
        if (width, height) != (dialog.width(), dialog.height()):
            dialog.resize(width, height)

    QTimer.singleShot(0, fit)                       #after Qt has updated the layout
    return None


class CollapsibleBox(QWidget):
    """A title line with an arrow (click: show / hide the content), collapsed at the start"""

    def __init__(self, title, content, parent=None):
        super().__init__(parent)
        self.title = title
        self.status = ""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)

        self.header = QPushButton()
        self.header.setFlat(True)
        self.header.setCheckable(True)
        self.header.setChecked(False)
        self.header.setStyleSheet("QPushButton { text-align: left; font-weight: bold; border: none; padding: 4px 2px; }")
        self.header.toggled.connect(self.set_expanded)
        layout.addWidget(self.header)

        self.content = content
        layout.addWidget(content)
        self.set_expanded(False)

    def set_expanded(self, expanded):
        self.content.setVisible(bool(expanded))
        self.update_header()
        window = self.window()
        if isinstance(window, QDialog):
            fit_to_contents(window)

    def set_status(self, status):
        self.status = status
        self.update_header()

    def update_header(self):
        arrow = "▾" if self.header.isChecked() else "▸"
        self.header.setText(f"{arrow} {self.title}" + (f"  ({self.status})" if self.status else ""))


class KMCSettings(QGroupBox):
    """The kMC parameters: temperatures (a list: Add / Remove), steps, runs and particle mass. Part of the EnGOAT
    parameters (checkable: kMC on/off) and of the dialog of Diffusion > Run kMC simulations (gui/dialogs/kmc_dialog.py)."""

    def __init__(self, title="kMC Simulations", checkable=False, show_mass=True, parent=None):
        super().__init__(title, parent)
        self.setCheckable(checkable)
        form = QFormLayout(self)

        temperature_widget = QHBoxLayout()
        self.temperature_list = QListWidget()
        self.temperature_list.setMaximumHeight(64)
        self.temperature_list.setSelectionMode(QAbstractItemView.ExtendedSelection)
        temperature_widget.addWidget(self.temperature_list, 1)

        temperature_controls = QVBoxLayout()
        self.temperature_input = QLineEdit()
        self.temperature_input.setPlaceholderText("T [K]")
        self.temperature_input.returnPressed.connect(self.add_temperature)
        add_temperature_button = QPushButton("Add")
        add_temperature_button.setAutoDefault(False)             #Enter in the field adds the temperature, nothing else
        add_temperature_button.clicked.connect(self.add_temperature)
        remove_temperature_button = QPushButton("Remove")
        remove_temperature_button.setAutoDefault(False)
        remove_temperature_button.clicked.connect(self.remove_temperature)
        buttons_row = QHBoxLayout()
        buttons_row.addWidget(add_temperature_button)
        buttons_row.addWidget(remove_temperature_button)
        temperature_controls.addWidget(self.temperature_input)
        temperature_controls.addLayout(buttons_row)
        temperature_controls.addStretch()
        temperature_widget.addLayout(temperature_controls)
        form.addRow("Temperatures [K]:", temperature_widget)

        self.steps = QSpinBox()
        self.steps.setRange(1, 2_000_000_000)
        self.steps.setSingleStep(100000)
        self.runs = QSpinBox()
        self.runs.setRange(1, 10000)
        self.particle_mass = QLineEdit()
        form.addRow(two_columns([("Steps:", self.steps), ("Runs:", self.runs)]))
        form.addRow("Particle mass [kg/mol]:", self.particle_mass)
        form.setRowVisible(self.particle_mass, show_mass)

    def add_temperature(self):
        text = self.temperature_input.text().strip()
        if not text:
            return
        try:
            temperature = float(text)
            if temperature <= 0:
                raise ValueError
        except ValueError:
            QMessageBox.warning(self, "Invalid temperature", "Please enter a positive temperature.")
            return
        temperature = int(temperature) if temperature.is_integer() else temperature

        if temperature not in self.temperatures():
            self.set_temperatures(sorted(self.temperatures() + [temperature]))
        self.temperature_input.clear()
        self.temperature_input.setFocus()

    def remove_temperature(self):
        for item in self.temperature_list.selectedItems():
            self.temperature_list.takeItem(self.temperature_list.row(item))

    def temperatures(self):
        temperatures = []
        for i in range(self.temperature_list.count()):
            value = float(self.temperature_list.item(i).text())
            temperatures.append(int(value) if value.is_integer() else value)
        return temperatures

    def set_temperatures(self, temperatures):
        self.temperature_list.clear()
        for temperature in temperatures:
            self.temperature_list.addItem(f"{temperature:g}")

    def set_values(self, temperatures, steps, runs, particle_mass):
        self.set_temperatures(temperatures)
        self.steps.setValue(int(steps))
        self.runs.setValue(int(runs))
        self.particle_mass.setText(f"{float(particle_mass):g}")

    def values(self, require_temperatures=True):
        """temperatures, kMC_steps, kMC_runs, particle_mass (keyword arguments of FES_analysis.run()); a temperature
        still typed in the field counts too. Raises ValueError for invalid input."""
        if self.temperature_input.text().strip():
            self.add_temperature()
        if require_temperatures and not self.temperatures():
            raise ValueError("At least one kMC temperature must be specified.")
        try:
            particle_mass = float(self.particle_mass.text())
            if particle_mass <= 0:
                raise ValueError
        except ValueError:
            raise ValueError(f"The particle mass must be a positive number in kg/mol (got {self.particle_mass.text()!r}).") from None
        return {"temperatures": self.temperatures(), "kMC_steps": int(self.steps.value()),
                "kMC_runs": int(self.runs.value()), "particle_mass": particle_mass}


class EnGOATParameters(QWidget):
    """TuTraSt and kMC parameters. fixed_unit=True: the energy unit is kJ/mol and cannot be changed (CIF grids).
    mass_from_probe=True: no particle mass field (CIF grids: the mass of the probe, set with set_particle_mass)."""

    def __init__(self, parent=None, fixed_unit=False, mass_from_probe=False):
        super().__init__(parent)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        # --- TuTraSt parameters ---
        tutrast_group = QGroupBox("TuTraSt Parameters")
        tutrast_form = QFormLayout(tutrast_group)

        self.e_unit = QComboBox()                                       #the unit of the energies in the cube file
        self.e_unit.addItems(ENERGY_UNITS)
        self.e_unit.setEnabled(not fixed_unit)
        self.e_unit.setToolTip("The unit of the energies written in the cube file" if not fixed_unit else
                               "The computed energy grid is always written in kJ/mol")
        tutrast_form.addRow("Energy unit of the grid:" if fixed_unit else "Energy unit of the cube file:", self.e_unit)

        self.analysis_unit = QComboBox()                                #the unit of the step, cutoff and results
        self.analysis_unit.addItems(ENERGY_UNITS)
        self.analysis_unit.setToolTip("The unit of the energy step and cutoff, of the energies in output.log, and in which "
                                      "the results are shown (View > Energy unit changes it later)")
        self.current_analysis_unit = self.analysis_unit.currentText()  #the unit of the values in the fields
        self.analysis_unit.currentTextChanged.connect(self.analysis_unit_changed)
        tutrast_form.addRow("Energy unit of the analysis:", self.analysis_unit)

        step_row = QHBoxLayout()
        self.e_step = QDoubleSpinBox()
        self.e_step.setDecimals(3)
        self.e_step.setRange(0.001, 1000.0)
        self.e_step.setSingleStep(0.5)
        self.e_step.setSuffix(" kJ/mol")
        self.dynamic_e_step = QCheckBox("Dynamic")
        self.dynamic_e_step.setToolTip("Adjust the energy step so that the first breakthrough lies between levels 5 and 10")
        self.dynamic_e_step.toggled.connect(self.update_enabled)
        self.e_step_converted = QLabel()                               #the value in the display unit (update_conversions)
        self.e_step_converted.setObjectName("hint")
        step_row.addWidget(self.e_step, 1)
        step_row.addWidget(self.e_step_converted)
        step_row.addWidget(self.dynamic_e_step)
        tutrast_form.addRow("Energy step:", step_row)

        cutoff_row = QHBoxLayout()
        self.e_cutoff = QLineEdit()
        self.e_cutoff.setToolTip('A number (in the energy unit of the analysis), or "Zero": one level below 0 '
                                 '(from the cube minimum)')
        self.dynamic_e_cutoff = QCheckBox("Dynamic")
        self.dynamic_e_cutoff.setToolTip("Cutoff = 5 x the energy of the first breakthrough (measured from the grid minimum)")
        self.dynamic_e_cutoff.toggled.connect(self.update_enabled)
        self.e_cutoff_converted = QLabel()
        self.e_cutoff_converted.setObjectName("hint")
        cutoff_row.addWidget(self.e_cutoff, 1)
        cutoff_row.addWidget(self.e_cutoff_converted)
        cutoff_row.addWidget(self.dynamic_e_cutoff)
        self.e_cutoff_label = QLabel()                                  #"Energy cutoff [kJ/mol or Zero]:"
        tutrast_form.addRow(self.e_cutoff_label, cutoff_row)

        threshold_row = QHBoxLayout()
        self.e_threshold = QLineEdit()
        self.e_threshold.setToolTip("Two basins that meet with a barrier below this energy are combined into one, and the "
                                    "minimum energy pathway is the shortest of the paths whose barriers lie within it of "
                                    "the lowest one")
        self.threshold_is_step = QCheckBox("= Energy step")
        self.threshold_is_step.setToolTip("The threshold is the energy step (also when the step is found dynamically)")
        self.threshold_is_step.setChecked(True)
        self.threshold_is_step.toggled.connect(self.update_enabled)
        threshold_row.addWidget(self.e_threshold, 1)
        threshold_row.addWidget(self.threshold_is_step)
        self.e_threshold_label = QLabel()                               #"Basin threshold [kJ/mol]:"
        tutrast_form.addRow(self.e_threshold_label, threshold_row)
        self.set_field_unit("kJ/mol")
        self.e_step.valueChanged.connect(self.update_conversions)
        self.e_cutoff.textChanged.connect(self.update_conversions)
        self.e_unit.currentTextChanged.connect(self.update_conversions)

        # Cube files only (a grid computed from a CIF file is symmetric already)
        self.apply_symmetry = QCheckBox("Apply symmetry (average over equivalent points)")
        self.apply_symmetry.setToolTip("Average the energies of symmetry-equivalent grid points (space group from the atoms "
                                       "of the cube file; Boltzmann average at the first kMC temperature)")
        self.force_symmetry = QCheckBox("Enforce the symmetry of the atoms (noisy grids)")
        self.force_symmetry.setToolTip("Use all symmetry operations of the atoms, also those that the energies do not follow "
                                       "within the tolerance, e.g. for grids from Monte Carlo, whose equivalent points "
                                       "differ by the sampling noise. The cube file must be aligned with its atoms.")
        self.force_symmetry.setStyleSheet("margin-left: 20px;")
        self.force_symmetry.setEnabled(False)
        self.apply_symmetry.toggled.connect(self.force_symmetry.setEnabled)
        self.symmetry_available = not fixed_unit
        if self.symmetry_available:
            tutrast_form.addRow(self.apply_symmetry)
            tutrast_form.addRow(self.force_symmetry)
        else:
            self.apply_symmetry.hide()
            self.force_symmetry.hide()

        small_row = QHBoxLayout()
        self.remove_small_basins = QCheckBox("Exclude small basins")
        self.remove_small_basins.setToolTip("Basins of at most this many grid points are noise: combined with a neighbouring "
                                            "basin with a lower minimum, or removed if isolated (percolation does not change)")
        self.small_basins = QSpinBox()
        self.small_basins.setRange(1, 1000)
        self.small_basins.setSuffix(" points")
        self.small_basins.setPrefix("up to ")
        self.remove_small_basins.toggled.connect(self.small_basins.setEnabled)
        small_row.addWidget(self.remove_small_basins)
        small_row.addWidget(self.small_basins, 1)
        tutrast_form.addRow(small_row)

        layout.addWidget(tutrast_group)

        # --- kMC parameters ---
        self.kmc_group = KMCSettings(checkable=True, show_mass=not mass_from_probe)
        self.particle_mass = self.kmc_group.particle_mass       #set by the CIF and trajectory dialogs (probe, element)
        layout.addWidget(self.kmc_group)

        # --- Multi-particle correction (cube files; for a CIF file it is part of the grid sampling). A collapsible box
        #     (collapsed), placed by the EnGOAT dialog below the folders: self.mp_box ---
        self.mp_group = self.build_multiparticle_group()
        self.mp_available = not fixed_unit
        self.mp_box = CollapsibleBox("Multi-particle correction", self.mp_group)
        self.mp_group.toggled.connect(lambda _: self.mp_box.set_status(self.mp_status()))
        self.mp_loading.valueChanged.connect(lambda _: self.mp_box.set_status(self.mp_status()))
        self.mp_box.set_status(self.mp_status())
        if fixed_unit:
            self.mp_box.hide()

    def build_multiparticle_group(self):
        """Multi-particle correction of the cube energies (Grid_preparation/Multiparticle_correction/multiparticle.py): off by default, loading 1.
        The probe gives its charge (can be edited) and its probe-probe Lennard-Jones parameters (Grid_preparation/probes.py)."""
        from Grid_preparation.Multiparticle_correction.multiparticle import DEFAULTS as MC_DEFAULTS
        from Grid_preparation.probes import PROBES

        group = QGroupBox("Apply the multi-particle correction")
        group.setCheckable(True)
        group.setChecked(False)
        group.setToolTip(MULTIPARTICLE_TOOLTIP)

        self.mp_probe = QComboBox()
        for name, probe in PROBES.items():
            if not probe.get("custom"):                         #its parameters are given in the CIF window only
                self.mp_probe.addItem(probe["label"], name)
        self.mp_probe.currentIndexChanged.connect(self.mp_probe_changed)
        self.mp_LJ = {"sigma": 3.0, "epsilon_K": 0.0}           #probe-probe Lennard-Jones: from the probe (not edited)

        self.mp_loading, self.mp_charge, self.mp_temperature, self.mp_cycles, self.mp_supercell = multiparticle_fields(MC_DEFAULTS)
        # Interpolation of the cube grid before the Monte Carlo (as for a CIF grid; the analysis then uses the finer grid)
        self.mp_interpolation = QSpinBox()
        self.mp_interpolation.setRange(0, 4)
        self.mp_interpolation.setSpecialValueText("off")
        self.mp_interpolation.setSuffix(" point(s)")
        self.mp_interpolation.setToolTip(
            "Points inserted between neighbouring grid points (periodic cubic spline) before the Monte Carlo; the grid "
            "becomes (n + 1) x finer along a, b and c, and the whole analysis runs on it.\n"
            "Memory and time grow with the number of grid points: (n + 1)^3 x as many (1 point: 8 x).")
        self.mp_interpolation.valueChanged.connect(lambda _: self.mp_box.set_status(self.mp_status()))
        grid = two_columns([("Probe:", self.mp_probe), ("Charge:", self.mp_charge),
                            ("Loading per cell:", self.mp_loading), ("Min cell length:", self.mp_supercell),
                            ("MC cycles:", self.mp_cycles), ("MC temperature:", self.mp_temperature),
                            ("Interpolation:", self.mp_interpolation), None])
        QVBoxLayout(group).addLayout(grid)

        self.mp_probe.setCurrentIndex(list(PROBES).index(MP_DEFAULTS["probe"]))
        self.mp_probe_changed()
        self.mp_loading.setValue(MP_DEFAULTS["loading"])
        return group

    def mp_status(self):
        """Shown next to the title of the collapsed box"""
        if not self.mp_group.isChecked():
            return "off"
        n = self.mp_interpolation.value()
        return f"on, loading {self.mp_loading.value()}" + (f", {n} point(s) interpolated" if n else "")

    def mp_probe_changed(self):
        """Charge and Lennard-Jones parameters of the chosen probe"""
        from Grid_preparation.probes import PROBES
        probe = PROBES.get(self.mp_probe.currentData() or MP_DEFAULTS["probe"], {}).get("multiparticle", {})
        self.mp_charge.setValue(float(probe.get("charge", 0.0)))
        self.mp_LJ = {"sigma": float(probe.get("sigma", 3.0)), "epsilon_K": float(probe.get("epsilon_K", 0.0))}

    def set_field_unit(self, unit):
        """The energy step and cutoff fields in unit (suffix, label, decimals); their values are not changed"""
        decimals = STEP_DECIMALS.get(unit, 3)
        self.e_step.setDecimals(decimals)
        self.e_step.setRange(10.0 ** -decimals, 1000.0)
        self.e_step.setSingleStep(0.5 * 10.0 ** (3 - decimals))     #0.5 kJ/mol, 0.005 eV, 0.0005 Hartree
        self.e_step.setSuffix(f" {unit}")
        self.e_cutoff_label.setText(f"Energy cutoff [{unit} or Zero]:")
        self.e_threshold_label.setText(f"Basin threshold [{unit}]:")
        self.current_analysis_unit = unit

    def analysis_unit_changed(self, unit):
        """Another energy unit of the analysis: the energy step and cutoff are converted to it (the same energies)"""
        factor = ENERGY_CONVERSION[self.current_analysis_unit] / ENERGY_CONVERSION[unit]
        step = self.e_step.value() * factor
        self.set_field_unit(unit)
        self.e_step.setValue(step)
        for field in (self.e_cutoff, self.e_threshold):
            try:
                field.setText(f"{float(field.text()) * factor:.6g}")
            except ValueError:                                          #"Zero" (or not a number yet)
                pass
        self.update_conversions()

    def conversion_unit(self):
        """The unit the energy step and cutoff are also shown in: kJ/mol if the analysis is in another unit, else the
        unit of the cube file; None if both are kJ/mol"""
        if self.analysis_unit.currentText() != "kJ/mol":
            return "kJ/mol"
        unit = self.e_unit.currentText()
        return unit if unit in ENERGY_CONVERSION and unit != "kJ/mol" else None

    def update_conversions(self, *_):
        """'= 0.965 kJ/mol' next to the energy step and cutoff (entered in the energy unit of the analysis)"""
        unit = self.conversion_unit()

        def converted(text):
            try:
                value = float(str(text).strip())
            except ValueError:
                return ""
            kJ = value * ENERGY_CONVERSION[self.analysis_unit.currentText()]
            return f"= {kJ / ENERGY_CONVERSION[unit]:.4g} {unit}"

        self.e_step_converted.setText(converted(self.e_step.value()) if unit else "")
        self.e_cutoff_converted.setText(converted(self.e_cutoff.text()) if unit else "")
        self.e_step_converted.setVisible(bool(unit))
        self.e_cutoff_converted.setVisible(bool(unit))

    def update_enabled(self):
        """A dynamic energy step / cutoff is found by EnGOAT: its field is greyed out.
        (The value still serves as the starting step, and as the cutoff if no breakthrough is found.)"""
        self.e_step.setEnabled(not self.dynamic_e_step.isChecked())
        self.e_cutoff.setEnabled(not self.dynamic_e_cutoff.isChecked())
        self.e_threshold.setEnabled(not self.threshold_is_step.isChecked())
        if self.threshold_is_step.isChecked() or not self.e_threshold.text().strip():
            self.e_threshold.setText(f"{self.e_step.value():.6g}")      #a starting value when it is unticked

    # --- Parameters ---

    def set_parameters(self, params):
        """params: keyword arguments of FES_analysis.run(); E_step and E_cutoff in params["Analysis_unit"]"""
        self.e_unit.setCurrentText(params["E_unit"])
        unit = params.get("Analysis_unit") or "kJ/mol"
        self.analysis_unit.blockSignals(True)                          #the values are in this unit: no conversion
        self.analysis_unit.setCurrentText(unit)
        self.analysis_unit.blockSignals(False)
        self.set_field_unit(unit)
        self.e_step.setValue(float(params["E_step"]))
        cutoff = params["E_cutoff"]
        self.e_cutoff.setText("Zero" if str(cutoff).strip().lower() in ("zero", "auto") else f"{float(cutoff):.6g}")
        threshold = params.get("E_threshold", DEFAULTS["E_threshold"])
        follows_step = isinstance(threshold, str) and threshold.strip().lower() in ("e_step", "step")
        self.threshold_is_step.setChecked(follows_step)
        self.e_threshold.setText(f"{float(params['E_step']):.6g}" if follows_step else f"{float(threshold):.6g}")
        self.dynamic_e_step.setChecked(is_on(params["Dynamic_E_step"]))
        self.dynamic_e_cutoff.setChecked(is_on(params.get("Dynamic_E_cutoff", "off")))
        mode = symmetry_mode(params.get("Apply_symmetry", "off"))
        self.apply_symmetry.setChecked(mode != "off")
        self.force_symmetry.setChecked(mode == "force")
        small = int(params.get("Small_basins", DEFAULTS["Small_basins"]) or 0)
        self.remove_small_basins.setChecked(small > 0)
        self.small_basins.setValue(small if small > 0 else DEFAULTS["Small_basins"])
        self.small_basins.setEnabled(small > 0)
        self.kmc_group.setChecked(bool(params["run_kMC"]))
        self.kmc_group.set_values(params["temperatures"], params["kMC_steps"], params["kMC_runs"], params["particle_mass"])
        mp = params.get("Multiparticle")
        self.mp_group.setChecked(bool(mp) and self.mp_available)
        if mp:
            probes = [self.mp_probe.itemData(i) for i in range(self.mp_probe.count())]
            if mp.get("probe") in probes:
                self.mp_probe.setCurrentIndex(probes.index(mp["probe"]))
            self.mp_loading.setValue(int(mp.get("loading", 1)))
            self.mp_charge.setValue(float(mp.get("charge", 0.0)))
            self.mp_LJ = {"sigma": float(mp.get("sigma", self.mp_LJ["sigma"])),          #as saved (input.json)
                          "epsilon_K": float(mp.get("epsilon_K", self.mp_LJ["epsilon_K"]))}
            self.mp_temperature.setValue(float(mp.get("temperature", self.mp_temperature.value())))
            self.mp_cycles.setValue(int(mp.get("cycles", self.mp_cycles.value())))
            self.mp_supercell.setValue(float(mp.get("supercell", self.mp_supercell.value())))
            self.mp_interpolation.setValue(int(mp.get("interpolation", 0) or 0))
        self.mp_box.set_status(self.mp_status())
        self.update_enabled()
        self.update_conversions()

    def parameters(self):
        """TuTraSt and kMC keyword arguments of EnGOAT.run() (raises ValueError for invalid input)"""
        cutoff_text = self.e_cutoff.text().strip()
        E_cutoff = "zero" if cutoff_text.lower() in ("zero", "auto") else float(cutoff_text)
        if self.threshold_is_step.isChecked():
            E_threshold = "E_step"
        else:
            try:
                E_threshold = float(self.e_threshold.text())
            except ValueError:
                raise ValueError(f"The basin threshold must be a number (got {self.e_threshold.text()!r}).") from None

        run_kMC = self.kmc_group.isChecked()
        kmc = self.kmc_group.values(require_temperatures=run_kMC)

        return {
            "E_unit": self.e_unit.currentText(),
            "Analysis_unit": self.analysis_unit.currentText(),
            "E_step": float(self.e_step.value()),
            "E_cutoff": E_cutoff,
            "E_threshold": E_threshold,
            "Dynamic_E_step": on_off(self.dynamic_e_step.isChecked()),
            "Dynamic_E_cutoff": on_off(self.dynamic_e_cutoff.isChecked()),
            "Apply_symmetry": ("off" if not (self.symmetry_available and self.apply_symmetry.isChecked())
                               else "force" if self.force_symmetry.isChecked() else "on"),
            "Small_basins": int(self.small_basins.value()) if self.remove_small_basins.isChecked() else 0,
            "run_kMC": run_kMC,
            "temperatures": kmc["temperatures"] or list(DEFAULTS["temperatures"]),
            "kMC_steps": kmc["kMC_steps"],
            "kMC_runs": kmc["kMC_runs"],
            "particle_mass": kmc["particle_mass"],
            "Multiparticle": self.multiparticle(),
        }

    def multiparticle(self):
        """Parameters of the multi-particle correction of a cube file, or None"""
        if not self.mp_available or not self.mp_group.isChecked():
            return None
        return {"probe": self.mp_probe.currentData(), "loading": int(self.mp_loading.value()), "charge": float(self.mp_charge.value()),
                "sigma": self.mp_LJ["sigma"], "epsilon_K": self.mp_LJ["epsilon_K"],
                "temperature": float(self.mp_temperature.value()), "cycles": int(self.mp_cycles.value()),
                "supercell": float(self.mp_supercell.value()), "interpolation": int(self.mp_interpolation.value())}


class EnGOATDialog(QDialog):
    RUN = 1                         # result codes of exec()
    OPEN_RESULTS = 2

    def __init__(self, parent=None, cube_file=None, previous=None):
        super().__init__(parent)

        self.setWindowTitle("New calculation – cube file")
        self.setMinimumWidth(520)
        self.setStyleSheet(STYLE)

        self.create_ui()
        self.settings.set_parameters({**DEFAULTS, **(previous or {})})

        if cube_file:
            self.set_cube_file(cube_file)
        fit_to_contents(self)                       #the size of the boxes (again when the box below the folders opens)

    # ------------------------------------------------------------------
    # UI
    # ------------------------------------------------------------------

    def create_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        # --- Cube file and output folder ---
        file_group = QGroupBox("Structure")
        file_layout = QFormLayout(file_group)

        cube_row = QHBoxLayout()
        self.cube_edit = QLineEdit()
        self.cube_edit.setPlaceholderText("Select a .cube file...")
        self.cube_edit.setReadOnly(True)
        browse_button = QPushButton("Browse")
        browse_button.clicked.connect(self.browse_cube_file)
        cube_row.addWidget(self.cube_edit)
        cube_row.addWidget(browse_button)
        file_layout.addRow("Cube file:", cube_row)

        output_row = QHBoxLayout()
        self.output_edit = QLineEdit()
        self.output_edit.setPlaceholderText("Folder of the cube file")
        output_button = QPushButton("Browse")
        output_button.clicked.connect(self.browse_output_folder)
        output_row.addWidget(self.output_edit)
        output_row.addWidget(output_button)
        file_layout.addRow("Output folder:", output_row)

        self.input_hint = QLabel("")
        self.input_hint.setObjectName("hint")
        self.input_hint.setWordWrap(True)
        file_layout.addRow(self.input_hint)

        layout.addWidget(file_group)

        # --- TuTraSt and kMC parameters; the multi-particle correction (collapsed) right below the folders ---
        self.settings = EnGOATParameters(self)
        layout.addWidget(self.settings.mp_box)
        layout.addWidget(self.settings)
        layout.addStretch()

        # --- Buttons ---
        button_layout = QHBoxLayout()

        self.open_results_button = QPushButton("Open existing results")
        self.open_results_button.setToolTip("Show the results of an earlier run (EnGOAT_data.json in the output folder) without running EnGOAT")
        self.open_results_button.clicked.connect(lambda: self.done(self.OPEN_RESULTS))
        self.open_results_button.setEnabled(False)
        button_layout.addWidget(self.open_results_button)

        button_layout.addStretch()

        cancel_button = QPushButton("Cancel")
        cancel_button.clicked.connect(self.reject)
        button_layout.addWidget(cancel_button)

        self.run_button = QPushButton("Run EnGOAT")
        self.run_button.setObjectName("run_button")
        self.run_button.setDefault(True)
        self.run_button.clicked.connect(self.run_clicked)
        button_layout.addWidget(self.run_button)

        layout.addLayout(button_layout)

        self.output_edit.textChanged.connect(self.update_open_results_button)

    # ------------------------------------------------------------------
    # Files
    # ------------------------------------------------------------------

    def browse_cube_file(self):
        file_path = files.open_file(self, "Open cube file", "Cube files (*.cube);;All files (*)", self.cube_edit.text())
        if file_path:
            self.set_cube_file(file_path)

    def browse_output_folder(self):
        folder = files.open_folder(self, "Select output folder", self.output_folder())
        if folder:
            self.output_edit.setText(folder)

    def set_cube_file(self, file_path):
        cube_path = Path(file_path)
        self.cube_edit.setText(str(cube_path))
        output = default_output_folder(cube_path)
        self.output_edit.setText(str(output))

        input_file = output / "input.json"                     #Parameters of an earlier run in the output folder
        if not input_file.exists():
            input_file = cube_path.parent / "input.json"
        self.input_hint.setText("")
        if input_file.exists():
            try:
                with open(input_file, "r", encoding="utf-8") as f:
                    params = json.load(f)
                warnings = []
                self.settings.set_parameters(parameters_from_input(params, input_file.parent, warnings))
                self.input_hint.setText(f"Parameters taken from {input_file.name} in this folder."
                                        + "".join(f"\nWarning: {warning}" for warning in warnings))
            except (OSError, ValueError, KeyError, TypeError):
                self.input_hint.setText(f"{input_file.name} in this folder could not be read; using the current parameters.")

    def output_folder(self):
        return self.output_edit.text().strip()

    def update_open_results_button(self):
        folder = self.output_folder()
        self.open_results_button.setEnabled(bool(folder) and (Path(folder) / "EnGOAT_data.json").exists())

    # ------------------------------------------------------------------
    # Parameters
    # ------------------------------------------------------------------

    def set_parameters(self, params):
        self.settings.set_parameters(params)

    def parameters(self):
        """Keyword arguments of EnGOAT.run() (raises ValueError for invalid input)"""
        if not self.cube_edit.text():
            raise ValueError("Please select a cube file.")
        return {
            "cube_file": self.cube_edit.text(),
            "output_dir": self.output_folder() or os.path.dirname(self.cube_edit.text()),
            **self.settings.parameters(),
        }

    def run_clicked(self):
        try:
            self.parameters()
        except ValueError as error:
            QMessageBox.warning(self, "Invalid input", f"Please check the input values.\n\n{error}")
            return
        self.done(self.RUN)


def parameters_from_input(params, folder=".", warnings=None):
    """input.json (any version, FES_analysis/input_file.py) -> dialog parameters. For a CIF or a trajectory, the analysis
    parameters only (the multi-particle correction belongs to the grid, not to the cube dialog). warnings: a list that
    gets the warnings about misspelled names in the file."""
    from FES_analysis import input_file
    kwargs = input_file.run_arguments(params, folder, reuse=False)
    if warnings is not None:
        warnings.extend(kwargs["input_warnings"])
    keys = ("E_unit", "Analysis_unit", "E_step", "E_cutoff", "E_threshold", "Dynamic_E_step", "Dynamic_E_cutoff", "Apply_symmetry", "Small_basins",
            "run_kMC", "temperatures", "kMC_steps", "kMC_runs", "particle_mass")
    parameters = {key: kwargs[key] for key in keys}
    parameters["Multiparticle"] = kwargs.get("Multiparticle") if "sampling" not in kwargs else None
    return parameters


def input_from_parameters(parameters):
    """EnGOAT.run() keyword arguments -> input.json (FES_analysis/input_file.py), written to the output folder.
    parameters["source"]: the File/sampling/MD_data/multiparticle blocks of an earlier run (Rerun FES Analysis)."""
    from FES_analysis import input_file
    return input_file.input_from_arguments(parameters, parameters["output_dir"], parameters.get("source"))
