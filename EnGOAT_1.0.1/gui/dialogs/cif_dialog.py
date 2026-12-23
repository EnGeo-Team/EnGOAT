"""
Dialog for a CIF file (File > New calculation > From CIF file): energy grid and TuTraSt parameters.

    Structure (always shown)    CIF file, output folder, what was read (formula, space group, cell)
    page 1  Probe               probe (CH4, Li+, Na+, K+ or Custom: sigma, epsilon/k and mass of the user) and the
                                method that computes its energy (UFF, MACE)
            Grid                spacing in A (default 0.2 A for UFF and MACE) and the number of
                                grid points along a, b and c (set from the spacing: the counts closest to it that keep all
                                symmetry operations; they can also be edited directly),
                                optionally refined by spline interpolation (N points between the calculated points)
    page 2  TuTraSt parameters  TuTraSt and kMC (EnGOATParameters with CIF_DEFAULTS, mass from the probe)

Next shows page 2 below the same Structure part; Back returns to page 1.
Run EnGOAT returns RUN; parameters() then gives the keyword arguments of EnGOAT.run() including "sampling".
Open existing results returns OPEN_RESULTS (EnGOAT_data.json already in the output folder).
"""
import os
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QFormLayout, QGroupBox, QLabel, QLineEdit,
    QPushButton, QComboBox, QSpinBox, QMessageBox, QStackedWidget, QWidget, QCheckBox, QDoubleSpinBox,
    QSizePolicy, QScrollArea, QFrame
)

from gui.dialogs.engoat_dialog import (EnGOATParameters, DEFAULTS, CIF_DEFAULTS, STYLE, fit_to_contents,
                                       MULTIPARTICLE_TOOLTIP, multiparticle_fields, two_columns)

from Grid_preparation import grid as grid_tools
from Grid_preparation.Grid_sampling.pipeline import default_sampling, host_structure
from Grid_preparation.probes import (PROBES, probe_names, methods_for, method_available, method_defaults,
                             is_mace, is_custom_probe)
from gui import files


def read_structure(CIF_file):
    """Structure, space group symbol/number and the per-axis symmetry denominators of a CIF file"""
    from Grid_preparation.structure import read_cif
    structure = read_cif(CIF_file)
    symbol, number, ops = grid_tools.symmetry(structure)
    return structure, symbol, number, grid_tools.translation_denominators(ops)




class FittingScrollArea(QScrollArea):
    """Scroll area that asks for the full size of its content (so the dialog opens as large as it needs, up to the
    screen), but can shrink to a small height (then it scrolls)"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

    def sizeHint(self):
        hint = super().sizeHint()
        widget = self.widget()
        if widget is not None:
            content = widget.sizeHint()
            hint.setHeight(content.height() + 2 * self.frameWidth())
            hint.setWidth(max(hint.width(), content.width() + self.verticalScrollBar().sizeHint().width()))
        return hint

    def minimumSizeHint(self):
        hint = super().minimumSizeHint()
        widget = self.widget()
        if widget is not None:
            hint.setWidth(max(hint.width(), widget.minimumSizeHint().width() + self.verticalScrollBar().sizeHint().width()))
        hint.setHeight(120)
        return hint


class CIFDialog(QDialog):
    RUN = 1                                         #result codes of exec()
    OPEN_RESULTS = 2
    structure_changed = Signal(object, str)         #Another CIF file was chosen: (structure, CIF file)

    def __init__(self, parent, CIF_file, structure, space_group, denominators):
        super().__init__(parent)

        self.setWindowTitle("New calculation – CIF file")
        self.setMinimumWidth(520)
        self.setStyleSheet(STYLE)
        self.mass_probe = None                      #probe whose mass is in the particle mass field
        self.structure = None                       #set by set_structure (after the widgets are created)

        self.create_ui()
        self.set_structure(CIF_file, structure, space_group, denominators)

    # ------------------------------------------------------------------
    # UI
    # ------------------------------------------------------------------

    def create_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        # --- CIF file and output folder ---
        file_group = QGroupBox("Structure")
        file_layout = QFormLayout(file_group)

        cif_row = QHBoxLayout()
        self.cif_edit = QLineEdit()
        self.cif_edit.setReadOnly(True)
        browse_button = QPushButton("Browse")
        browse_button.clicked.connect(self.browse_CIF_file)
        cif_row.addWidget(self.cif_edit)
        cif_row.addWidget(browse_button)
        file_layout.addRow("CIF file:", cif_row)

        output_row = QHBoxLayout()
        self.output_edit = QLineEdit()
        output_button = QPushButton("Browse")
        output_button.clicked.connect(self.browse_output_folder)
        output_row.addWidget(self.output_edit)
        output_row.addWidget(output_button)
        file_layout.addRow("Output folder:", output_row)

        self.structure_info = QLabel("")
        self.structure_info.setObjectName("hint")
        self.structure_info.setWordWrap(True)
        file_layout.addRow(self.structure_info)

        #Messages from reading the CIF file (disorder, data block, ...): in a scroll area of limited height, so that
        #many messages do not make the dialog taller than the screen (and push the buttons out of reach)
        self.structure_notes = QLabel("")
        self.structure_notes.setObjectName("hint")
        self.structure_notes.setWordWrap(True)
        self.structure_notes.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.structure_notes.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        self.notes_scroll = QScrollArea()
        self.notes_scroll.setWidget(self.structure_notes)
        self.notes_scroll.setWidgetResizable(True)
        self.notes_scroll.setFrameShape(QFrame.NoFrame)
        self.notes_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.notes_scroll.hide()
        file_layout.addRow(self.notes_scroll)

        layout.addWidget(file_group)

        # --- Pages below the structure: 1 probe and grid, 2 TuTraSt parameters ---
        self.step_label = QLabel()                              #Step 1 of 2: ... (show_page)
        self.step_label.setStyleSheet("font-weight: bold;")
        layout.addWidget(self.step_label)
        self.pages = QStackedWidget()
        #The pages scroll inside the dialog when they do not fit on the screen: the buttons below always stay visible
        self.pages_scroll = FittingScrollArea()
        self.pages_scroll.setWidget(self.pages)
        layout.addWidget(self.pages_scroll, 1)

        grid_page = QWidget()
        page_layout = QVBoxLayout(grid_page)
        page_layout.setContentsMargins(0, 0, 0, 0)
        page_layout.setSpacing(8)
        self.pages.addWidget(grid_page)

        # --- Probe and method ---
        probe_group = QGroupBox("Probe")
        probe_form = QFormLayout(probe_group)

        self.probe_combo = QComboBox()
        for name in probe_names():
            self.probe_combo.addItem(PROBES[name]["label"], name)
        self.probe_combo.currentIndexChanged.connect(self.update_methods)
        self.method_combo = QComboBox()
        probe_form.addRow(two_columns([("Probe:", self.probe_combo), ("Method:", self.method_combo)]))

        # Custom probe: the user's Lennard-Jones parameters (UFF mixing with the framework) and mass
        custom = PROBES["Custom"]
        self.custom_sigma = QDoubleSpinBox()
        self.custom_sigma.setRange(0.5, 10.0)
        self.custom_sigma.setDecimals(3)
        self.custom_sigma.setSingleStep(0.05)
        self.custom_sigma.setSuffix(" Å")
        self.custom_sigma.setValue(custom["sigma"])
        self.custom_sigma.setToolTip("Lennard-Jones sigma of the probe (zero crossing). Mixed geometrically with the UFF "
                                     "parameters of the framework atoms; also the probe-probe sigma of the "
                                     "multi-particle correction.")
        self.custom_epsilon = QDoubleSpinBox()
        self.custom_epsilon.setRange(0.1, 5000.0)
        self.custom_epsilon.setDecimals(2)
        self.custom_epsilon.setSuffix(" K")
        self.custom_epsilon.setValue(custom["epsilon_K"])
        self.custom_epsilon.setToolTip("Lennard-Jones well depth of the probe, epsilon/k_B. Mixed geometrically with the "
                                       "framework; also the probe-probe epsilon of the multi-particle correction.")
        self.custom_mass = QDoubleSpinBox()
        self.custom_mass.setRange(0.1, 1000.0)
        self.custom_mass.setDecimals(3)
        self.custom_mass.setSuffix(" g/mol")
        self.custom_mass.setValue(1000 * custom["mass"])
        self.custom_mass.setToolTip("Mass of the probe: the particle mass of the kMC simulations (next page)")
        custom_grid = two_columns([("σ:", self.custom_sigma), ("ε/k:", self.custom_epsilon),
                                   ("Mass:", self.custom_mass), None])
        custom_grid.setContentsMargins(0, 0, 0, 0)
        self.custom_box = QWidget()
        self.custom_box.setLayout(custom_grid)
        self.custom_box.hide()
        probe_form.addRow(self.custom_box)

        # Probe ions that are also atoms of the CIF (e.g. Li): remove them all, one probe atom per (super)cell
        self.remove_probe = QCheckBox("Remove all probe ions from the structure")
        self.remove_probe.setChecked(True)
        self.remove_probe.setToolTip("The ions of the probe element are removed before the energies are calculated "
                                     "(symmetry and excluded volume too); they are still shown and written to the cube file.")
        self.remove_probe.toggled.connect(self.update_host)
        probe_form.addRow(self.remove_probe)

        self.method_info = QLabel("")                   #only when the method cannot be used (why)
        self.method_info.setObjectName("hint")
        self.method_info.setWordWrap(True)
        self.method_info.hide()
        probe_form.addRow(self.method_info)
        self.method_combo.currentIndexChanged.connect(self.update_method_info)

        page_layout.addWidget(probe_group)

        # --- Multi-particle correction (all probes; defaults per probe in Grid_preparation/probes.py) ---
        from Grid_preparation.Multiparticle_correction.multiparticle import DEFAULTS as MP_DEFAULTS
        self.mp_group = QGroupBox("Multi-particle correction")
        self.mp_group.setCheckable(True)
        self.mp_group.setChecked(False)
        self.mp_group.setToolTip(MULTIPARTICLE_TOOLTIP)
        self.mp_loading, self.mp_charge, self.mp_temperature, self.mp_cycles, self.mp_supercell = multiparticle_fields(MP_DEFAULTS)
        mp_layout = QVBoxLayout(self.mp_group)
        mp_layout.addLayout(two_columns([("Charge:", self.mp_charge), None,          #the probe: chosen above
                                         ("Loading per cell:", self.mp_loading), ("Min cell length:", self.mp_supercell),
                                         ("MC cycles:", self.mp_cycles), ("MC temperature:", self.mp_temperature)]))
        page_layout.addWidget(self.mp_group)

        # --- Grid ---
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
        points_row.addWidget(QLabel("Spacing:"))
        self.spacing_spin = QDoubleSpinBox()
        self.spacing_spin.setDecimals(3)
        self.spacing_spin.setRange(0.05, 5.0)
        self.spacing_spin.setSingleStep(0.05)
        self.spacing_spin.setSuffix(" Å")
        self.spacing_spin.setValue(0.2)
        self.spacing_spin.setKeyboardTracking(False)    #update the grid points when typing is finished
        self.spacing_spin.setToolTip("Spacing of the calculated grid: the grid points are set to the counts closest "
                                     "to it that keep all symmetry operations (default: 0.2 Å)")
        self.spacing_spin.valueChanged.connect(self.set_grid_from_spacing)
        points_row.addWidget(self.spacing_spin)
        grid_form.addRow("Grid points:", points_row)

        self.spacing_label = QLabel("")                 #spacing along a, b, c and the grid hint
        self.spacing_label.setObjectName("hint")
        self.spacing_label.setWordWrap(True)
        self.symmetry_hint = ""
        grid_form.addRow("", self.spacing_label)

        interpolation_row = QHBoxLayout()
        self.interpolation = QCheckBox("Interpolation:")
        self.interpolation.setChecked(False)
        self.interpolation.setToolTip("After the energies are calculated, a periodic cubic spline inserts points between "
                                      "the calculated grid points (the calculated points keep their energies)")
        self.interpolation_points = QSpinBox()
        self.interpolation_points.setRange(1, 10)
        self.interpolation_points.setValue(1)
        self.interpolation_points.setEnabled(False)
        interpolation_row.addWidget(self.interpolation)
        interpolation_row.addWidget(self.interpolation_points)
        interpolation_row.addWidget(QLabel("point(s) between calculated points"))
        interpolation_row.addStretch()
        self.interpolation.toggled.connect(self.update_spacing)
        self.interpolation.toggled.connect(self.interpolation_points.setEnabled)
        self.interpolation_points.valueChanged.connect(self.update_spacing)
        grid_form.addRow(interpolation_row)

        self.vdw_scale = QDoubleSpinBox()
        self.vdw_scale.setDecimals(2)
        self.vdw_scale.setRange(0.0, 3.0)
        self.vdw_scale.setSingleStep(0.05)
        self.vdw_scale.setSuffix(" × vdW radius")
        self.vdw_scale.setValue(grid_tools.DEFAULT_VDW_SCALE)
        self.vdw_scale.setToolTip("Grid points closer than this to an atom are not calculated (high energy); 0: none excluded")
        grid_form.addRow("Excluded volume:", self.vdw_scale)

        self.total_label = QLabel("")
        self.total_label.setObjectName("hint")
        grid_form.addRow(self.total_label)

        page_layout.addWidget(grid_group)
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
        self.next_button.setObjectName("next_button")
        self.next_button.clicked.connect(self.next_clicked)
        button_layout.addWidget(self.next_button)
        self.run_button = QPushButton("Run EnGOAT")
        self.run_button.setObjectName("run_button")
        self.run_button.clicked.connect(self.run_clicked)
        button_layout.addWidget(self.run_button)
        layout.addLayout(button_layout)

        self.output_edit.textChanged.connect(self.update_open_results_button)
        self.show_page(0)

        self.update_methods()

    # ------------------------------------------------------------------
    # Structure
    # ------------------------------------------------------------------

    def set_structure(self, CIF_file, structure, space_group, denominators):
        self.CIF_file = str(CIF_file)
        self.structure = structure
        self.denominators = list(denominators)
        self.cif_edit.setText(self.CIF_file)
        self.output_edit.setText(files.default_output_folder(self.CIF_file))

        self.show_structure_info(space_group)

        multiples = [f"{axis}: {d}" for axis, d in zip("abc", self.denominators) if d > 1]
        self.symmetry_hint = ("Multiples of " + ", ".join(multiples) + " keep all symmetry operations "
                              "(fewer points to calculate)." if multiples else "")
        for spin, d in zip(self.N_spins, self.denominators):
            spin.setSingleStep(d)
        self.set_grid_from_spacing()
        self.update_remove_probe()

    def show_structure_info(self, space_group):
        """Formula, space group (of the structure the energies are calculated for) and cell below the CIF file"""
        structure = self.structure
        a, b, c, alpha, beta, gamma = structure.cellpar
        notes = [str(line) for line in structure.log[1:]]                  #disorder, data block
        self.structure_info.setText(f"{structure.formula()} ({len(structure.elements)} atoms), {space_group}\n"
                                    f"a = {a:.4f}, b = {b:.4f}, c = {c:.4f} Å, "
                                    f"α = {alpha:.2f}°, β = {beta:.2f}°, γ = {gamma:.2f}°")
        self.show_structure_notes(notes)

    NOTES_MAX_LINES = 4                             #taller lists of CIF messages scroll

    def show_structure_notes(self, notes):
        """The messages of reading the CIF file below the cell, at most NOTES_MAX_LINES lines high (then a scroll bar)"""
        self.structure_notes.setText("\n".join(notes))
        self.notes_scroll.setVisible(bool(notes))
        if notes:
            line = self.structure_notes.fontMetrics().lineSpacing()
            self.notes_scroll.setMinimumHeight(min(len(notes), self.NOTES_MAX_LINES) * line + 4)
            self.notes_scroll.setMaximumHeight(min(len(notes) + 1, self.NOTES_MAX_LINES) * line + 4)   #(+1: a wrapped line)
            self.notes_scroll.verticalScrollBar().setValue(0)

    def showEvent(self, event):
        """Never taller than the screen: the buttons at the bottom stay reachable"""
        super().showEvent(event)
        screen = self.screen() or QGuiApplication.primaryScreen()
        if screen is None:
            return
        available = screen.availableGeometry()
        frame = self.frameGeometry().height() - self.geometry().height()       #title bar
        max_height = max(200, available.height() - frame)
        if self.height() > max_height:
            self.resize(self.width(), max_height)
        if self.frameGeometry().bottom() > available.bottom() or self.frameGeometry().top() < available.top():
            self.move(self.x(), available.top())

    def browse_CIF_file(self):
        file_path = files.open_file(self, "Open CIF file", "CIF files (*.cif);;All files (*)", self.CIF_file)
        if not file_path:
            return
        try:
            structure, symbol, number, denominators = read_structure(file_path)
        except Exception as error:
            QMessageBox.critical(self, "Could not read the CIF file", f"{file_path}\n\n{error}")
            return
        self.set_structure(file_path, structure, f"{symbol} (No. {number})", denominators)
        self.structure_changed.emit(structure, file_path)

    def browse_output_folder(self):
        folder = files.open_folder(self, "Select output folder", self.output_edit.text())
        if folder:
            self.output_edit.setText(folder)

    # ------------------------------------------------------------------
    # Probe / method
    # ------------------------------------------------------------------

    def update_methods(self):
        self.method_combo.clear()
        probe = self.probe_combo.currentData()
        if probe:
            self.method_combo.addItems(methods_for(probe))
        custom = is_custom_probe(probe)
        if custom != self.custom_box.isVisible():
            self.custom_box.setVisible(custom)
            fit_to_contents(self)
        self.update_remove_probe()
        self.update_method_info()

    def update_remove_probe(self):
        """The checkbox is shown when the probe is an element that the CIF contains"""
        probe = self.probe_combo.currentData()
        element = PROBES[probe].get("element") if probe else None
        present = bool(element) and self.structure is not None and element in self.structure.elements
        self.remove_probe_applicable = present
        self.remove_probe.setVisible(present)
        self.mp_applicable = bool(probe)                    #offered for every probe
        if probe:
            mp = PROBES[probe].get("multiparticle", {})
            if probe != getattr(self, "mp_probe", None):    #probe defaults (kept while the probe stays the same)
                self.mp_probe = probe
                self.mp_group.setChecked(bool(mp.get("enabled", False)))
                self.mp_charge.setValue(float(mp.get("charge", 0.0)))
            loading = mp.get("loading") or 1
            if element and self.structure is not None and element in self.structure.elements:
                loading = self.structure.elements.count(element)
            self.mp_loading.setValue(max(1, int(loading)))
        if present:
            n = self.structure.elements.count(element)
            self.remove_probe.setText(f"Remove all {element} ions from the structure ({n})")
        self.update_host()

    def update_method_info(self):
        probe, method = self.probe_combo.currentData(), self.method_combo.currentText()
        if probe and method:
            ok, reason = method_available(method)
            self.method_available = ok
            self.method_info.setText("" if ok else reason)
            self.method_info.setVisible(not ok)
            self.next_button.setEnabled(ok)
        if method and method != getattr(self, "defaults_method", None):     #grid defaults of the method (probes.py)
            self.defaults_method = method
            defaults = method_defaults(method)
            self.spacing_spin.blockSignals(True)        #the grid is set below, once
            self.spacing_spin.setValue(defaults["spacing"])
            self.spacing_spin.blockSignals(False)
            self.interpolation.setChecked(defaults["interpolation"] > 0)
            self.interpolation_points.setEnabled(defaults["interpolation"] > 0)
            if defaults["interpolation"] > 0:
                self.interpolation_points.setValue(defaults["interpolation"])
            if self.structure is not None:
                self.set_grid_from_spacing()

    def host(self):
        """The structure the energies are calculated for (without the probe atoms if they are removed)"""
        return host_structure(self.structure, self.sampling())

    def update_host(self):
        """Symmetry of the host (it can change when the probe atoms are removed): the space group shown, grid hint
        and default grid"""
        if self.structure is None or not hasattr(self, "N_spins"):
            return
        try:
            host = self.host()
            symbol, number, ops = grid_tools.symmetry(host)
            denominators = grid_tools.translation_denominators(ops)
        except Exception:
            return
        removed = sorted(set(self.structure.elements) - set(host.elements))
        self.show_structure_info(f"{symbol} (No. {number})" + (f" without {', '.join(removed)}" if removed else ""))
        if denominators != self.denominators:
            self.denominators = denominators
            multiples = [f"{axis}: {d}" for axis, d in zip("abc", denominators) if d > 1]
            self.symmetry_hint = ("Multiples of " + ", ".join(multiples) + " keep all symmetry operations "
                                  "(fewer points to calculate)." if multiples else "")
            for spin, d in zip(self.N_spins, denominators):
                spin.setSingleStep(d)
            self.set_grid_from_spacing()

    # ------------------------------------------------------------------
    # Grid
    # ------------------------------------------------------------------

    def cell_lengths(self):
        return np.linalg.norm(self.structure.cell, axis=1)

    def chosen_spacing(self):
        return self.spacing_spin.value()

    def set_grid_from_spacing(self, *_):
        """Grid points closest to the chosen spacing, among the counts that keep all symmetry operations"""
        if self.structure is None:
            return
        shape = grid_tools.default_shape(self.cell_lengths(), self.denominators, spacing=self.chosen_spacing())
        for spin, n in zip(self.N_spins, shape):
            spin.setValue(int(n))
        self.update_spacing()

    def grid_shape(self):
        return [spin.value() for spin in self.N_spins]

    def interpolation_factor(self):
        """Points inserted between calculated points (0: no interpolation)"""
        if not hasattr(self, "interpolation"):
            return 0
        return self.interpolation_points.value() if self.interpolation.isChecked() else 0

    def update_spacing(self, *_):
        if self.structure is None:
            return
        shape = self.grid_shape()
        factor = self.interpolation_factor() + 1
        if min(shape) < 1:
            return                                      #while the spin boxes are being filled
        lengths = list(self.cell_lengths())
        spacing = " × ".join(f"{length / n:.3f}" for length, n in zip(lengths, shape)) + " Å"
        if factor > 1:
            spacing += " → " + " × ".join(f"{length / (n * factor):.3f}" for length, n in zip(lengths, shape)) + " Å"
        lowered = [axis for axis, n, d in zip("abc", shape, self.denominators) if n % d]
        note = f" (lower symmetry along {', '.join(lowered)})" if lowered else ""
        self.spacing_label.setText(f"Spacing {spacing}{note}" + (f"\n{self.symmetry_hint}" if self.symmetry_hint else ""))
        text = f"{int(np.prod(shape)):,} grid points calculated"
        if factor > 1:
            text += f", {int(np.prod(shape)) * factor ** 3:,} after interpolation"
        self.total_label.setText(text)

    # ------------------------------------------------------------------

    # Pages
    # ------------------------------------------------------------------

    def show_page(self, page):
        """0: probe and grid, 1: TuTraSt parameters (the Structure part above stays)"""
        self.page = page
        self.pages.setCurrentIndex(page)
        self.step_label.setText(("Step 1 of 2: Energy grid", "Step 2 of 2: TuTraSt and kMC parameters")[page])
        for index in range(self.pages.count()):     #the window fits the page shown (not the larger of the two)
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
        return self.output_edit.text().strip() or files.default_output_folder(self.CIF_file)

    # ------------------------------------------------------------------

    def sampling(self):
        return default_sampling(self.CIF_file, self.output_edit.text().strip() or files.default_output_folder(self.CIF_file),
                                probe=self.probe_combo.currentData(), method=self.method_combo.currentText(),
                                grid_shape=self.grid_shape(),
                                remove_probe_atoms=getattr(self, "remove_probe_applicable", False) and self.remove_probe.isChecked(),
                                interpolation=self.interpolation_factor(),
                                multiparticle=self.multiparticle(), vdW_scale=self.vdw_scale.value(),
                                probe_parameters=self.custom_parameters())

    def custom_parameters(self):
        """sigma (A), epsilon/k (K) and mass (kg/mol) of the custom probe, or None for the other probes"""
        if not is_custom_probe(self.probe_combo.currentData()):
            return None
        return {"sigma": self.custom_sigma.value(), "epsilon_K": self.custom_epsilon.value(),
                "mass": self.custom_mass.value() / 1000}

    def probe_label(self, probe):
        """Name of the probe for the summary (a custom probe with its parameters)"""
        if is_custom_probe(probe):
            return (f"a custom Lennard-Jones probe (σ = {self.custom_sigma.value():g} Å, "
                    f"ε/k = {self.custom_epsilon.value():g} K)")
        return PROBES[probe]["label"]

    def multiparticle(self):
        """Parameters of the multi-particle correction, or None"""
        if not (getattr(self, "mp_applicable", False) and self.mp_group.isChecked()):
            return None
        return {"loading": int(self.mp_loading.value()), "charge": float(self.mp_charge.value()),
                "temperature": float(self.mp_temperature.value()), "cycles": int(self.mp_cycles.value()),
                "supercell": float(self.mp_supercell.value())}

    def next_clicked(self):
        if not self.method_combo.currentText():
            QMessageBox.warning(self, "No method", "Please choose a method for the probe.")
            return
        probe = self.probe_combo.currentData()
        custom = self.custom_parameters()
        mass = custom["mass"] if custom else PROBES[probe]["mass"]
        if (probe, mass) != self.mass_probe:        #particle mass of the probe (kept if edited for the same probe)
            self.settings.particle_mass.setText(f"{mass:g}")
            self.mass_probe = (probe, mass)
        Na, Nb, Nc = self.grid_shape()
        method = self.method_combo.currentText()
        summary = (f"Energy grid: {self.probe_label(probe)} with {method} "
                   f"on a {Na} x {Nb} x {Nc} grid, computed before the analysis "
                   f"({Path(self.sampling()['cube_file']).name}).")
        factor = self.interpolation_factor() + 1
        if factor > 1:
            summary += f" Interpolated to {Na * factor} x {Nb * factor} x {Nc * factor}."
        if is_mace(method):
            summary += " " + self.mace_summary()
        mp = self.multiparticle()
        if mp:
            summary += (f" Multi-particle correction: loading {mp['loading']} per cell, q = {mp['charge']:g} e, "
                        f"{mp['temperature']:g} K, {mp['cycles']:,} MC cycles, min cell length {mp['supercell']:g} Å.")
        self.grid_summary.setText(summary)
        self.show_page(1)

    def mace_summary(self):
        """Number of MACE single points (one per symmetry orbit, excluded points left out) and the supercell"""
        from Grid_preparation.Grid_sampling import mace
        host = self.host()
        shape = self.grid_shape()
        _, _, ops = grid_tools.symmetry(host)
        labels, _ = grid_tools.orbit_labels(shape, ops)
        excluded = grid_tools.excluded_points(host, shape, self.vdw_scale.value())
        index = np.arange(len(labels))
        n = int(np.count_nonzero(~excluded & ((labels == index) | excluded[labels])))
        repeats = mace.supercell_repeats(host.cell)
        atoms = len(host.elements) * int(np.prod(repeats)) + 1
        return (f"{n:,} MACE single points on a {' x '.join(map(str, repeats))} supercell ({atoms} atoms); "
                f"the remaining time is shown while it runs.")

    def parameters(self):
        """Keyword arguments of EnGOAT.run(), with the sampling parameters (raises ValueError for invalid input)"""
        sampling = self.sampling()
        return {"cube_file": sampling["cube_file"], "output_dir": self.output_folder(),
                **self.settings.parameters(), "sampling": sampling}

    def run_clicked(self):
        try:
            self.parameters()
        except ValueError as error:
            QMessageBox.warning(self, "Invalid input", f"Please check the input values.\n\n{error}")
            return
        self.done(self.RUN)
