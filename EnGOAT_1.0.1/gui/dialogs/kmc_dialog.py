"""
Diffusion > Run kMC simulations: more kMC simulations on the results of a tab, at any time after the FES analysis
(new temperatures, more steps or runs). The TuTraSt analysis is not repeated.

    KMCDialog   temperatures, steps, runs and particle mass (the kMC box of the EnGOAT dialog, KMCSettings), filled
                with the "kmc" block of the input.json of the results; the temperatures that are already computed
                are left out (a temperature computed again replaces the earlier result)

Run: the main window runs the simulations in a separate process (gui/engoat_process.py, run_kMC_simulations). Every
finished temperature appears in the Diffusion menu; EnGOAT_data.json gets the new results and kmc.log the log.
"""
import json
from pathlib import Path

from PySide6.QtWidgets import QDialog, QHBoxLayout, QLabel, QMessageBox, QPushButton, QVBoxLayout

from FES_analysis import defaults
from gui.dialogs.engoat_dialog import STYLE, KMCSettings


class KMCDialog(QDialog):

    def __init__(self, project, parent=None):
        super().__init__(parent)
        self.project = project
        self.folder = Path(project.location)

        self.setWindowTitle("Run kMC simulations")
        self.setStyleSheet(STYLE)
        self.setMinimumWidth(460)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        computed = sorted(float(T) for T in (project.final_kMC_data or {}))
        N_tunnels = len(project.final_data["EnGOAT_data"]["tunnel_systems"])
        info = QLabel(f"kMC simulations on the TuTraSt analysis of this tab ({N_tunnels} tunnel system"
                      f"{'' if N_tunnels == 1 else 's'}); the energy landscape is not analysed again.\n"
                      + (f"Computed: {', '.join(f'{T:g}' for T in computed)} K. A temperature computed again is replaced."
                         if computed else "No kMC results yet."))
        info.setWordWrap(True)
        layout.addWidget(info)

        self.settings = KMCSettings()
        layout.addWidget(self.settings)

        settings, source = self.input_settings()
        self.settings.set_values([T for T in settings["temperatures"] if float(T) not in computed],
                                 settings["steps"], settings["runs"], settings["particle_mass"])
        hint = QLabel(f"Steps, runs and mass: {source}. Results: {self.folder.name}/EnGOAT_data.json, log: kmc.log")
        hint.setObjectName("hint")
        hint.setWordWrap(True)
        layout.addWidget(hint)

        buttons = QHBoxLayout()
        buttons.addStretch()
        cancel_button = QPushButton("Cancel")
        cancel_button.setAutoDefault(False)
        cancel_button.clicked.connect(self.reject)
        run_button = QPushButton("Run kMC")
        run_button.setObjectName("run_button")
        run_button.setAutoDefault(False)
        run_button.clicked.connect(self.run_clicked)
        buttons.addWidget(cancel_button)
        buttons.addWidget(run_button)
        layout.addLayout(buttons)

    def input_settings(self):
        """The "kmc" block of input.json next to the results (its particle mass: given, or of the probe / element),
        and where it came from; the defaults (FES_analysis/defaults.py) without a usable input.json"""
        from FES_analysis import input_file
        try:
            with open(self.folder / "input.json", encoding="utf-8") as f:
                return input_file.kmc_settings(json.load(f)), "as in input.json of this run"
        except (OSError, ValueError, KeyError, TypeError):
            return ({**defaults.KMC, "particle_mass": defaults.KMC["particle_mass"] or defaults.DEFAULT_MASS},
                    "defaults (no usable input.json next to the results)")

    def parameters(self):
        """output_dir, temperatures, kMC_steps, kMC_runs, particle_mass (raises ValueError for invalid input)"""
        return {"output_dir": str(self.folder), **self.settings.values()}

    def run_clicked(self):
        try:
            self.parameters()
        except ValueError as error:
            QMessageBox.warning(self, "Invalid input", f"Please check the input values.\n\n{error}")
            return
        self.accept()
