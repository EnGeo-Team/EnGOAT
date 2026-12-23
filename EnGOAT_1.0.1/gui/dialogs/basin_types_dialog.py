"""
Color basins by type (Volumetric data panel): basins that are equivalent by symmetry (FES_analysis/basin_types.py) get the
same color.

The colors chosen in the window (and the TS color) are remembered by the project (Project.basin_type_colors): the window
shows them again when it is reopened, and File > Save keeps them (EnGOAT_view.json).

The color scheme (View > Color scheme, gui/coloring.py) gives every type a color: type n its n-th color, as
for the MEPs (View > Color MEPs: Color by symmetry); the color of each type can then be changed. Show, color and opacity are only
changed in the window until Plot: then every basin of each type gets them (Project.apply_basin_types; in the selected
layer, kept at every level), and all transition states the TS color (black by default; unticked: they keep theirs).
Reset: basins and transition states back to the colors of their tunnel systems and isolated groups.
"""
from PySide6.QtWidgets import (
    QCheckBox, QDialog, QDoubleSpinBox, QGridLayout, QHBoxLayout, QLabel, QPushButton, QScrollArea,
    QVBoxLayout, QWidget
)

from gui.dialogs.group_dialog import GroupDialog
from gui import coloring
from gui.palettes import PALETTES
from gui import units                   #display energy unit (View > Energy unit)
from gui.plotting.matplotlib.plot_histogram import plot_energy_histogram

DEFAULT_TS_COLOR = (0.0, 0.0, 0.0)
MAX_LISTED = 6                  #basin IDs written out in a row (then "...")


class BasinTypesDialog(QDialog):

    def __init__(self, project, parent=None):
        super().__init__(parent)
        self.project = project
        self.setWindowTitle("Color basins by type")
        self.resize(720, 460)

        self.types, symbol = project.basin_types()
        visibility = project.visibility["individual_basins"]
        styles = project.plotting_data["basins"]
        colors = coloring.colors(len(self.types))
        remembered = project.basin_type_colors()                        #chosen when the window was open before
        chosen = remembered["colors"] if remembered["n_types"] == len(self.types) else {}
        self.entries = []
        for n, basin_type in enumerate(self.types):
            color = chosen.get(str(basin_type["ID"]))
            self.entries.append({"basins": basin_type["basins"], "type_ID": str(basin_type["ID"]),
                                 "color": tuple(color) if color else colors[n],
                                 "scheme_color": None if color else (n, len(self.types)),   #the n-th color of the scheme (None: chosen)
                                 "opacity": styles[basin_type["basins"][0]]["opacity"],
                                 "shown": any(visibility.get(ID) for ID in basin_type["basins"])})

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        # --- Header: what was found, the color scheme ---
        header = QWidget()
        header.setObjectName("typesHeader")
        header.setStyleSheet("#typesHeader { background-color: #f4f6f9; border: 1px solid #dde2ea; border-radius: 6px; }")
        header_layout = QHBoxLayout(header)
        n_basins = sum(len(t["basins"]) for t in self.types)
        found = (f"<b>{len(self.types)} basin types</b> of {n_basins} basins (space group {symbol})" if symbol
                 else f"<b>No symmetry found</b>: each of the {n_basins} basins is its own type")
        header_layout.addWidget(QLabel(found), 1)
        scheme = QLabel(f"Colors: {PALETTES[coloring.scheme()][0]}")
        scheme.setToolTip("The color scheme is chosen in View > Color scheme")
        header_layout.addWidget(scheme)
        layout.addWidget(header)

        # --- One row per type ---
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        content = QWidget()
        grid = QGridLayout(content)
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(4)
        for column, text in enumerate(("Type", "Basins", f"E min ({units.label()})", "V per basin (Å³)", "Show", "Color", "Opacity", "")):
            grid.addWidget(QLabel(f"<b>{text}</b>"), 0, column)

        # All types at once
        self.show_all = QCheckBox("All")
        self.show_all.setStyleSheet("font-weight: bold;")
        self.show_all.setChecked(all(entry["shown"] for entry in self.entries))
        self.show_all.toggled.connect(self.show_all_changed)
        self.opacity_all = QDoubleSpinBox()
        self.opacity_all.setRange(0.0, 1.0)
        self.opacity_all.setSingleStep(0.1)
        self.opacity_all.setValue(self.entries[0]["opacity"] if self.entries else 0.5)
        self.opacity_all.valueChanged.connect(self.opacity_all_changed)
        grid.addWidget(self.show_all, 1, 4)
        grid.addWidget(self.opacity_all, 1, 6)

        self.widgets = []
        for row, (basin_type, entry) in enumerate(zip(self.types, self.entries), start=2):
            basins = basin_type["basins"]
            listed = ", ".join(f"B{ID}" for ID in basins[:MAX_LISTED]) + (", ..." if len(basins) > MAX_LISTED else "")
            basins_label = QLabel(f"{len(basins)}: {listed}")
            basins_label.setToolTip(", ".join(f"B{ID}" for ID in basins))
            grid.addWidget(QLabel(f"<b>T{basin_type['ID']}</b>"), row, 0)
            grid.addWidget(basins_label, row, 1)
            grid.addWidget(QLabel(units.energy_text(basin_type['E_min'])), row, 2)
            grid.addWidget(QLabel(f"{basin_type['V']:.2f}"), row, 3)

            show = QCheckBox()
            show.setChecked(entry["shown"])
            show.toggled.connect(lambda state, entry=entry: entry.update(shown=bool(state)))
            grid.addWidget(show, row, 4)

            color = QPushButton()
            color.setFixedSize(30, 20)
            GroupDialog.set_button_color(color, entry["color"])
            color.clicked.connect(lambda _, n=row - 2: self.choose_color(n))
            grid.addWidget(color, row, 5)

            opacity = QDoubleSpinBox()
            opacity.setRange(0.0, 1.0)
            opacity.setSingleStep(0.1)
            opacity.setValue(entry["opacity"])
            opacity.valueChanged.connect(lambda value, entry=entry: entry.update(opacity=float(value)))
            grid.addWidget(opacity, row, 6)

            histogram = GroupDialog.create_histogram_button()
            histogram.setToolTip("Energy-volume histogram of one basin of the type (they are all the same)")
            histogram.clicked.connect(lambda _, n=row - 2: self.plot_histogram(n))
            grid.addWidget(histogram, row, 7)

            self.widgets.append({"show": show, "color": color, "opacity": opacity})

        grid.setRowStretch(len(self.types) + 2, 1)
        scroll.setWidget(content)
        layout.addWidget(scroll, 1)

        # --- All transition states ---
        TS_row = QHBoxLayout()
        self.TS_on = QCheckBox("TS color (all transition states):")
        self.TS_on.setStyleSheet("font-weight: bold;")
        self.TS_on.setChecked(remembered["TS_on"])
        self.TS_on.setToolTip("Plot gives every transition state this color; unticked, they keep their colors")
        self.TS_color = tuple(remembered["TS_color"]) if remembered["TS_color"] else DEFAULT_TS_COLOR
        self.TS_button = QPushButton()
        self.TS_button.setFixedSize(30, 20)
        GroupDialog.set_button_color(self.TS_button, self.TS_color)
        self.TS_button.clicked.connect(self.choose_TS_color)
        self.TS_button.setEnabled(self.TS_on.isChecked())
        self.TS_on.toggled.connect(self.TS_button.setEnabled)
        self.TS_on.toggled.connect(lambda _: self.remember())
        TS_row.addWidget(self.TS_on)
        TS_row.addWidget(self.TS_button)
        TS_row.addStretch()
        layout.addLayout(TS_row)

        # --- Plot / Close ---
        buttons = QHBoxLayout()
        hint = QLabel("Changes are drawn with Plot (selected layer).")
        hint.setStyleSheet("color: #666;")
        buttons.addWidget(hint, 1)
        reset_button = QPushButton("Reset")
        reset_button.setToolTip("Basins and transition states back to the colors of their tunnel systems and isolated groups")
        reset_button.clicked.connect(lambda _: self.project.reset_group_colors())
        plot_button = QPushButton("Plot")
        plot_button.setDefault(True)
        plot_button.clicked.connect(lambda _: self.project.apply_basin_types(
            self.entries, self.TS_color if self.TS_on.isChecked() else None))
        close_button = QPushButton("Close")
        close_button.clicked.connect(self.close)
        buttons.addWidget(reset_button)
        buttons.addWidget(plot_button)
        buttons.addWidget(close_button)
        layout.addLayout(buttons)

    # --- Changes in the window (drawn with Plot) ---

    def choose_color(self, n):
        color = GroupDialog.choose_color(self.entries[n]["color"])
        if tuple(color) != tuple(self.entries[n]["color"]):
            self.entries[n]["scheme_color"] = None                      #chosen: kept when the color scheme changes
        self.entries[n]["color"] = color
        GroupDialog.set_button_color(self.widgets[n]["color"], color)
        self.remember()
        return None

    def choose_TS_color(self):
        self.TS_color = GroupDialog.choose_color(self.TS_color)
        GroupDialog.set_button_color(self.TS_button, self.TS_color)
        self.remember()
        return None

    def remember(self):
        """The chosen colors to the project, which shows them again when the window is reopened"""
        self.project.set_basin_type_colors({
            "n_types": len(self.types),
            "colors": {entry["type_ID"]: entry["color"] for entry in self.entries if entry["scheme_color"] is None},
            "TS_on": self.TS_on.isChecked(), "TS_color": self.TS_color})
        return None

    def show_all_changed(self, state):
        for widgets in self.widgets:
            widgets["show"].setChecked(bool(state))
        return None

    def opacity_all_changed(self, value):
        for widgets in self.widgets:
            widgets["opacity"].setValue(value)
        return None

    def plot_histogram(self, n):
        basin_type = self.types[n]
        ID = basin_type["basins"][0]
        data = self.project.final_data["EnGOAT_data"]["basin_data"]
        basin = data.get(int(ID), data.get(ID, {}))
        plot_energy_histogram(basin.get("histogram"), f"Energy-Volume Histogram of basin type T{basin_type['ID']} (B{ID})",
                              self.entries[n]["color"])
        return None
