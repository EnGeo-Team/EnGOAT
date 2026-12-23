"""
The isolated groups of the selected layer's level, one line each (the control panel has a single entry for all of them):
show, color, opacity, and ... for the basins and transition states of a group (GroupDialog).
"""
from PySide6.QtWidgets import (
    QCheckBox, QDialog, QDoubleSpinBox, QGridLayout, QHBoxLayout, QLabel, QPushButton,
    QScrollArea, QVBoxLayout, QWidget
)

from gui.control_panel import ControlPanel
from gui.smooth_view import volume_area
from gui import units                   #display energy unit (View > Energy unit)


class IsolatedGroupsDialog(QDialog):

    def __init__(self, project, open_group=None):
        super().__init__()
        self.project = project
        self.open_group = open_group                    #callable(ID): opens the GroupDialog of a group

        self.setWindowTitle(f"Isolated groups at {units.energy_with_unit(project.level_energy(project.selected_layer.level), 1)}")
        self.resize(620, 420)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        content = QWidget()
        grid = QGridLayout(content)
        grid.setHorizontalSpacing(12)

        for column, header in enumerate(("Isolated group", "Basins", "TS", f"E min ({units.label()})", "Volume (Å³)", "Show", "Color", "Opacity", "")):
            grid.addWidget(QLabel(f"<b>{header}</b>"), 0, column)

        self.widgets = {}
        for row, (ID, group) in enumerate(project.isolated_groups.items(), start=1):
            style = project.plotting_data["isolated_groups"][str(ID)]
            V = volume_area(group)[0]

            grid.addWidget(QLabel(str(ID)), row, 0)
            grid.addWidget(QLabel(str(len(group["basin_list"]))), row, 1)
            grid.addWidget(QLabel(str(len(group["TS_list"]))), row, 2)
            grid.addWidget(QLabel(units.energy_text(group['E_min'])), row, 3)
            grid.addWidget(QLabel(f"{V:.2f}"), row, 4)

            show = QCheckBox()
            show.setChecked(project.visibility["isolated_groups"][str(ID)])
            show.stateChanged.connect(lambda state, ID=ID: self.project.set_group_visibility("isolated_groups", ID, bool(state)))
            grid.addWidget(show, row, 5)

            color_button = QPushButton()
            color_button.setFixedSize(30, 20)
            ControlPanel.set_button_color(color_button, style["color"])
            color_button.clicked.connect(lambda _, ID=ID: self.change_color(ID))
            grid.addWidget(color_button, row, 6)

            opacity = QDoubleSpinBox()
            opacity.setRange(0.0, 1.0)
            opacity.setSingleStep(0.1)
            opacity.setValue(style["opacity"])
            opacity.valueChanged.connect(lambda value, ID=ID: self.project.set_group_style("isolated_groups", ID, "opacity", value))
            grid.addWidget(opacity, row, 7)

            details = QPushButton("...")
            details.setFixedWidth(30)
            details.setToolTip("Basins and transition states of this group")
            details.clicked.connect(lambda _, ID=ID: self.open_group(ID) if self.open_group else None)
            grid.addWidget(details, row, 8)

            self.widgets[str(ID)] = {"show": show, "color": color_button, "opacity": opacity}

        grid.setRowStretch(len(project.isolated_groups) + 1, 1)
        scroll.setWidget(content)
        layout.addWidget(scroll)

        buttons = QHBoxLayout()
        buttons.addStretch()
        close_button = QPushButton("Close")
        close_button.clicked.connect(self.close)
        buttons.addWidget(close_button)
        layout.addLayout(buttons)

    def change_color(self, ID):
        current = self.project.plotting_data["isolated_groups"][str(ID)]["color"]
        color = ControlPanel.choose_color(current)
        self.project.set_group_style("isolated_groups", ID, "color", color)
        ControlPanel.set_button_color(self.widgets[str(ID)]["color"], color)
        return None
