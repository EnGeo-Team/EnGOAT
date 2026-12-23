from PySide6.QtWidgets import (
    QGroupBox, 
    QHBoxLayout,
    QSlider, 
    QLabel, 
    QComboBox,
    QRadioButton, 
    QDoubleSpinBox, 
    QScrollArea,
    QWidget,
    QPushButton,
    QVBoxLayout,
    QCheckBox, 
        QFrame,
    QSizePolicy
)

from PySide6.QtCore import Qt

from gui import units                   #display energy unit (Energy > Energy unit)
from gui import widgets


VIEW_MODES = {"Volumetric view": "volume", "Smooth view": "smooth", "Graph view": "graph"}     #dropdown text -> Project.view_mode


class ControlPanel(QWidget):

    def __init__(self):
        super().__init__()

        #-----------------------------------------------------
        # Main_window will asign the project to a control panel when build_control_panel(project) is called
        #-----------------------------------------------------
        self.project = None
        
        #-----------------------------------------------------
        # Set style of boxes
        #-----------------------------------------------------
        self.setStyleSheet("""
            QGroupBox {
                font-weight: bold;
                border: 1px solid #ccc;
                margin-top: 6px;
            }

            QGroupBox::title {
                subcontrol-origin: margin;
                left: 8px;
                padding: 0 3px 0 3px;
            }
        """)
        
        #-----------------------------------------------------
        # Create layout
        #-----------------------------------------------------
        main_layout = QVBoxLayout(self)

        # Scroll bar for the inner content
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setMinimumWidth(330)   # try 280–350 depending on your UI

        # The inner content where everything is added
        content_widget = QWidget()
        self.content_layout = QVBoxLayout(content_widget)
        self.content_layout.setAlignment(Qt.AlignTop)

        # Add the inner content to scroll
        scroll.setWidget(content_widget)

        # Add the scroll to main layout
        main_layout.addWidget(scroll)

        # (Structures are loaded with File > New calculation or File > Open results)


    def build_control_panel(self, project):

        # Clear old widgets
        while self.content_layout.count():
            item = self.content_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

        # set the project
        self.project = project

        # A dictionary where all buttons are stored
        widgets = {}

        if project is not None:

            # Once the project is set, build the control buttons of everything that has been loaded so far
            # (while EnGOAT is running, the panels appear one after the other)
            if project.has("cube"):
                widgets["UC_panel"] = self.build_UC_panel()
            else:
                self.build_waiting_panel("Atoms and Bonds", "Reading the cube file...")

            if project.has("levels"):
                widgets["isosurface_panel"] = self.build_isosurface_panel()
            elif project.has("cube"):
                self.build_waiting_panel("Isosurface", "Waiting for the energy levels...")

            if project.has("TuTraSt"):
                widgets["volumetric_panel"] = self.build_volumetric_panel()
            elif project.has("cube"):
                self.build_waiting_panel("Volumetric Data", "Waiting for the TuTraSt analysis...")

            self.content_layout.addStretch()

        return widgets

    def build_waiting_panel(self, title, text):
        """Placeholder for a panel whose data is still being calculated"""

        group = QGroupBox(title)
        layout = QVBoxLayout()
        label = QLabel(text)
        label.setStyleSheet("QLabel { color: #888888; font-style: italic; font-weight: normal; }")
        layout.addWidget(label)
        group.setLayout(layout)
        self.content_layout.addWidget(group)

        return None

    #-----------------------------------------------------
    # Build the UC section of the control panel
    #-----------------------------------------------------

    def build_UC_panel(self):

        UC_group = QGroupBox("Atoms and Bonds")
        UC_layout = QVBoxLayout()

        UC_widgets = {}

        # UC outline toggle button
        #UC_outline_toggle = QCheckBox("Show unit cell outline")
        #UC_outline_toggle.setChecked(self.project.visibility["UC_outline"])
        #UC_widgets["UC_outline_toggle"] = UC_outline_toggle
        #UC_layout.addWidget(UC_outline_toggle)

        ## UC parameters toggle button
        #UC_parameters_toggle = QCheckBox("Show unit cell parameters")
        #UC_parameters_toggle.setChecked(self.project.visibility["UC_parameters"])
        #UC_widgets["UC_parameters_toggle"] = UC_parameters_toggle
        #UC_layout.addWidget(UC_parameters_toggle)

        # --- ATOMS ROW ---
        atoms_row = QHBoxLayout()

        atoms_toggle = QCheckBox("Display atoms")
        atoms_toggle.setChecked(self.project.visibility["atoms"])
        UC_widgets["atoms_toggle"] = atoms_toggle
        atoms_row.addWidget(atoms_toggle)

        atoms_row.addStretch()

        choose_atoms_button = QPushButton("...")
        choose_atoms_button.setFixedWidth(30)  # ✅ smaller width
        UC_widgets["choose_atoms_button"] = choose_atoms_button
        atoms_row.addWidget(choose_atoms_button)

        UC_layout.addLayout(atoms_row)

        # --- BONDS ROW ---
        bonds_row = QHBoxLayout()

        bonds_toggle = QCheckBox("Display bonds")
        bonds_toggle.setChecked(self.project.visibility["bonds"])
        UC_widgets["bonds_toggle"] = bonds_toggle
        bonds_row.addWidget(bonds_toggle)

        bonds_row.addStretch()

        choose_bonds_button = QPushButton("...")
        choose_bonds_button.setFixedWidth(30)
        UC_widgets["choose_bonds_button"] = choose_bonds_button      
        bonds_row.addWidget(choose_bonds_button)

        UC_layout.addLayout(bonds_row)

        # Add UC layout to UC group box, then add the box to the inner content layout
        UC_group.setLayout(UC_layout)
        self.content_layout.addWidget(UC_group)

        return UC_widgets

    #-----------------------------------------------------
    # Build the isosurface section of the control panel
    #-----------------------------------------------------

    def build_isosurface_panel(self):
        isosurface_group = QGroupBox("Isosurface")
        isosurface_layout = QVBoxLayout()

        isosurface_widgets = {}

        # Isosurface toggle button
        isosurface_toggle = QCheckBox("Show")
        isosurface_toggle.setChecked(self.project.visibility["isosurface"])
        isosurface_widgets["isosurface_toggle"] = isosurface_toggle
        isosurface_smooth = QCheckBox("Smooth")
        isosurface_smooth.setToolTip("Marching cubes of the energy grid instead of the voxel surface")
        isosurface_smooth.setChecked(bool(self.project.plotting_data["isosurface"].get("smooth", False)))
        isosurface_widgets["isosurface_smooth"] = isosurface_smooth
        toggle_row = QHBoxLayout()
        toggle_row.addWidget(isosurface_toggle)
        toggle_row.addWidget(isosurface_smooth)
        toggle_row.addStretch()
        isosurface_layout.addLayout(toggle_row)

        # Isosurface level label + slider (as in the volumetric data section, without ▶)
        N_levels = self.project.metadata["N_levels"]
        label, slider_row, slider, _ = self.create_level_slider(
            1, N_levels, self.project.plotting_data["isosurface"]["level"], "Energy level of the isosurface")
        isosurface_layout.addWidget(label)
        isosurface_layout.addLayout(slider_row)
        isosurface_widgets["isosurface_level_label"] = label
        isosurface_widgets["isosurface_level_slider"] = slider

        # --- COLOR AND OPACITY ROW ---
        row, color_button, opacity_slider = self.create_color_opacity_row(self.project.plotting_data["isosurface"]["color"], self.project.plotting_data["isosurface"]["opacity"])

        isosurface_widgets["color_button"] = color_button
        isosurface_widgets["opacity_slider"] = opacity_slider
        isosurface_layout.addLayout(row)

        # Add isosurface layout to isosurface group box, then add the box to the inner content layout
        isosurface_group.setLayout(isosurface_layout)
        self.content_layout.addWidget(isosurface_group)

        return isosurface_widgets

    #-----------------------------------------------------
    # Build the layer section of the control panel (gui/layers.py)
    #-----------------------------------------------------

    def build_layers_box(self):
        """The layers (inside the Volumetric Data section): one line per layer, Add / Copy below"""

        layers_box = QWidget()
        layers_layout = QVBoxLayout(layers_box)
        layers_layout.setContentsMargins(0, 0, 0, 0)
        layers_layout.setSpacing(3)

        layers_widgets = {"rows": {}}

        # One line per layer: name and energy (click: select), show toggle, x (delete). The selected one is highlighted.
        rows_frame = QFrame()
        rows_frame.setObjectName("layersFrame")                 #style sheets by object name: they do not reach the
        rows_frame.setFrameShape(QFrame.Shape.StyledPanel)      #check boxes and buttons inside (which then keep their look)
        rows_frame.setStyleSheet("QFrame#layersFrame { background-color: #ffffff; }")
        rows_layout = QVBoxLayout(rows_frame)
        rows_layout.setContentsMargins(2, 2, 2, 2)
        rows_layout.setSpacing(1)

        for layer in self.project.layers:
            selected = layer is self.project.selected_layer
            row_widget = QWidget()
            row_widget.setObjectName("layerRow")
            row_widget.setAttribute(Qt.WA_StyledBackground, True)
            row_widget.setStyleSheet("QWidget#layerRow { background-color: %s; border-radius: 3px; }" % ("#cfe2ff" if selected else "#ffffff"))
            row = QHBoxLayout(row_widget)
            row.setContentsMargins(4, 1, 4, 1)

            select_button = QPushButton(layer_text(self.project, layer))
            select_button.setFlat(True)
            select_button.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)     #fits the width of the panel
            select_button.setStyleSheet("QPushButton { text-align: left; border: none; background: transparent; font-weight: %s; }"
                                        % ("bold" if selected else "normal"))
            select_button.setToolTip("Select this layer: the controls below apply to it")
            row.addWidget(select_button, stretch=1)

            show_toggle = QCheckBox("Show")
            show_toggle.setChecked(layer.shown)
            show_toggle.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)     #never squeezed away
            row.addWidget(show_toggle)

            delete_button = QPushButton("×")
            delete_button.setFixedWidth(24)
            delete_button.setToolTip("Delete this layer")
            delete_button.setEnabled(len(self.project.layers) > 1)
            row.addWidget(delete_button)

            rows_layout.addWidget(row_widget)
            layers_widgets["rows"][layer.ID] = {"select": select_button, "show": show_toggle, "delete": delete_button}

        layers_layout.addWidget(rows_frame)

        # Add / copy
        buttons_row = QHBoxLayout()
        add_button = QPushButton("Add")
        add_button.setToolTip("A new layer at the final level, with nothing shown")
        copy_button = QPushButton("Copy")
        copy_button.setToolTip("A new layer: a copy of the selected one")
        buttons_row.addWidget(add_button)
        buttons_row.addWidget(copy_button)
        buttons_row.addStretch()
        layers_widgets["add_button"] = add_button
        layers_widgets["copy_button"] = copy_button
        layers_layout.addLayout(buttons_row)

        self.layers_widgets = layers_widgets
        return layers_box, layers_widgets

    def update_layer_rows(self):
        """Energies of the layers in their lines (after a level change)"""
        for layer in self.project.layers:
            row = getattr(self, "layers_widgets", {}).get("rows", {}).get(layer.ID)
            if row is not None:
                row["select"].setText(layer_text(self.project, layer))
        return None

    #-----------------------------------------------------
    # Build the volumetric data section of the control panel (the selected layer)
    #-----------------------------------------------------

    def build_volumetric_panel(self):

        volumetric_group = QGroupBox("Volumetric Data")
        volumetric_layout = QVBoxLayout()

        volumetric_widgets = {}

        # View mode / merge tree / plot row
        view_row = QHBoxLayout()

        view_mode_dropdown = QComboBox()
        view_mode_dropdown.addItems(list(VIEW_MODES))
        view_mode_dropdown.setCurrentText({mode: text for text, mode in VIEW_MODES.items()}.get(self.project.view_mode, "Volumetric view"))
        volumetric_widgets["view_mode_dropdown"] = view_mode_dropdown
        view_row.addWidget(view_mode_dropdown, stretch=1)

        merge_tree_button = QPushButton("Merge tree")
        merge_tree_button.setFixedWidth(80)
        volumetric_widgets["merge_tree_button"] = merge_tree_button
        view_row.addWidget(merge_tree_button)

        volumetric_layout.addLayout(view_row)

        basin_types_button = QPushButton("Color basins by type...")
        basin_types_button.setToolTip("Basins that are equivalent by symmetry in the same color (palette, then per type)")
        volumetric_widgets["basin_types_button"] = basin_types_button
        volumetric_layout.addWidget(basin_types_button)

        # Layers
        layers_label = QLabel("Layers")
        volumetric_layout.addWidget(layers_label)
        layers_box, layers_widgets = self.build_layers_box()
        volumetric_layout.addWidget(layers_box)
        volumetric_widgets["layers"] = layers_widgets

        # Energy level of the selected layer: label, slider and play (the same as in the isosurface section)
        low, high = self.project.level_range()
        level_label, slider_row, level_slider, play_button = self.create_level_slider(
            low, high, self.project.selected_layer.level,
            "Energy level of the selected layer" if high > low else
            "Only the final level: these results have no records of the energy levels (run EnGOAT again)",
            "Play the flooding of the selected layer from the lowest level up to its level (the objects shown now grow); "
            "■ stops. The control panel is locked while it plays.")
        level_slider.setTracking(False)                         #the level is shown when the slider is released
        level_slider.setEnabled(high > low)
        play_button.setEnabled(high > low)
        volumetric_layout.addWidget(level_label)
        volumetric_layout.addLayout(slider_row)
        volumetric_widgets["level_label"] = level_label
        volumetric_widgets["level_slider"] = level_slider
        volumetric_widgets["play_button"] = play_button

        level_info = QLabel("")
        level_info.setWordWrap(True)
        level_info.setStyleSheet("QLabel { color: #555555; font-weight: normal; }")
        volumetric_layout.addWidget(level_info)
        volumetric_widgets["level_info"] = level_info

        # Tunnel systems and isolated groups at this level (built again when the level changes)
        self.groups_container = QWidget()
        self.groups_layout = QVBoxLayout(self.groups_container)
        self.groups_layout.setContentsMargins(0, 0, 0, 0)
        volumetric_layout.addWidget(self.groups_container)
        volumetric_widgets.update(self.build_group_subpanels())

        volumetric_group.setLayout(volumetric_layout)
        self.content_layout.addWidget(volumetric_group)

        self.update_level_labels(volumetric_widgets)
        return volumetric_widgets

    def build_group_subpanels(self):
        """Subpanels of the tunnel systems and isolated groups of the selected layer (in the groups container)"""

        while self.groups_layout.count():
            item = self.groups_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

        group_widgets = {"tunnel_systems": {}, "isolated_groups": None}
        for ID in self.project.tunnel_systems:
            subpanel, widgets = self.build_group_subpanel("tunnel_systems", ID)
            group_widgets["tunnel_systems"][str(ID)] = widgets
            self.groups_layout.addWidget(subpanel)

        if self.project.isolated_groups:                    #all isolated groups in one entry (the window lists them)
            subpanel, widgets = self.build_isolated_groups_subpanel()
            group_widgets["isolated_groups"] = widgets
            self.groups_layout.addWidget(subpanel)

        if not self.project.tunnel_systems and not self.project.isolated_groups:
            label = QLabel("Nothing flooded at this level.")
            label.setStyleSheet("QLabel { color: #888888; font-style: italic; font-weight: normal; }")
            self.groups_layout.addWidget(label)

        return group_widgets

    def build_isolated_groups_subpanel(self):
        """One entry for all isolated groups: show, color and opacity apply to all of them; ... lists them"""

        IDs = list(self.project.isolated_groups)
        group_group = QGroupBox(f"Isolated groups ({len(IDs)})")
        group_layout = QVBoxLayout()
        group_widgets = {}

        group_row = QHBoxLayout()
        group_toggle = QCheckBox("Show all")
        group_toggle.setChecked(any(self.project.visibility["isolated_groups"][str(ID)] for ID in IDs))
        group_widgets["toggle"] = group_toggle
        group_row.addWidget(group_toggle)
        group_row.addStretch()

        choose_groups_button = QPushButton("...")
        choose_groups_button.setFixedWidth(30)
        choose_groups_button.setToolTip("The isolated groups one by one")
        group_widgets["choose_objects_button"] = choose_groups_button
        group_row.addWidget(choose_groups_button)
        group_layout.addLayout(group_row)

        first = self.project.plotting_data["isolated_groups"][str(IDs[0])]
        row, color_button, opacity_slider = self.create_color_opacity_row(first["color"], first["opacity"])
        group_widgets["color_button"] = color_button
        group_widgets["opacity_slider"] = opacity_slider
        group_layout.addLayout(row)

        group_group.setLayout(group_layout)
        return group_group, group_widgets

    def update_level_labels(self, volumetric_widgets, level=None):
        """Energy and summary of the selected layer's level (level: while the slider is dragged, the level under it)"""

        project = self.project
        shown = project.selected_layer.level
        level = shown if level is None else level
        volumetric_widgets["level_label"].setText(energy_label(project, level))
        if level == shown:
            volumetric_widgets["level_info"].setText(level_summary(project.level_info()))

        return None

    def build_group_subpanel(self, group_type, ID):

        if group_type == "tunnel_systems":
            label = f"Tunnel system {ID}"
        elif group_type == "isolated_groups":
            label = f"Isolated group {ID}"

        group_group = QGroupBox(f"{label}")
        group_layout = QVBoxLayout()

        group_widgets = {}

        group_row = QHBoxLayout()

        # Show group row
        group_toggle = QCheckBox(f"Show")
        group_toggle.setChecked(self.project.visibility[group_type][str(ID)])
        group_widgets["toggle"] = group_toggle
        group_row.addWidget(group_toggle)

        group_row.addStretch()

        choose_objects_button = QPushButton("...")
        choose_objects_button.setFixedWidth(30)
        group_widgets["choose_objects_button"] = choose_objects_button
        group_row.addWidget(choose_objects_button)

        group_layout.addLayout(group_row)

        # Color and opacity row
        row, color_button, opacity_slider = self.create_color_opacity_row(self.project.plotting_data[group_type][str(ID)]["color"], self.project.plotting_data[group_type][str(ID)]["opacity"])
        group_widgets["color_button"] = color_button
        group_widgets["opacity_slider"] = opacity_slider
        group_layout.addLayout(row)

        # --- MEP section ---
        if group_type == "tunnel_systems":
            MEP_row = QHBoxLayout()

            # MEP toggle button
            MEP_toggle = QCheckBox("MEP")
            MEP_toggle.setChecked(self.project.visibility["MEPs"][str(ID)])
            group_widgets["MEP_toggle"] = MEP_toggle
            MEP_row.addWidget(MEP_toggle)

            #MEP_row.addStretch()

            # MEP selection radio buttons
            radio_row = QHBoxLayout()
            radios = {}

            for direction, path in self.project.tunnel_systems[str(ID)]["MEPs"].items():
                direction_radio = QRadioButton(direction)

                if path is None:    #Disable non existing directions
                    direction_radio.setEnabled(False)
                if direction == self.project.plotting_data["tunnel_systems"][str(ID)]["MEP"]:    #Set checked the first direction
                    direction_radio.setChecked(True)
                
                radios[direction] = direction_radio
                radio_row.addWidget(direction_radio)
            
            MEP_row.addLayout(radio_row)

            MEP_row.addStretch()

            # Plot E diagram button
            plot_E_diagram_button = QPushButton("Plot")
            plot_E_diagram_button.setFixedWidth(50)
            group_widgets["plot_E_diagram_button"] = plot_E_diagram_button
            MEP_row.addWidget(plot_E_diagram_button)

            group_layout.addLayout(MEP_row)

            group_widgets["MEP_radio_button"] = radios
            #group_layout.addLayout(radio_row)

        group_group.setLayout(group_layout)

        return group_group, group_widgets
    

    def create_level_slider(self, low, high, value, tooltip, play_tooltip=None):
        """Energy label, slider and ▶ (no play_tooltip: no ▶; the isosurface and volumetric data sections look the same)"""

        label = QLabel(energy_label(self.project, value))

        row = QHBoxLayout()
        slider = QSlider(Qt.Horizontal)
        slider.setMinimum(low)
        slider.setMaximum(high)
        slider.setValue(value)
        slider.setPageStep(1)
        slider.setToolTip(tooltip)
        row.addWidget(slider, stretch=1)

        play_button = None
        if play_tooltip is not None:
            play_button = QPushButton("▶")
            play_button.setFixedWidth(32)
            play_button.setToolTip(play_tooltip)
            row.addWidget(play_button)

        return label, row, slider, play_button

    @staticmethod
    def create_color_opacity_row(color, opacity):

        row = QHBoxLayout()

        row.addWidget(QLabel("Color:"))
        color_button = QPushButton()
        color_button.setFixedSize(30, 20)
        ControlPanel.set_button_color(color_button, color)

        row.addWidget(color_button)

        row.addSpacing(15)

        row.addWidget(QLabel("Opacity:"))

        opacity_slider = QDoubleSpinBox()
        opacity_slider.setRange(0.0, 1.0)
        opacity_slider.setSingleStep(0.1)
        opacity_slider.setValue(opacity)
        
        row.addWidget(opacity_slider)

        row.addStretch()
        return row, color_button, opacity_slider

    set_button_color = staticmethod(widgets.set_button_color)
    choose_color = staticmethod(widgets.choose_color)

def level_summary(EnGOAT_data):
    """One or two lines about the result at an energy level: tunnel systems, isolated groups, volume, barriers"""

    tunnels = EnGOAT_data["tunnel_systems"]
    isolated = EnGOAT_data["isolated_groups"]
    unit_cell = EnGOAT_data["unit_cell"]

    if tunnels:
        dimensions = ", ".join(f"{t['dimensionality']}D" for t in tunnels.values())
        text = f"{len(tunnels)} tunnel system{'s' if len(tunnels) > 1 else ''} ({dimensions})"
    else:
        text = "No tunnel system"
    text += f", {len(isolated)} isolated group{'s' if len(isolated) != 1 else ''}"
    if unit_cell.get("V_UC"):
        text += f"\nAccessible volume {100 * unit_cell['V_acc'] / unit_cell['V_UC']:.1f} %, total {100 * unit_cell['V_tot'] / unit_cell['V_UC']:.1f} %"
    info = EnGOAT_data.get("level")                         #a lower level: its energy and barriers (FES_analysis/levels.py)
    top, barriers = (info["E"], info["barriers"]) if info else (EnGOAT_data["metadata"]["E_cutoff"], EnGOAT_data.get("barriers"))
    if barriers and tunnels:
        barriers = [f"{axis} {units.text(barriers[axis], 1)}" if barriers[axis] < top else f"{axis} –" for axis in "abc"]
        text += f"\nLowest barriers: {', '.join(barriers)} {units.label()}"
    return text


def layer_text(project, layer):
    """Text of a layer's line: name and energy"""
    return f"{layer.name()}:  {units.energy_with_unit(project.level_energy(layer.level), 1)}"


def energy_label(project, level):
    """ "Energy: 54.00 / 240.00 kJ/mol": the energy of a level and of the cutoff (both sliders), in the display unit"""
    return (f"Energy: {units.energy_text(project.level_energy(level))} / "
            f"{units.energy_with_unit(float(project.metadata['E_cutoff']))}")
