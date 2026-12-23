from PySide6.QtWidgets import QWidget, QVBoxLayout
from PySide6.QtCore import Signal

import numpy as np
import json
import copy

from contextlib import contextmanager
from pathlib import Path

from FES_analysis import levels
from FES_analysis.energy_units import ENERGY_CONVERSION
from FES_analysis import data as data_model
from gui.pyvista_view import PyVistaView
from gui import mep
from gui import coloring                #View menu: color scheme, Color MEPs
from gui.layers import Layer, initial_states, inherit_states, VISIBILITY_KEYS, PLOTTING_KEYS, DEFAULT_COLOR
from gui.plotting.helpers import element_color, covalent_radius, create_bond_data


VIEW_FILE = "EnGOAT_view.json"         #State of the visualization (File > Save), next to EnGOAT_data.json


class Project(QWidget):
    selected_basin_changed = Signal()
    atom_visibility_changed = Signal()
    MEP_changed = Signal()              #a MEP was shown / hidden (the tunnel system windows highlight the path)
    data_loaded = Signal(str)           #Emitted after each loading stage ("cube", "levels", "TuTraSt", "kMC"), and when
                                        #the shown energy level ("level"), the selected layer ("layer") or the layers ("layers") change

    def __init__(self):
        super().__init__()

        #Directory where the input files are stored
        self.location = None                                

        #Loading stages that are complete. The data arrives in stages, all at once from EnGOAT_data.json
        #(load_structure) or streamed from a running EnGOAT calculation (see gui/engoat_runner.py)
        self.loaded = set()

        #Running EnGOAT calculation (gui/engoat_runner.py), and its output
        self.run = None
        self.log_text = ""
        self.live_line = ""             #Live progress line shown below the log (kMC random walks)

        #Display energy unit of this tab (gui/units.py): the analysis unit of the calculation (TuTraSt.Analysis_unit,
        #metadata["analysis_unit"]) or the one chosen in View > Energy unit; None: the unit chosen last
        self.energy_unit = None

        #All the information loaded from EnGOAT
        self.metadata = None
        self.unit_cell = None
        self.atoms = None
        self.bonds = None     #created on the fly
        self.basin_data = None
        self.TS_data = None
        self.tunnel_systems = None
        self.isolated_groups = None
        self.kMC_data = None

        self.level_matrix = None
        self.energy_matrix = None       #for smooth isosurfaces (marching cubes); None for old results
        self.basin_matrix = None
        self.TS_matrix = None

        #The final result {"EnGOAT_data", "matrices"} and the results at other energy levels made from it
        #(FES_analysis/levels.py, Project.level_view)
        self.final_data = None
        self.final_int = None           #the final result with integer keys (FES_analysis/levels.py)
        self.level_views = {}           #level -> {"EnGOAT_data", "matrices"}
        self.final_kMC_data = None      #kMC results belong to the final result
        self.level_history = None       #flooded volume at every level (EnGOAT_data["level_history"])

        #Layers of the 3D view (gui/layers.py). The project's data (basin_data, ..., basin_matrix, TS_matrix) and states
        #(visibility, plotting_data of the objects) are those of the active layer: the selected one, or the one
        #being drawn (layer_scope)
        self.layers = []
        self.layer = None
        self.selected_layer = None
        self.playback = None            #while ▶ plays (start_playback)

        #Actor visibility states
        self.visibility = {
        
            # Unit cell
            "UC_outline": True,
            "UC_grid": False,
            "UC_parameters": False,

            # Atoms
            "atoms": True,
            "individual_atoms": None,
            "atom_labels": None,

            # Bonds
            "bonds": True,
            "individual_bonds": None,
            "bond_labels": None,

            # Isosurface
            "isosurface": False,

            # Basins
            "individual_basins": None,
            "basin_labels": None,
            "basin_energies": None,

            # Transition states
            "individual_TS": None,
            "TS_labels": None,
            "TS_energies": None,

            # Tunnel systems
            "tunnel_systems": None,

            # MEPs
            "MEPs": None,

            # Isolated groups
            "isolated_groups": None,
        }


        #Actor plotting states
        self.plotting_data = {
            "atoms": {},
            "isosurface": None,
            "basins": None,
            "TS": None,
            "tunnel_systems": None,
            "isolated_groups": None
        }

        self.invisible_bonds = []   #Some bonds are (partially) outside the supercell - they are not displayed! This list of bond_ID is filled when bond actors are created in PyVistaView

        #View mode
        self.view_mode = "volume"
        self.supercell = np.array([1, 1, 1])

        #Set up viewer
        layout = QVBoxLayout(self)
        self.viewer = PyVistaView(self)
        #self.viewer.set_project(self)
        layout.addWidget(self.viewer)

        #Additional states for the plotting dialog commands
        self.selected_basin = None
        self.select_radius = 4

        self.show_visible_bonds = True  #To show bonds only between visible atoms

    #-----------------------------------------------------
    # lOADING THE STRUCTURE
    #-----------------------------------------------------

    def has(self, stage):
        """True once a loading stage ("cube", "levels", "TuTraSt", "kMC") is complete"""
        return stage in self.loaded

    def load_structure(self, location):
        """Load a finished EnGOAT calculation (EnGOAT_data.json and NumPy_matrices in location)"""

        self.location = location
        
        #Load EnGOAT_data
        filepath = location / "EnGOAT_data.json"
        with open(filepath, "r", encoding="utf-8") as f:
            EnGOAT_data = json.load(f)
        self.energy_unit = EnGOAT_data["metadata"].get("analysis_unit") or self.energy_unit    #(older results: none)

        #Load NumPy matrices
        matrices = {
            "Level": np.load(location / "NumPy_matrices" / "Level_matrix.npy"),
            "Energy": np.load(location / "NumPy_matrices" / "Energy_matrix.npy")
                      if (location / "NumPy_matrices" / "Energy_matrix.npy").exists() else None,
            "Basin": np.load(location / "NumPy_matrices" / "Basin_matrix.npy"),
            "TS": np.load(location / "NumPy_matrices" / "TS_matrix.npy"),
        }

        #The same stages as for a running calculation, one after the other (shown together at the end)
        with self.viewer.frozen():
            self.load_cube_data(EnGOAT_data["atoms"], EnGOAT_data["metadata"])
            self.load_level_data(matrices["Level"], EnGOAT_data["metadata"], matrices["Energy"])
            self.load_TuTraSt_data(EnGOAT_data, matrices)

    #-----------------------------------------------------
    # LOADING STAGES (also called while EnGOAT is running)
    #-----------------------------------------------------

    def same_structure(self, atoms, metadata, tolerance=1e-3):
        """True if atoms (IDs, positions) and unit cell equal those already loaded"""
        if self.atoms is None or self.metadata is None or list(atoms) != list(self.atoms):
            return False
        for ID, atom in atoms.items():
            if np.max(np.abs(np.asarray(atom["center"], dtype=float) - np.asarray(self.atoms[ID]["center"], dtype=float))) > tolerance:
                return False
        cell = lambda m: np.asarray(m["grid_vectors"], dtype=float) * np.asarray(m["grid_shape"], dtype=float)[:, None]
        return (np.max(np.abs(cell(metadata) - cell(self.metadata))) <= tolerance
                and np.max(np.abs(np.asarray(metadata["origin"], dtype=float) - np.asarray(self.metadata["origin"], dtype=float))) <= tolerance)

    def load_cube_data(self, atoms, metadata):
        """Stage 1: atoms and grid (right after reading the cube file).

        Called twice for a CIF file: first with the structure read from the CIF (before the grid is computed),
        then by EnGOAT with the cube file. If the structure is the same, only the grid is updated."""

        if self.has("cube"):
            if self.same_structure(atoms, metadata):
                self.metadata = {**self.metadata, **dict(metadata)}
                self.metadata["grid_vectors"] = np.asarray(self.metadata["grid_vectors"], dtype=float)
                self.viewer.create_cartesian_grid()
                return None
            self.viewer.clear()                     #a different structure: build everything again
            self.loaded.clear()

        self.metadata = dict(metadata)
        self.metadata["grid_vectors"] = np.asarray(self.metadata["grid_vectors"], dtype=float)  #convert vectors to np arrays

        self.atoms = atoms

        atom_types = sorted({atom["type"] for atom in self.atoms.values()})             #store colors and radii of atoms in dictionaries
        self.plotting_data["atoms"]["colors"] = {atom_type: element_color(atom_type) for atom_type in atom_types}
        self.plotting_data["atoms"]["radii"] = {atom_type: covalent_radius(atom_type) for atom_type in atom_types}

        self.bonds = create_bond_data(self.atoms, self.metadata["grid_shape"], self.metadata["grid_vectors"], self.plotting_data["atoms"]["radii"])

        self.Initialize_atom_states()
        self.loaded.add("cube")

        with self.viewer.frozen():                  #Unit cell, atoms and bonds appear together
            self.viewer.create_structure_actors()
            self.viewer.plotter.reset_camera()
            self.viewer.camera_widget.save_initial_camera()
            self.viewer.update_all_actors()

        self.data_loaded.emit("cube")
        return None

    def load_level_data(self, level_matrix, metadata, energy_matrix=None):
        """Stage 2: energy levels (once the energy step is final); the energy matrix for smooth isosurfaces"""

        for key in ("E_step", "E_cutoff", "E_threshold", "N_levels", "E_cutoff_mode"):
            if key in metadata:
                self.metadata[key] = metadata[key]

        self.level_matrix = np.asarray(level_matrix)
        self.energy_matrix = None if energy_matrix is None else np.asarray(energy_matrix)

        self.Initialize_isosurface_state()
        self.loaded.add("levels")

        with self.viewer.frozen():
            self.viewer.create_isosurface_actors()
            self.viewer.update_all_actors()

        self.data_loaded.emit("levels")
        return None

    def load_TuTraSt_data(self, EnGOAT_data, matrices):
        """Stage 3: basins, transition states, tunnel systems and isolated groups (and kMC data, if any).
        The final result; the view starts with one layer at the final level (gui/layers.py)."""

        metadata = dict(EnGOAT_data["metadata"])
        metadata["grid_vectors"] = np.asarray(metadata["grid_vectors"], dtype=float)
        self.metadata.update(metadata)

        if self.has("TuTraSt"):                     #results loaded again: the old layers go
            for layer in list(self.layers):
                with self.layer_scope(layer):
                    self.viewer.remove_TuTraSt_actors()
            self.layers = []

        self.final_data = {"EnGOAT_data": EnGOAT_data,
                           "matrices": {"Basin": np.asarray(matrices["Basin"]), "TS": np.asarray(matrices["TS"]),
                                        "Energy": np.asarray(matrices["Energy"]) if "Energy" in matrices else None}}
        self._basin_types = None                        #basin_types(): computed when first needed
        self.level_history = EnGOAT_data.get("level_history")
        self.level_views = {}
        self.final_int = None
        self.final_kMC_data = EnGOAT_data.get("kMC_data") or None

        self.loaded.add("TuTraSt")

        layer = Layer(1, self.final_level(), self.view_mode)   #one layer at the final level, nothing shown
        layer.view = self.level_view(layer.level)
        initial_states(layer, EnGOAT_data)
        inherit_states(layer, None, layer.view["EnGOAT_data"])
        self.layers = [layer]
        self.activate(layer, sync=False)
        self.selected_layer = layer
        self.update_kMC()

        with self.viewer.frozen():                  #All basins and transition states appear together
            self.viewer.create_isosurface_actors()  #smooth isosurfaces now use the basin/TS labels: rebuilt when shown
            with self.layer_scope(layer):
                self.viewer.create_basin_actors()
                self.viewer.create_TS_actors()
            self.viewer.update_all_actors()

        self.data_loaded.emit("TuTraSt")
        return None

    def load_kMC_data(self, kMC_data):
        """Stage 4: kMC results, one temperature at a time ({T: data}, merged with earlier temperatures).
        They belong to the final result; the Diffusion menu shows them at every level of the selected layer."""

        from FES_analysis.kMC import merge
        self.final_kMC_data = merge(self.final_kMC_data, kMC_data)      #by temperature; one computed again is replaced
        self.update_kMC()

        self.data_loaded.emit("kMC")
        return None

    def update_kMC(self):
        """kMC results: those of the final result, whatever level the selected layer shows (the random walks ran
        on the final result, so they do not change with the level)"""
        self.kMC_data = self.final_kMC_data
        if self.kMC_data:
            self.loaded.add("kMC")
        else:
            self.loaded.discard("kMC")
        return None

    #-----------------------------------------------------
    # ENERGY LEVELS (FES_analysis/levels.py)
    #-----------------------------------------------------

    def levels_available(self):
        """True if the results have the records for the energy levels (EnGOAT of November 2026 or newer)"""
        return (self.final_data is not None and self.energy_matrix is not None
                and levels.available(self.final_data["EnGOAT_data"]))

    def level_range(self):
        """(lowest, highest) energy level that can be shown"""
        if self.levels_available():
            return levels.level_range(self.final_data["EnGOAT_data"])
        return self.final_level(), self.final_level()

    def final_level(self):
        """The level of the final result (the energy cutoff)"""
        if self.final_data is not None and self.final_data["EnGOAT_data"].get("level_history"):
            return int(self.final_data["EnGOAT_data"]["level_history"]["level"][-1])
        return int(self.metadata["N_levels"])

    def level_energy(self, level):
        """Energy (kJ/mol, from the grid minimum) of a level"""
        if level == self.final_level():
            return float(self.metadata["E_cutoff"])
        return float(level * self.metadata["E_step"])

    def level_view(self, level):
        """The result at a level: {"EnGOAT_data", "matrices"} (JSON form, like EnGOAT_data.json). The final
        result at the final level, otherwise made from it (FES_analysis/levels.py) and kept for the next time."""

        if level == self.final_level() or not self.levels_available():
            return self.final_data
        if level not in self.level_views:
            self.make_final_int()
            view_data, view_matrices = levels.level_view(self.final_int, self.final_int_matrices, level)
            view_data["kMC_data"] = None
            self.level_views[level] = {"EnGOAT_data": json.loads(json.dumps(view_data, cls=data_model.NumpyEncoder)),
                                       "matrices": {"Basin": view_matrices["Basin"], "TS": view_matrices["TS"]}}
        return self.level_views[level]

    def make_final_int(self):
        """The final result with integer keys and all its matrices, for FES_analysis/levels.py"""
        if self.final_int is None:
            self.final_int = data_model.restore_types(json.loads(json.dumps(self.final_data["EnGOAT_data"], cls=data_model.NumpyEncoder)))
            self.final_int_matrices = {"Basin": self.final_data["matrices"]["Basin"], "TS": self.final_data["matrices"]["TS"],
                                       "Level": self.level_matrix, "Energy": self.energy_matrix}
        return None

    def level_info(self, layer=None):
        """Data of the level of a layer (default: the selected one): its EnGOAT_data"""
        layer = layer or self.selected_layer
        return layer.view["EnGOAT_data"]

    #-----------------------------------------------------
    # LAYERS (gui/layers.py)
    #-----------------------------------------------------

    def activate(self, layer, sync=True):
        """Make a layer the one the project's data and states refer to (drawing, control panel).
        sync: first store the states of the active layer in it (the project's dictionaries may have been replaced)."""

        if sync and self.layer is not None:
            for key in VISIBILITY_KEYS:
                self.layer.visibility[key] = self.visibility[key]
            for key in PLOTTING_KEYS:
                self.layer.plotting_data[key] = self.plotting_data[key]

        self.layer = layer
        self.view_mode = layer.view_mode
        for key in VISIBILITY_KEYS:
            self.visibility[key] = layer.visibility[key]
        for key in PLOTTING_KEYS:
            self.plotting_data[key] = layer.plotting_data[key]

        EnGOAT_data = layer.view["EnGOAT_data"]
        self.unit_cell = EnGOAT_data["unit_cell"]
        self.basin_data = EnGOAT_data["basin_data"]
        self.TS_data = EnGOAT_data["TS_data"]
        self.tunnel_systems = EnGOAT_data["tunnel_systems"]
        self.isolated_groups = EnGOAT_data["isolated_groups"]
        self.basin_matrix = np.asarray(layer.view["matrices"]["Basin"])
        self.TS_matrix = np.asarray(layer.view["matrices"]["TS"])

        self.viewer.use_layer(layer)
        return None

    @contextmanager
    def layer_scope(self, layer):
        """Work on another layer for a moment (drawing all layers); the selected one is active again afterwards"""
        previous = self.layer
        self.activate(layer)
        try:
            yield layer
        finally:
            if previous is not None and previous is not layer and previous in self.layers:
                self.activate(previous)

    def select_layer(self, layer):
        """The layer shown in the control panel; edits apply to it"""
        if layer is self.selected_layer:
            return None
        self.activate(layer)
        self.selected_layer = layer
        self.update_kMC()

        self.data_loaded.emit("layer")
        return None

    def set_layer_level(self, level, layer=None, signal=True):
        """Show another energy level in a layer (default: the selected one): the result at that level, with the
        states of the objects inherited (gui/layers.py). signal=False: no data_loaded (playback)."""

        layer = layer or self.selected_layer
        low, high = self.level_range()
        level = int(min(max(level, low), high))
        if level == layer.level:
            return None

        with self.viewer.frozen():
            self.activate(self.layer)                   #store the states of the active layer
            mep.hide_all(layer.visibility, layer.plotting_data)  #the MEPs belong to a level: hidden first
            old_view = layer.view["EnGOAT_data"]
            with self.layer_scope(layer):
                self.viewer.remove_TuTraSt_actors()
            layer.level = level
            layer.view = self.level_view(level)
            inherit_states(layer, old_view, layer.view["EnGOAT_data"])
            self.activate(layer, sync=False)
            with self.layer_scope(layer):
                self.viewer.create_basin_actors()
                self.viewer.create_TS_actors()
            self.activate(self.selected_layer, sync=False)
            self.update_kMC()
            self.viewer.update_all_actors()

        if signal:
            self.data_loaded.emit("level")
        return None

    def add_layer(self, copy_selected=False, ID=None):
        """A new layer: a copy of the selected one, or one at the final level with nothing shown"""

        self.activate(self.layer)                       #store the states of the active layer
        if ID is None or ID in [layer.ID for layer in self.layers]:
            ID = max(layer.ID for layer in self.layers) + 1
        if copy_selected:
            layer = self.selected_layer.copy(ID)
        else:
            layer = Layer(ID, self.final_level(), self.selected_layer.view_mode)
            layer.view = self.level_view(layer.level)
            initial_states(layer, self.final_data["EnGOAT_data"])
            inherit_states(layer, None, layer.view["EnGOAT_data"])
        self.layers.append(layer)

        with self.viewer.frozen():
            with self.layer_scope(layer):
                self.viewer.create_basin_actors()
                self.viewer.create_TS_actors()
            self.activate(layer, sync=False)
            self.selected_layer = layer
            self.update_kMC()
            self.viewer.update_all_actors()

        self.data_loaded.emit("layers")
        return layer

    def delete_layer(self, layer):
        """Remove a layer (the last one stays)"""
        if len(self.layers) <= 1:
            return None

        with self.viewer.frozen():
            with self.layer_scope(layer):
                self.viewer.remove_TuTraSt_actors()
            index = self.layers.index(layer)
            self.layers.remove(layer)
            self.viewer.forget_layer(layer)
            if layer is self.selected_layer or self.layer is layer:
                self.selected_layer = self.layers[min(index, len(self.layers) - 1)]
                self.activate(self.selected_layer, sync=False)
            self.update_kMC()
            self.viewer.update_all_actors()

        self.data_loaded.emit("layers")
        return None

    def set_layer_shown(self, layer, shown):
        layer.shown = bool(shown)
        self.viewer.update_all_actors()
        return None

    #-----------------------------------------------------
    # PLAYBACK (▶ and the TuTraSt GIF): the flooding of the selected layer
    #-----------------------------------------------------

    def start_playback(self, levels, progress=None):
        """Prepare the playback: the basins and transition states of the selected layer that are visible now, in the
        colors and opacities shown now (MEP colors included), at the given levels (gui/pyvista_view.py build_playback).
        The selected layer is hidden meanwhile; the other layers stay as they are. Returns False if cancelled."""

        self.activate(self.layer)                       #store the states of the active layer
        source = self.selected_layer
        overlay = self.MEP_overlay()
        styles = {}                                     #(color, opacity) -> objects drawn in it
        for kind in ("basins", "TS"):
            for ID in self.plotting_data[kind]:
                color, opacity, visible = self.display_style(kind, ID, overlay)
                if visible:
                    key = (tuple(round(float(x), 4) for x in color), round(float(opacity), 4))
                    styles.setdefault(key, {"basins": [], "TS": []})[kind].append(int(ID))

        if not self.viewer.build_playback(levels, styles, progress):
            return False
        self.playback = {"source": source, "source_shown": source.shown}
        source.shown = False
        self.viewer.update_all_actors()
        return True

    def playback_frame(self, index):
        self.viewer.show_playback_frame(index)
        return None

    def stop_playback(self):
        """Remove the playback; the selected layer is shown again exactly as before"""

        playback = getattr(self, "playback", None)
        if playback is None:
            return None
        self.viewer.clear_playback()
        playback["source"].shown = playback["source_shown"]
        self.viewer.update_all_actors()
        self.playback = None
        return None

    #-----------------------------------------------------
    # MEPs: shown on top of the states of the basins and transition states
    #-----------------------------------------------------

    def MEP_overlay(self):
        """How the objects off the shown MEPs of the active layer are drawn (gui/mep.py overlay)"""
        return mep.overlay(self.visibility, self.plotting_data, self.tunnel_systems, basin_types=self.basin_type_numbers,
                           mode=coloring.MEP_mode(), scheme=coloring.scheme())

    def MEP_paths(self):
        """{tunnel ID: (direction, basin IDs, TS IDs)} of the MEPs shown in the active layer"""
        return mep.shown_paths(self.visibility, self.plotting_data, self.tunnel_systems)

    def display_style(self, kind, ID, overlay=None):
        """(color, opacity, visible) of a basin ("basins") or transition state ("TS") as drawn: its own state, or the
        MEP overlay (objects off a shown MEP). overlay: MEP_overlay() (computed once per drawing)"""
        style = self.plotting_data[kind][str(ID)]
        visible = self.visibility["individual_basins" if kind == "basins" else "individual_TS"][str(ID)]
        if overlay and (kind, str(ID)) in overlay:
            color, opacity, shown = overlay[(kind, str(ID))]
            return (color or style["color"], style["opacity"] if opacity is None else opacity,
                    visible if shown is None else shown)
        return style["color"], style["opacity"], visible

    def basin_types(self):
        """Basin types of the final result (FES_analysis/basin_types.py: basins equivalent by symmetry), computed once:
        ([{"ID", "basins": [basin IDs as str], "E_min", "V"}], space group symbol or None)"""
        if getattr(self, "_basin_types", None) is None:
            from FES_analysis.basin_types import basin_types
            EnGOAT_data = self.final_data["EnGOAT_data"]
            matrices = self.final_data["matrices"]
            Energy = matrices["Energy"] if matrices.get("Energy") is not None else self.energy_matrix
            types, symbol = basin_types(EnGOAT_data.get("atoms") or self.atoms, self.metadata, Energy, matrices["Basin"],
                                        EnGOAT_data["basin_data"])
            for basin_type in types:
                basin_type["basins"] = [str(ID) for ID in basin_type["basins"]]
            self._basin_types = (types, symbol)
        return self._basin_types

    def basin_type_numbers(self):
        """{basin ID: type number (0, 1, ... in the order of basin_types())} for Color by symmetry of the MEPs, or None
        if no symmetry was found (or it could not be determined)"""
        try:
            types, symbol = self.basin_types()
        except Exception:
            return None
        if not symbol:
            return None
        return {ID: n for n, basin_type in enumerate(types) for ID in basin_type["basins"]}

    def basin_type_colors(self):
        """The colors chosen in Color basins by type, so that the window shows them again when it is reopened (and
        after File > Save / File > Open results): {"n_types": number of types, "colors": {type ID: (r, g, b)} of the
        types whose color was chosen (the others take the color scheme), "TS_on": bool, "TS_color": (r, g, b)}"""
        choices = getattr(self, "_basin_type_colors", None) or {}
        return {"n_types": choices.get("n_types"), "colors": dict(choices.get("colors", {})),
                "TS_on": bool(choices.get("TS_on", True)), "TS_color": choices.get("TS_color")}

    def set_basin_type_colors(self, choices):
        self._basin_type_colors = {"n_types": choices.get("n_types"),
                                   "colors": {str(ID): [float(x) for x in color] for ID, color in choices.get("colors", {}).items()},
                                   "TS_on": bool(choices.get("TS_on", True)),
                                   "TS_color": [float(x) for x in choices["TS_color"]] if choices.get("TS_color") else None}
        return None

    def apply_basin_types(self, entries, TS_color=None):
        """Color basins by type (Plot of the dialog): every basin of a type gets its color and opacity (set by the
        user: kept at every level) and its visibility, in the selected layer; TS_color (if given): the color of all
        transition states.
        entries: [{"basins": [IDs], "color", "opacity", "shown", "scheme_color": (n, number of types) or None}]
        A basin in the n-th color of the scheme ("scheme_color") changes color with the scheme (replace_scheme_colors)."""
        for entry in entries:
            for ID in entry["basins"]:
                style = {**self.plotting_data["basins"][ID], "color": tuple(entry["color"]),
                         "opacity": float(entry["opacity"]), "custom": True}
                style.pop("scheme_color", None)
                if entry.get("scheme_color"):
                    style["scheme_color"] = list(entry["scheme_color"])
                self.plotting_data["basins"][ID] = style
                self.visibility["individual_basins"][ID] = bool(entry["shown"])
        if TS_color is not None:
            for ID, style in self.plotting_data["TS"].items():
                self.plotting_data["TS"][ID] = {**style, "color": tuple(TS_color), "custom": True}
        self.viewer.update_all_actors()
        return None

    def reset_group_colors(self):
        """Basins and transition states back to the color of their tunnel system / isolated group at the level of the
        selected layer (objects of no group: the default color); opacities and visibility stay"""
        group_of = {}
        for group_type in ("tunnel_systems", "isolated_groups"):
            for ID, group in getattr(self, group_type).items():
                color = self.plotting_data[group_type][str(ID)]["color"]
                for kind, key in (("basins", "basin_list"), ("TS", "TS_list")):
                    for object_ID in group[key]:
                        group_of[(kind, str(object_ID))] = color
        for kind in ("basins", "TS"):
            for ID, style in self.plotting_data[kind].items():
                style = {key: value for key, value in style.items() if key != "scheme_color"}
                self.plotting_data[kind][ID] = {**style, "color": tuple(group_of.get((kind, ID), coloring.default_color())),
                                                "custom": False}
        self.viewer.update_all_actors()
        return None

    def replace_scheme_colors(self, old, new):
        """View > Color scheme, at once in the 3D view: in every layer, the basins, transition states, tunnel
        systems and isolated groups that still have the default color (old, or DEFAULT_COLOR of earlier versions) get
        the new one (new), and the basins colored by type (Color basins by type) the colors of the new scheme;
        colors that were chosen stay. The MEPs are drawn in the new scheme as well (MEP_overlay)."""
        def is_default(color):
            return any(max(abs(float(a) - float(b)) for a, b in zip(color, default)) < 1e-3 for default in (old, DEFAULT_COLOR))

        if self.layer is not None:
            self.activate(self.layer)                                   #the states of the active layer stored in it

        for layer in self.layers:
            for key in PLOTTING_KEYS:
                for style in layer.plotting_data[key].values():
                    if style.get("scheme_color"):                       #the n-th of N colors of the scheme
                        n, N = (int(x) for x in style["scheme_color"])
                        style["color"] = tuple(coloring.colors(N)[n])
                    elif not style.get("custom") and is_default(style["color"]):
                        style["color"] = tuple(new)
        if self.has("TuTraSt"):
            self.viewer.update_all_actors()
        return None

    def MEP_plotting_data(self, ID):
        """Colors of the basins and transition states as drawn (with the MEP of tunnel system ID shown): for the
        energy diagram"""
        overlay = self.MEP_overlay() if self.visibility["MEPs"].get(str(ID)) else {}
        drawn = {}
        for kind in ("basins", "TS"):
            drawn[kind] = {}
            for object_ID, style in self.plotting_data[kind].items():
                color, opacity, _ = self.display_style(kind, object_ID, overlay)
                drawn[kind][object_ID] = {**style, "color": color, "opacity": opacity}
        return drawn

    def set_MEP_shown(self, ID, state):
        """Show / hide the MEP of a tunnel system (gui/mep.py)"""
        if state:
            mep.show(self.visibility, self.plotting_data, ID, self.tunnel_systems[str(ID)])
        else:
            mep.hide(self.visibility, self.plotting_data, ID)
        self.viewer.update_all_actors()
        self.MEP_changed.emit()
        return None

    def Initialize_isosurface_state(self):
        """The isosurface (one for the whole view, independent of the layers)"""

        if self.plotting_data["isosurface"] is None:        #Keep the user's settings when the levels are reloaded
            self.plotting_data["isosurface"] = {"level": 1, "opacity": 0.5, "color": (0.529, 0.808, 0.922), "smooth": False}
        self.plotting_data["isosurface"].setdefault("smooth", False)
        self.plotting_data["isosurface"]["level"] = min(self.plotting_data["isosurface"]["level"], self.metadata["N_levels"])

        return None

    def Initialize_atom_states(self):

        #Initialize missing Actor visibilities
        self.visibility["individual_atoms"] = {
            atom_ID: True
            for atom_ID in self.atoms
        }

        self.visibility["atom_labels"] = {
            atom_ID: False
            for atom_ID in self.atoms
        }

        self.visibility["individual_bonds"] = {
            bond_ID: True
            for bond_ID in self.bonds
        }

        self.visibility["bond_labels"] = {
            bond_ID: False
            for bond_ID in self.bonds
        }

        return None

    #-----------------------------------------------------
    # VISIBILITY CONTROL FUNCTIONS
    #-----------------------------------------------------

    def set_visibility(self, attribute, state):             #For attributes containing complex states (dictionary), the input state has to be complex too
        self.visibility[attribute] = state
        if attribute == "individual_atoms":
            self.update_bonds_from_atom_visibility()
            self.atom_visibility_changed.emit()

        self.viewer.update_all_actors()
        return None
    
    def set_group_visibility(self, group_type, ID, state):  #group type = 'tunnel_systems' / 'isolated_groups' / 'MEPs'
        self.visibility[group_type][str(ID)] = state

        basin_list = []
        TS_list = []
        if group_type == "tunnel_systems":
            basin_list = self.tunnel_systems[str(ID)]["basin_list"]
            TS_list = self.tunnel_systems[str(ID)]["TS_list"]
        elif group_type == "isolated_groups":
            basin_list = self.isolated_groups[str(ID)]["basin_list"]
            TS_list = self.isolated_groups[str(ID)]["TS_list"]
        elif group_type == "MEPs":                              #the path is switched on / off (gui/mep.py)
            return self.set_MEP_shown(ID, state)

        for B_ID in basin_list:
            self.visibility["individual_basins"][str(B_ID)] = state
        for TS_ID in TS_list:
            self.visibility["individual_TS"][str(TS_ID)] = state

        self.viewer.update_all_actors()
        return None

    #-----------------------------------------------------
    # PLOTTING STATE CONTROL FUNCTIONS
    #-----------------------------------------------------

    def set_view_mode(self, mode):
        """Volumetric / smooth / graph view of the selected layer (every layer has its own)"""
        self.view_mode = mode
        if self.layer is not None:
            self.layer.view_mode = mode

        self.viewer.update_all_actors()
        return None
    
    def set_plotting_data(self, attribute, data):
        self.plotting_data[attribute] = data

        self.viewer.update_all_actors()
        return None

    def set_group_style(self, group_type, ID, attribute, value):
        """Color, opacity or MEP direction of a tunnel system / isolated group. Color and opacity apply to all its
        basins and transition states (they keep them at every level); a new MEP direction while the MEP is shown:
        the old path is hidden and the new one shown (nothing changes while the MEP is not shown)."""
        group_style = self.plotting_data[group_type][str(ID)]
        if attribute == "MEP" and self.visibility["MEPs"].get(str(ID)):
            mep.hide(self.visibility, self.plotting_data, ID)
            group_style[attribute] = value
            return self.set_MEP_shown(ID, True)
        group_style[attribute] = value

        if attribute in ("color", "opacity"):
            group = (self.tunnel_systems if group_type == "tunnel_systems" else self.isolated_groups)[str(ID)]
            for kind, IDs in (("basins", group["basin_list"]), ("TS", group["TS_list"])):
                for object_ID in IDs:
                    self.plotting_data[kind][str(object_ID)][attribute] = value

        if attribute == "MEP" and not self.visibility["MEPs"].get(str(ID)):
            return None
        self.viewer.update_all_actors()
        return None

    def set_all_isolated_groups(self, attribute, value):
        """Show/hide ("visible"), color or opacity of all isolated groups at once (their single entry in the panel)"""
        with self.viewer.frozen():
            for ID in self.isolated_groups:
                if attribute == "visible":
                    self.set_group_visibility("isolated_groups", ID, value)
                else:
                    self.set_group_style("isolated_groups", ID, attribute, value)
        return None

    #-----------------------------------------------------
    # VIEW STATE (File > Save, reopened with File > Open results)
    #-----------------------------------------------------

    def get_view_state(self):
        """Everything that defines what is shown: visibilities, colors/opacities, the layers (level and states),
        view mode, supercell, bond options and the camera"""
        if self.layer is not None:
            self.activate(self.layer)                       #store the states of the active layer
        structure_keys = [key for key in self.visibility if key not in VISIBILITY_KEYS]
        return {
            "version": 2,
            "energy_unit": self.energy_unit,
            "visibility": copy.deepcopy({key: self.visibility[key] for key in structure_keys}),
            "plotting_data": {"atoms": copy.deepcopy(self.plotting_data["atoms"]),
                              "isosurface": copy.deepcopy(self.plotting_data["isosurface"])},
            "layers": [layer.to_json() for layer in self.layers],
            "selected_layer": self.layers.index(self.selected_layer) if self.selected_layer in self.layers else 0,
            "view_mode": self.view_mode,
            "supercell": [int(x) for x in self.supercell],
            "show_visible_bonds": self.show_visible_bonds,
            "select_radius": self.select_radius,
            "camera": self.viewer.get_camera_state(),
            "basin_type_colors": self.basin_type_colors(),
        }

    def save_view_state(self, folder=None):
        """Write EnGOAT_view.json (default: the folder of the results)"""
        folder = folder or self.location
        with open(Path(folder) / VIEW_FILE, "w", encoding="utf-8") as f:
            json.dump(self.get_view_state(), f, indent=4)
        return Path(folder) / VIEW_FILE

    def apply_view_state(self, state):
        """Restore a saved view state (entries that do not match the loaded data are ignored)"""

        def merge(target, saved):
            for key, value in saved.items():
                if key not in target:
                    continue
                if isinstance(target[key], dict) and isinstance(value, dict):
                    merge(target[key], value)
                elif isinstance(value, list) and len(value) in (3, 4) and all(isinstance(x, (int, float)) for x in value):
                    target[key] = tuple(value)                  #colors are tuples
                else:
                    target[key] = value

        if state.get("energy_unit") in ENERGY_CONVERSION:      #the display unit of the tab when the view was saved
            self.energy_unit = state["energy_unit"]
        merge(self.visibility, state.get("visibility", {}))    #version 1 (one layer): also the basins, TS and groups
        merge(self.plotting_data, state.get("plotting_data", {}))

        if state.get("layers") and self.has("TuTraSt"):         #version 2: the layers, each at its level with its states
            while len(self.layers) > 1:
                self.delete_layer(self.layers[-1])
            for index, saved in enumerate(state["layers"]):
                layer = self.layers[0] if index == 0 else self.add_layer(ID=int(saved["ID"]))
                self.select_layer(layer)
                self.set_layer_level(int(saved["level"]), layer)
                layer.shown = bool(saved.get("shown", True))
                self.set_view_mode(saved.get("view_mode", state.get("view_mode", "volume")))
                merge(self.visibility, saved.get("visibility", {}))
                merge(self.plotting_data, saved.get("plotting_data", {}))
            self.select_layer(self.layers[min(int(state.get("selected_layer", 0)), len(self.layers) - 1)])
        elif "view_mode" in state:                              #version 1: the view mode of the first layer
            self.set_view_mode(state["view_mode"])
        if state.get("basin_type_colors"):                      #the colors chosen in Color basins by type
            self.set_basin_type_colors(state["basin_type_colors"])
        self.show_visible_bonds = state.get("show_visible_bonds", self.show_visible_bonds)
        self.select_radius = state.get("select_radius", self.select_radius)

        supercell = np.array(state.get("supercell", self.supercell), dtype=int)
        with self.viewer.frozen():
            if not np.array_equal(supercell, self.supercell):
                self.create_supercell(supercell)
            else:
                self.viewer.update_all_actors()
            if "camera" in state:
                self.viewer.set_camera_state(state["camera"])

        return None

    def load_view_state(self, folder=None):
        """Apply EnGOAT_view.json from folder (default: the folder of the results), if there is one"""
        path = Path(folder or self.location) / VIEW_FILE
        if not path.exists():
            return False
        with open(path, "r", encoding="utf-8") as f:
            self.apply_view_state(json.load(f))
        return True

    def shutdown(self):
        """Stop a running calculation and release the render window (called when the tab is closed)"""

        if self.run is not None:
            self.run.stop(wait=True)
            self.run = None

        self.viewer.plotter.close()

        return None

    def create_supercell(self, supercell):
        self.supercell = np.array(supercell)

        with self.viewer.frozen():
            self.viewer.clear()
            self.viewer.create_all_actors()
            self.viewer.update_all_actors()

        return None

    #For the clicking update
    def set_selected_basin(self, basin_id):
        self.selected_basin = basin_id
        self.selected_basin_changed.emit()


    # Trigger function to change bond visibility to show only bonds between visible atoms and change the state
    def set_show_visible_bonds(self, state):
        self.show_visible_bonds = bool(state)

        if self.show_visible_bonds:
            self.update_bonds_from_atom_visibility()

    # Change bond visibility to show only bonds between visible atoms
    def update_bonds_from_atom_visibility(self):
        if not self.show_visible_bonds:
            return

        atom_visibility = self.visibility["individual_atoms"]
        bond_visibility = self.visibility["individual_bonds"].copy()

        for bond_id, bond in self.bonds.items():
            atom1, atom2 = bond["atoms"]

            bond_visibility[bond_id] = (
                bool(atom_visibility[atom1])
                and bool(atom_visibility[atom2])
            )

        self.set_visibility(
            "individual_bonds",
            bond_visibility
        )