from PySide6.QtWidgets import QWidget, QVBoxLayout, QTextEdit, QHBoxLayout, QPushButton, QButtonGroup, QDoubleSpinBox, QLabel, QGridLayout, QComboBox, QAbstractSpinBox
from PySide6.QtCore import Qt
from PySide6.QtGui import QFontDatabase
from pyvistaqt import QtInteractor

import numpy as np
import pyvista as pv
from gui.plotting.helpers import pbc_images
from gui.plotting.helpers import get_pbc_ts_geometry, voxel_surface
from gui.plotting.helpers import all_bonds_inside_UC
from gui.plotting.helpers import cartesian_to_fractional
from gui import smooth_view
from gui import units                   #display energy unit (View > Energy unit)
from gui import render_quality          #View > Rendering quality
from gui.smooth_view import volume_area

from contextlib import contextmanager

#Clicking
from enum import Enum
from dataclasses import dataclass

class ClickMode(Enum):
    SELECT = 0
    DISTANCE = 1
    ANGLE = 2

@dataclass
class PickedObject:
    kind: str
    ID: str
    center: np.ndarray
    copies: list[np.ndarray]


class DeferredLabel:
    """Stand-in for a point-label actor (atom, bond, basin and TS labels and energies) that is only
    built the first time it is shown. Most labels are never switched on, and building them all when a
    structure is loaded was a large part of the loading time. It behaves like the actor it replaces
    (SetVisibility / SetPickable), so the code that uses the labels does not change."""

    def __init__(self, plotter, *args, **kwargs):
        self.plotter = plotter
        self.args = args
        self.kwargs = kwargs
        self.actor = None

    def build(self):
        if self.actor is None:
            try:
                self.actor = self.plotter.add_point_labels(*self.args, **self.kwargs)
            except TypeError:                   #older pyvista: no label justification (the text is centered)
                kwargs = {key: value for key, value in self.kwargs.items() if not key.startswith("justification")}
                self.actor = self.plotter.add_point_labels(*self.args, **kwargs)
            self.actor.SetPickable(False)
        return self.actor

    def SetVisibility(self, visible):
        if visible:
            self.build().SetVisibility(True)
        elif self.actor is not None:
            self.actor.SetVisibility(False)

    def SetPickable(self, pickable):
        pass                                # labels are never pickable

    def remove(self):
        if self.actor is not None:
            self.plotter.remove_actor(self.actor)
            self.actor = None

    def set_labels(self, labels):
        """Other label texts (another energy unit): a built actor is built again (and kept visible if it was)"""
        self.args = (self.args[0], list(labels)) + tuple(self.args[2:])
        if self.actor is not None:
            visible = bool(self.actor.GetVisibility())
            self.remove()
            if visible:
                self.build().SetVisibility(True)


def energy_label_text(E):
    """Energy label of a basin or TS in the 3D view, in the display unit: "E=13.17 kJ/mol" """
    return f"E={units.energy_with_unit(E)}"


class PyVistaView(QWidget):

    def __init__(self, project):
        super().__init__()

        #Set the correspomding project that contains data and states
        self.project = project 

        #Plotting widget
        layout = QVBoxLayout(self)
        self.plotter = QtInteractor(self)

        #camera widget
        self.camera_widget = CameraWidget(self.plotter, parent=self.plotter)
        self.camera_widget.move(10, 10)
        self.camera_widget.raise_()


        self.plotter.setFocusPolicy(Qt.StrongFocus) #?
        self.plotter.setFocus() #?

        try:
            self.multi_samples = int(self.plotter.ren_win.GetMultiSamples())    #restored in the high-quality mode
        except Exception:
            self.multi_samples = 0
        render_quality.apply(self.plotter, self.multi_samples)      #depth peeling, anti-aliasing (View menu)

        self.plotter.show_axes()
        layout.addWidget(self.plotter, stretch=1)

        self.plotter.enable_mesh_picking(
            callback=self.mouse_clicked,
            use_actor=True,
            show=False,
            show_message=False
        )

        #Info box widget and clicking buttons
        self.info_box = QTextEdit()
        self.info_box.setReadOnly(True)
        self.info_box.setPlaceholderText("EnGOAT")
        self.info_box.clear()
        self.info_box.setStyleSheet("""
            QTextEdit {
                background-color: #f8f8f8;
                border: 1px solid #aaa;
                padding: 8px;
            }
        """)
        # The system's monospace font (Consolas on Windows, Menlo on macOS, DejaVu Sans Mono etc. on Linux)
        info_font = QFontDatabase.systemFont(QFontDatabase.FixedFont)
        info_font.setPointSize(9)
        self.info_box.setFont(info_font)
        self.info_box.setFixedHeight(100) 

        self.select_button = QPushButton("•")
        self.distance_button = QPushButton("↔")
        self.angle_button = QPushButton("∠")
        #self.angle_button = QPushButton("∡")

        for button in (self.select_button,
               self.distance_button,
               self.angle_button):
            button.setCheckable(True)
            button.setStyleSheet("""
                QPushButton {
                    font-size: 15pt;
                    font-weight: bold;
                }
            """)

        self.tool_group = QButtonGroup(self)
        self.tool_group.setExclusive(True)
        for button in (
            self.select_button,
            self.distance_button,
            self.angle_button,
        ):
            self.tool_group.addButton(button)

        self.select_button.setChecked(True)

        bottom = QWidget()
        bottom_layout = QHBoxLayout(bottom)
        bottom_layout.setContentsMargins(0, 0, 0, 0)

        bottom_layout.addWidget(self.info_box, stretch=1)

        # Button container
        button_widget = QWidget()
        button_widget.setFixedHeight(self.info_box.height())

        buttons = QVBoxLayout(button_widget)
        buttons.setContentsMargins(0, 0, 0, 0)
        buttons.setSpacing(5)  # small gap between buttons

        button_size = 30

        for button in (
            self.select_button,
            self.distance_button,
            self.angle_button,
        ):
            button.setFixedSize(button_size, button_size)

        buttons.addWidget(self.select_button)
        buttons.addWidget(self.distance_button)
        buttons.addWidget(self.angle_button)

        bottom_layout.addWidget(button_widget)

        layout.addWidget(bottom)

        self.select_button.clicked.connect(
            lambda: self.set_click_mode(ClickMode.SELECT)
        )

        self.distance_button.clicked.connect(
            lambda: self.set_click_mode(ClickMode.DISTANCE)
        )

        self.angle_button.clicked.connect(
            lambda: self.set_click_mode(ClickMode.ANGLE)
        )

        #Actor storage
        self.smooth_built = False   # smooth view actors (basins, TS) are built the first time the smooth view is shown

        self.actors = {

            "UC": {"outline": [], "UC_grid": [], "parameters": []},

            "atoms": {"volume": {}, "outline": {}, "labels": {}},

            "bonds": {"volume": {}, "labels": {}},

            "isosurface": {},

            "basins": {"volume": {}, "graph": {}, "smooth": {}, "labels": {}, "energies": {}},

            "TS": {"volume": {}, "graph": {}, "smooth": {}, "labels": {}, "energies": {}},
        }

        #PBC atom and basin positions (for clicking mostly)
        self.PBC_atom_pos = {}
        self.PBC_basin_pos = {}
        self.atom_glyphs = {}           #atom spheres per atom (their outlines are created when needed)

        #Actors of each layer (gui/layers.py): basins, TS. self.actors holds those of the active layer
        #(use_layer); the unit cell, atoms, bonds and the isosurface are shared
        self.layer_actors = {}
        self.active_layer_ID = None
        self.playback_frames = []       #actors of every frame of the playback (build_playback)

        # Clicking
        self.actor_metadata = {}    # store ALL clickable actors as keys and {"kind": "atom", "ID": "Li1"} as values
        self.click_mode = ClickMode.SELECT
        self.selected_objects = []
        self.click_actors = []

        # True while the actors of a loading stage are created (see frozen())
        self._frozen = False

    #-----------------------------------------------------
    # MASTER FUNCTIONS
    #-----------------------------------------------------

    @contextmanager
    def frozen(self):
        """No rendering while the actors of one loading stage are created:
            with self.viewer.frozen():
                ...create actors...
        Everything created inside appears at once, with a single render at the end.
        (Every add_mesh / add_point_labels call renders the scene by default, which also makes loading slow.)"""

        if self._frozen:                            # nested: the outermost block renders
            yield
            return

        self._frozen = True
        previous = getattr(self.plotter, "suppress_rendering", None)
        if previous is not None:
            self.plotter.suppress_rendering = True
        try:
            yield
        finally:
            if previous is not None:
                self.plotter.suppress_rendering = previous
            self._frozen = False
            self.plotter.render()

    # Reset button function
    def clear(self):

        def remove_actors(obj):

            if isinstance(obj, dict):
                for value in obj.values():
                    remove_actors(value)

            elif isinstance(obj, (list, tuple)):
                for value in obj:
                    remove_actors(value)

            elif isinstance(obj, DeferredLabel):
                obj.remove()

            elif obj is not None:
                self.plotter.remove_actor(obj)

        self.clear_playback()
        remove_actors(self.actors)
        for layer_ID, stored in self.layer_actors.items():
            if layer_ID != self.active_layer_ID:
                remove_actors({key: stored[key] for key in ("basins", "TS")})
        self.layer_actors = {}
        self.active_layer_ID = None
        self.clear_click_state()
        self.actor_metadata = {}    # removed actors must not stay referenced (memory) or clickable
        self.smooth_built = False   # smooth view actors are built again when next shown
        self.PBC_atom_pos = {}
        self.PBC_basin_pos = {}
        self.atom_glyphs = {}

        render_quality.apply(self.plotter, self.multi_samples)
        self.actors = {

            "UC": {"outline": [], "UC_grid": [], "parameters": []},

            "atoms": {"volume": {}, "outline": {}, "labels": {}},

            "bonds": {"volume": {}, "labels": {}},

            "isosurface": {},

            "basins": {"volume": {}, "graph": {}, "smooth": {}, "labels": {}, "energies": {}},

            "TS": {"volume": {}, "graph": {}, "smooth": {}, "labels": {}, "energies": {}},
        }
        self.plotter.show_axes()
        self.plotter.reset_camera()

    # The data of a project arrives in stages (cube file -> energy levels -> TuTraSt -> kMC), either all
    # at once from EnGOAT_data.json or streamed from a running EnGOAT calculation. Every function below
    # only handles the parts that have been loaded so far.

    def apply_render_quality(self):
        """View > Rendering quality changed: depth peeling, anti-aliasing and the atom outlines of this view (the
        resolution of the atom spheres changes for structures loaded afterwards)"""
        render_quality.apply(self.plotter, self.multi_samples, changed=True)
        if self.actors["atoms"]["volume"]:
            with self.frozen():
                self.update_atom_actors()
        else:
            self.plotter.render()

    def create_all_actors(self):

        if not self.project.has("cube"):
            return None

        self.create_structure_actors()

        if self.project.has("levels"):
            self.create_isosurface_actors()

        if self.project.has("TuTraSt"):
            for layer in self.project.layers:
                with self.project.layer_scope(layer):
                    self.create_basin_actors()
                    self.create_TS_actors()

        self.plotter.reset_camera()
        CameraWidget.save_initial_camera(self.camera_widget)

        return None

    def get_camera_state(self):
        """Camera as plain lists (saved in EnGOAT_view.json)"""
        camera = self.plotter.camera
        return {
            "position": [float(x) for x in camera.position],
            "focal_point": [float(x) for x in camera.focal_point],
            "up": [float(x) for x in camera.up],
            "parallel_scale": float(camera.parallel_scale),
            "parallel_projection": bool(camera.parallel_projection),
        }

    def set_camera_state(self, state):
        camera = self.plotter.camera
        camera.position = state["position"]
        camera.focal_point = state["focal_point"]
        camera.up = state["up"]
        camera.parallel_scale = state["parallel_scale"]
        camera.parallel_projection = state["parallel_projection"]
        self.plotter.reset_camera_clipping_range()
        self.camera_widget.update_from_camera()
        return None

    def create_structure_actors(self):
        """Unit cell, atoms and bonds (available as soon as the cube file is read)"""

        self.create_cartesian_grid()
        self.create_UC_actors()
        self.create_atom_actors()
        self.create_bond_actors()

        return None

    def update_all_actors(self):

        # One render at the end, also when labels or isosurfaces are built here for the first time
        with self.frozen():

            if self.project.has("cube"):
                self.update_UC_actors()
                self.update_atom_actors()
                self.update_bond_actors()

            if self.project.has("levels"):
                self.update_isosurface_actors()

            if self.project.has("TuTraSt"):              #every layer, one on top of the other
                for layer in self.project.layers:
                    with self.project.layer_scope(layer):
                        overlay = self.project.MEP_overlay()
                        self.update_basin_actors(overlay)
                        self.update_TS_actors(overlay)

        return None

    def use_layer(self, layer):
        """Make self.actors (basins, TS) those of a layer (called by Project.activate)"""

        if layer.ID == self.active_layer_ID:
            return None
        if self.active_layer_ID is not None:
            self.layer_actors[self.active_layer_ID] = {"basins": self.actors["basins"], "TS": self.actors["TS"],
                                                       "smooth_built": self.smooth_built, "PBC_basin_pos": self.PBC_basin_pos}
        stored = self.layer_actors.get(layer.ID) or {
            "basins": {"volume": {}, "graph": {}, "smooth": {}, "labels": {}, "energies": {}},
            "TS": {"volume": {}, "graph": {}, "smooth": {}, "labels": {}, "energies": {}}, "smooth_built": False, "PBC_basin_pos": {}}
        for key in ("basins", "TS"):
            self.actors[key] = stored[key]
        self.smooth_built = stored["smooth_built"]
        self.PBC_basin_pos = stored["PBC_basin_pos"]
        self.active_layer_ID = layer.ID

        return None

    def forget_layer(self, layer):
        """A deleted layer (its actors were removed before)"""
        self.layer_actors.pop(layer.ID, None)
        if self.active_layer_ID == layer.ID:
            self.active_layer_ID = None
        return None

    def create_cartesian_grid(self):
    
        Na, Nb, Nc = self.project.metadata["grid_shape"]
        Sa, Sb, Sc = self.project.supercell
    
        a_vec = np.asarray(self.project.metadata["grid_vectors"][0], dtype=float)
        b_vec = np.asarray(self.project.metadata["grid_vectors"][1], dtype=float)
        c_vec = np.asarray(self.project.metadata["grid_vectors"][2], dtype=float)
    
        # Indices over the entire supercell
        i = np.arange(Na * Sa)
        j = np.arange(Nb * Sb)
        k = np.arange(Nc * Sc)
    
        I, J, K = np.meshgrid(i, j, k, indexing="ij")

        origin = np.asarray(self.project.metadata["origin"], dtype=float)   # atoms are stored in absolute coordinates

        self.cartesian_points = (
            origin +
            I[..., None] * a_vec +
            J[..., None] * b_vec +
            K[..., None] * c_vec
        )
    
        return None

    #-----------------------------------------------------
    # UC ACTORS
    #-----------------------------------------------------

    def create_UC_actors(self):

        Na, Nb, Nc = self.project.metadata["grid_shape"]

        a_vec = self.project.metadata["grid_vectors"][0]
        b_vec = self.project.metadata["grid_vectors"][1]
        c_vec = self.project.metadata["grid_vectors"][2]

        sx, sy, sz = map(int, self.project.supercell)

        A = Na * a_vec * sx
        B = Nb * b_vec * sy
        C = Nc * c_vec * sz

        def angle(v1, v2):
            return np.degrees(
                np.arccos(
                    np.clip(
                        np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)),
                        -1.0,
                        1.0
                    )
                )
            )

        alpha = angle(b_vec, c_vec)
        beta  = angle(a_vec, c_vec)
        gamma = angle(a_vec, b_vec)

        origin = np.asarray(self.project.metadata["origin"], dtype=float)

        corners = origin + np.array([
            [0, 0, 0],
            A,
            B,
            C,
            A + B,
            A + C,
            B + C,
            A + B + C
        ])

        edges = [
            (0,1),(0,2),(0,3),
            (1,4),(1,5),
            (2,4),(2,6),
            (3,5),(3,6),
            (4,7),(5,7),(6,7)
        ]

        # Main supercell outline
        for i, j in edges:
            #actor = self.plotter.add_lines(
            #    np.vstack((corners[i], corners[j])),
            #    color="black",
            #    width=3
            #)
            #actor.SetPickable(False)
            #self.actors["UC"]["outline"].append(actor)

            actor = self.plotter.add_lines(
                np.vstack((corners[i], corners[j])),
                color="black",
                width=3.0
            )

            prop = actor.GetProperty()
            prop.SetLineWidth(3.0)
            prop.SetRenderLinesAsTubes(False)

            actor.SetPickable(False)

            self.actors["UC"]["outline"].append(actor)

        # Internal unit-cell grid (no outer outline)
        if (sx, sy, sz) != (1, 1, 1):
        
            ua = Na * a_vec
            ub = Nb * b_vec
            uc = Nc * c_vec
        
            def add_grid_line(p0, p1):
                actor = self.plotter.add_lines(
                    origin + np.vstack((p0, p1)),
                    color="grey",
                    width=1
                )
                actor.GetProperty().SetLineStipplePattern(0xF0F0)
                actor.GetProperty().SetLineStippleRepeatFactor(2)
                actor.SetPickable(False)
                self.actors["UC"]["UC_grid"].append(actor)
        
            # Internal planes perpendicular to a
            for i in range(1, sx):
                for j in range(sy + 1):
                    for k in range(sz + 1):
                        p0 = i * ua + j * ub + k * uc
                        p1 = i * ua + (j + 1) * ub + k * uc if j < sy else None
        
                        if p1 is not None:
                            add_grid_line(p0, p1)
        
                        p0 = i * ua + j * ub + k * uc
                        p1 = i * ua + j * ub + (k + 1) * uc if k < sz else None
        
                        if p1 is not None:
                            add_grid_line(p0, p1)
        
        
            # Internal planes perpendicular to b
            for j in range(1, sy):
                for i in range(sx + 1):
                    for k in range(sz + 1):
                    
                        p0 = i * ua + j * ub + k * uc
        
                        if i < sx:
                            add_grid_line(
                                p0,
                                (i + 1) * ua + j * ub + k * uc
                            )
        
                        if k < sz:
                            add_grid_line(
                                p0,
                                i * ua + j * ub + (k + 1) * uc
                            )
        
        
            # Internal planes perpendicular to c
            for k in range(1, sz):
                for i in range(sx + 1):
                    for j in range(sy + 1):
                    
                        p0 = i * ua + j * ub + k * uc
        
                        if i < sx:
                            add_grid_line(
                                p0,
                                (i + 1) * ua + j * ub + k * uc
                            )
        
                        if j < sy:
                            add_grid_line(
                                p0,
                                i * ua + (j + 1) * ub + k * uc
                            )
        
        # Labels
        labels = [
            (A/2, f"a = {np.linalg.norm(A):.2f}Å"),
            (B/2, f"b = {np.linalg.norm(B):.2f}Å"),
            (C/2, f"c = {np.linalg.norm(C):.2f}Å"),
            (0.2*B + 0.2*C, rf"$\alpha$ = {alpha:.1f}°"),
            (0.2*A + 0.2*C, rf"$\beta$ = {beta:.1f}°"),
            (0.2*A + 0.2*B, rf"$\gamma$ = {gamma:.1f}°"),
        ]

        for pos, text in labels:
            actor = self.plotter.add_point_labels(
                [origin + pos],
                [text],
                font_size=14,
                text_color="black",
                shape=None,
                always_visible=True,
                show_points=False
            )
            actor.SetPickable(False)
            self.actors["UC"]["parameters"].append(actor)

        return None
    
    def update_UC_actors(self):

        for actor in self.actors["UC"]["outline"]:
            actor.SetVisibility(self.project.visibility["UC_outline"])

        for actor in self.actors["UC"]["parameters"]:
            actor.SetVisibility(self.project.visibility["UC_parameters"])

        for actor in self.actors["UC"]["UC_grid"]:
            actor.SetVisibility(self.project.visibility["UC_grid"])

        return None
    
    #-----------------------------------------------------
    # ATOM ACTORS
    #-----------------------------------------------------
    
    def create_atom_actors(self):

        for atom_ID, data in self.project.atoms.items():
            color = self.project.plotting_data["atoms"]["colors"][data["type"]]
            radius = self.project.plotting_data["atoms"]["radii"][data["type"]]

            positions = pbc_images(data["center"], self.project.metadata["grid_shape"], self.project.metadata["grid_vectors"], self.project.supercell, origin=self.project.metadata["origin"])

            self.PBC_atom_pos[atom_ID] = positions

            poly = pv.PolyData(positions)
            poly["radius"] = np.full(len(positions), radius)
            resolution = render_quality.sphere_resolution()
            sphere = pv.Sphere(theta_resolution=resolution, phi_resolution=resolution)
            glyphs = poly.glyph(scale="radius", geom=sphere, orient=False)
            self.atom_glyphs[atom_ID] = glyphs                  #for the outline (atom_outline)

            actor = self.plotter.add_mesh(
                glyphs,
                color = color,
                lighting=True,
                ambient=0.4,
                diffuse=0.8,
                specular=0.0,
                opacity=1.0
            )
            actor.SetPickable(True)
            self.actor_metadata[actor] = {"kind": "atoms", "ID": atom_ID}

            self.actors["atoms"]["volume"][atom_ID] = actor

            previous = self.actors["atoms"]["outline"].pop(atom_ID, None)    #of earlier spheres
            if previous is not None:
                self.plotter.remove_actor(previous)
            if render_quality.outlines():                       #fast mode: created if the mode changes
                self.atom_outline(atom_ID)

            label = DeferredLabel(self.plotter,
                positions,
                [atom_ID] * len(positions),   # repeat the atom ID for every image
                font_size=12,
                text_color="black",
                shape=None,
                show_points=False,
                always_visible=True
            )

            label.SetPickable(False)
            self.actors["atoms"]["labels"][atom_ID] = label
        
        return None
    
    def atom_outline(self, atom_ID):
        """The outline (silhouette) actor of an atom, created the first time it is needed. A silhouette depends on the
        viewing direction and is recomputed at every camera move, so the fast rendering mode has none."""
        outline = self.actors["atoms"]["outline"].get(atom_ID)
        if outline is None:
            outline = self.plotter.add_silhouette(self.atom_glyphs[atom_ID], color = "black", line_width = 2)
            outline.SetPickable(False)
            self.actors["atoms"]["outline"][atom_ID] = outline
        return outline

    def update_atom_actors(self):

        atoms_visibility = self.project.visibility["atoms"]
        outlines = render_quality.outlines()

        for atom_ID in self.project.atoms:

            label_visibility = self.project.visibility["atom_labels"][atom_ID]

            individual_atom_visibility = self.project.visibility["individual_atoms"][atom_ID]
            self.actors["atoms"]["volume"][atom_ID].SetVisibility(individual_atom_visibility and atoms_visibility)
            self.actors["atoms"]["volume"][atom_ID].SetPickable(individual_atom_visibility and atoms_visibility)
            if outlines:
                self.atom_outline(atom_ID).SetVisibility(individual_atom_visibility and atoms_visibility)
            elif atom_ID in self.actors["atoms"]["outline"]:
                self.actors["atoms"]["outline"][atom_ID].SetVisibility(False)
            self.actors["atoms"]["labels"][atom_ID].SetVisibility(individual_atom_visibility and atoms_visibility and label_visibility)

        return None
    
    #-----------------------------------------------------
    # BOND ACTORS
    #-----------------------------------------------------
    
    def create_bond_actors(self):

        invisible_bonds = []

        # Helper function to make half of a bond
        def make_half_bond(p_start, p_end, color):
        
            cyl = pv.Cylinder(
                center=0.5 * (p_start + p_end),
                direction=p_end - p_start,
                radius=0.08,
                height=np.linalg.norm(p_end - p_start)
            )

            cyl.cell_data["colors"] = np.tile(
                color,
                (cyl.n_cells, 1)
            )

            return cyl


        for bond_ID, data in self.project.bonds.items():

            copies = all_bonds_inside_UC(data, self.project.metadata, self.project.atoms, self.project.supercell)

            if copies:

                atom1, atom2 = data["atoms"]
                color1 = self.project.plotting_data["atoms"]["colors"][self.project.atoms[atom1]["type"]]
                color2 = self.project.plotting_data["atoms"]["colors"][self.project.atoms[atom2]["type"]]

                bond_pieces = []
                centers = []

                for copy in copies:

                    p1, p2 = copy

                    mid = 0.5 * (p1 + p2)

                    bond_pieces.append(
                        make_half_bond(p1, mid, color1)
                    )

                    bond_pieces.append(
                        make_half_bond(mid, p2, color2)
                    )

                    centers.append(mid)

                bond_mesh = pv.merge(bond_pieces)     # one merge instead of growing the mesh piece by piece

                
                bond_actor = self.plotter.add_mesh(
                    bond_mesh,
                    scalars="colors",
                    rgb=True,
                    preference="cell",
                    lighting=True,
                    ambient=0.3,
                    diffuse=0.8,
                    specular=0.1,
                    smooth_shading=True
                )
                bond_actor.SetPickable(False)

                self.actors["bonds"]["volume"][bond_ID] = bond_actor

                label = DeferredLabel(self.plotter,
                    centers,
                    [bond_ID]*len(centers),
                    font_size=12,
                    text_color="black",
                    shape=None,
                    show_points=False,
                    always_visible=True
                )

                label.SetPickable(False)
                self.actors["bonds"]["labels"][bond_ID] = label
            
            else:   #For the cases where bond is not wholy in the unit/supercell
                self.actors["bonds"]["volume"][bond_ID] = None
                self.actors["bonds"]["labels"][bond_ID] = None
                invisible_bonds.append(bond_ID)

        for bond_ID in invisible_bonds:
            self.project.visibility["individual_bonds"][bond_ID] = True
        
        self.project.invisible_bonds = invisible_bonds
    
        return None

    def update_bond_actors(self):

        bond_visibility = self.project.visibility["bonds"]

        for bond_ID in self.project.bonds:
            label_visibility = self.project.visibility["bond_labels"][bond_ID]

            if self.actors["bonds"]["volume"][bond_ID] is not None: # Check if the bond actor exists - if the bond is within the unit/supercell
                individual_bond_visibility = self.project.visibility["individual_bonds"][bond_ID]
                self.actors["bonds"]["volume"][bond_ID].SetVisibility(individual_bond_visibility and bond_visibility)
                self.actors["bonds"]["labels"][bond_ID].SetVisibility(individual_bond_visibility and bond_visibility and label_visibility)

        return None

    #-----------------------------------------------------
    # ISOSURFACE ACTOR
    #-----------------------------------------------------

    def create_isosurface_actors(self):
        """Isosurfaces are created on demand (one actor per energy level, the first time that level
        is shown), instead of building all N_levels surfaces when the structure is loaded."""

        self.remove_isosurface_actors()

        return None

    def remove_isosurface_actors(self):
        for actor in self.actors["isosurface"].values():
            self.plotter.remove_actor(actor)
        self.actors["isosurface"] = {}

        return None

    @staticmethod
    def isosurface_key(level, smooth):
        return f"{level}_smooth" if smooth else str(level)

    def create_isosurface_actor(self, level, smooth=False):

        color = self.project.plotting_data["isosurface"]["color"]
        opacity = self.project.plotting_data["isosurface"]["opacity"]

        a_vec = self.project.metadata["grid_vectors"][0]
        b_vec = self.project.metadata["grid_vectors"][1]
        c_vec = self.project.metadata["grid_vectors"][2]

        if smooth:                                  # Surface Nets, as the smooth view (gui/smooth_view.py)
            labels = self.project.final_data["matrices"] if self.project.final_data is not None else {"Basin": None, "TS": None}
            surface = smooth_view.isosurface_mesh(level, self.project.level_matrix, labels["Basin"],
                                                  labels["TS"], self.project.supercell,
                                                  self.project.metadata["origin"], self.project.metadata["grid_vectors"])
        else:
            mask = np.tile(self.project.level_matrix <= level, self.project.supercell)
            surface = voxel_surface(mask,  self.cartesian_points, a_vec, b_vec, c_vec)

        actor = self.plotter.add_mesh(
            surface,
            color=color,
            opacity=opacity,
            lighting = True,
            smooth_shading=True,
            ambient=0.3,
            diffuse=0.8,
            specular=0.0,
            reset_camera=False,
            show_edges=False
        )
        actor.SetPickable(False)

        self.actors["isosurface"][self.isosurface_key(level, smooth)] = actor

        return actor
    
    def update_isosurface_actors(self):

        level = self.project.plotting_data["isosurface"]["level"]
        color = self.project.plotting_data["isosurface"]["color"]
        opacity = self.project.plotting_data["isosurface"]["opacity"]
        visible = self.project.visibility["isosurface"]
        smooth = bool(self.project.plotting_data["isosurface"].get("smooth", False))
        key = self.isosurface_key(level, smooth)

        if visible and key not in self.actors["isosurface"]:            # first time this level is shown
            self.create_isosurface_actor(level, smooth)

        for iso_key, isosurface_actor in self.actors["isosurface"].items():
            
            isosurface_actor.GetProperty().SetColor(*color)
            isosurface_actor.GetProperty().SetOpacity(opacity)
            isosurface_actor.SetVisibility(visible and iso_key == key)

        return None

    #-----------------------------------------------------
    # BASIN ACTORS
    #-----------------------------------------------------

    def remove_TuTraSt_actors(self):
        """Remove the basin and transition state actors (another energy level is shown: gui/project.py)"""

        for kind in ("basins", "TS"):
            for actors in self.actors[kind].values():
                for actor in actors.values():
                    if isinstance(actor, DeferredLabel):
                        actor.remove()
                    elif actor is not None:
                        self.plotter.remove_actor(actor)
            self.actors[kind] = {"volume": {}, "graph": {}, "smooth": {}, "labels": {}, "energies": {}}

        self.actor_metadata = {actor: info for actor, info in self.actor_metadata.items() if info["kind"] not in ("basins", "TS")}
        self.clear_click_state()
        self.smooth_built = False
        self.PBC_basin_pos = {}

        return None

    def set_overlay_text(self, text):
        """Text in the upper right corner of the view (energy level while playing or recording); "" removes it"""

        actor = getattr(self, "overlay_text_actor", None)
        if actor is not None:
            self.plotter.remove_actor(actor)
            self.overlay_text_actor = None
        if text:
            self.overlay_text_actor = self.plotter.add_text(text, position="upper_right", font_size=11, color="black")

        return None

    def create_basin_actors(self):

        a_vec = self.project.metadata["grid_vectors"][0]
        b_vec = self.project.metadata["grid_vectors"][1]
        c_vec = self.project.metadata["grid_vectors"][2]

        for B_ID in self.project.basin_data:                    #the basins of the active layer's level

            color, opacity, _ = self.project.display_style("basins", B_ID)

            #Volume actor
            mask = np.tile(self.project.basin_matrix == int(B_ID), self.project.supercell)

            surface = voxel_surface(mask,  self.cartesian_points, a_vec, b_vec, c_vec)

            volume_actor = self.plotter.add_mesh(
                surface,
                color=color,
                opacity=opacity,
                lighting = True,
                smooth_shading=True,
                ambient=0.3,
                diffuse=0.8,
                specular=0.0,
                reset_camera=False,
                show_edges=False
            )
            volume_actor.SetPickable(False)
            self.actors["basins"]["volume"][B_ID] = volume_actor

            #Graph actor
            i, j, k = self.project.basin_data[B_ID]["center"]
            positions = pbc_images(self.cartesian_points[i, j, k], self.project.metadata["grid_shape"], self.project.metadata["grid_vectors"], self.project.supercell, origin=self.project.metadata["origin"])

            self.PBC_basin_pos[B_ID] = positions

            poly = pv.PolyData(positions)
            graph_actor = self.plotter.add_mesh(
                poly,
                color=color,
                opacity=opacity,
                lighting = True,
                smooth_shading=True,
                ambient=0.3,
                diffuse=0.8,
                specular=0.0,
                point_size=20,
                render_points_as_spheres=True
            )
            graph_actor.SetPickable(True)
            self.actor_metadata[graph_actor] = {"kind": "basins", "ID": B_ID}
            self.actors["basins"]["graph"][B_ID] = graph_actor

            #Label actors
            labels = [f"B{B_ID}"] * len(positions)
            label_actor = DeferredLabel(self.plotter,
                positions + np.array([0, 0, 0.15]),
                labels,
                font_size=10,
                justification_vertical="bottom",        #ID above the point
                show_points=False,
                shape=None,
                always_visible=True
            )
            label_actor.SetPickable(False)
            self.actors["basins"]["labels"][B_ID] = label_actor

            energies = [energy_label_text(self.project.basin_data[B_ID]['E_min'])] * len(positions)
            energy_actor = DeferredLabel(self.plotter,
                positions + np.array([0, 0, -0.15]),
                energies,
                font_size=9,
                text_color = "darkgray",
                justification_vertical="top",           #energy below the point
                show_points=False,
                shape=None,
                always_visible=True
            )
            energy_actor.SetPickable(False)
            self.actors["basins"]["energies"][B_ID] = energy_actor

        return None
    
    def create_smooth_actors(self):
        """Smooth view: smoothed basins and transition states (Surface Nets, shared interfaces), created the
        first time the smooth view is shown (and again after a supercell change)"""

        meshes = smooth_view.object_meshes(self.project.basin_matrix, self.project.TS_matrix, self.project.supercell,
                                           self.project.metadata["origin"], self.project.metadata["grid_vectors"])
        for kind in ("basins", "TS"):
            for ID in (self.project.basin_data if kind == "basins" else self.project.TS_data):
                color, opacity, _ = self.project.display_style(kind, ID)
                mesh = meshes[kind].get(str(ID))
                if mesh is None or mesh.n_points == 0:
                    mesh = pv.PolyData()
                actor = self.plotter.add_mesh(
                    mesh,
                    color=color,
                    opacity=opacity,
                    lighting=True,
                    smooth_shading=True,
                    ambient=0.3,
                    diffuse=0.8,
                    specular=0.0,
                    reset_camera=False,
                    show_edges=False
                )
                actor.SetPickable(False)
                self.actors[kind]["smooth"][ID] = actor

        self.smooth_built = True
        return None

    def update_smooth_actor(self, kind, ID, color, opacity, visible):
        actor = self.actors[kind]["smooth"].get(ID)
        if actor is not None:
            actor.GetProperty().SetColor(*color)
            actor.GetProperty().SetOpacity(opacity)
            actor.SetVisibility(visible)

    def update_basin_actors(self, overlay=None):
        """overlay: MEP_overlay() of the project (the MEPs shown on top of the states)"""

        view_mode = self.project.view_mode
        if view_mode == "smooth" and not self.smooth_built:
            self.create_smooth_actors()

        for B_ID in self.project.basin_data:

            color, opacity, visibility = self.project.display_style("basins", B_ID, overlay)
            visibility = visibility and self.project.layer.shown

            label_visibility = self.project.visibility["basin_labels"][B_ID]
            energy_visibility = self.project.visibility["basin_energies"][B_ID]

            self.actors["basins"]["volume"][B_ID].GetProperty().SetColor(*color)
            self.actors["basins"]["volume"][B_ID].GetProperty().SetOpacity(opacity)
            self.actors["basins"]["volume"][B_ID].SetVisibility(visibility and (view_mode == "volume"))
            self.update_smooth_actor("basins", B_ID, color, opacity, visibility and (view_mode == "smooth"))
                
            self.actors["basins"]["graph"][B_ID].GetProperty().SetColor(*color)
            self.actors["basins"]["graph"][B_ID].GetProperty().SetOpacity(opacity)
            self.actors["basins"]["graph"][B_ID].SetVisibility(visibility and (view_mode == "graph"))
            self.actors["basins"]["graph"][B_ID].SetPickable(visibility and (view_mode == "graph"))

            self.actors["basins"]["labels"][B_ID].SetVisibility(visibility and label_visibility)

            self.actors["basins"]["energies"][B_ID].SetVisibility(visibility and energy_visibility)

        return None
    
    #-----------------------------------------------------
    # TS ACTORS
    #-----------------------------------------------------

    def update_energy_labels(self):
        """The basin and TS energy labels in the display unit (View > Energy unit)"""
        for kind, data in (("basins", self.project.basin_data), ("TS", self.project.TS_data)):
            for ID, label in self.actors.get(kind, {}).get("energies", {}).items():
                if ID in (data or {}) and isinstance(label, DeferredLabel):
                    label.set_labels([energy_label_text(data[ID]["E_min"])] * len(label.args[1]))
        self.plotter.render()
        return None

    def create_TS_actors(self):

        a_vec = np.array(self.project.metadata["grid_vectors"][0])
        b_vec = np.array(self.project.metadata["grid_vectors"][1])
        c_vec = np.array(self.project.metadata["grid_vectors"][2])

        for TS_ID in self.project.TS_data:                      #the transition states of the active layer's level

            color, opacity, _ = self.project.display_style("TS", TS_ID)

            #Volume actor
            mask = np.tile(self.project.TS_matrix == int(TS_ID), self.project.supercell)

            surface = voxel_surface(mask,  self.cartesian_points, a_vec, b_vec, c_vec)

            volume_actor = self.plotter.add_mesh(
                surface,
                color=color,
                opacity=opacity,
                lighting = True,
                smooth_shading=True,
                ambient=0.3,
                diffuse=0.8,
                specular=0.0,
                reset_camera=False,
                show_edges=False
            )
            volume_actor.SetPickable(False)
            self.actors["TS"]["volume"][TS_ID] = volume_actor

            #Graph actor
            points, lines, centers = get_pbc_ts_geometry(self.project.TS_data[TS_ID], self.project.metadata["grid_shape"], (a_vec, b_vec, c_vec), self.project.supercell, origin=self.project.metadata["origin"])

            poly = pv.PolyData()
            poly.points = np.array(points)
            poly.lines = np.array(lines)
            graph_actor = self.plotter.add_mesh(
                poly,
                color=color,
                lighting = True,
                smooth_shading=True,
                ambient=0.3,
                diffuse=0.8,
                specular=0.0,
                opacity=opacity,
                line_width=3
            )
            graph_actor.SetPickable(False)
            self.actors["TS"]["graph"][TS_ID] = graph_actor

            #Label actors
            labels = [f"TS{TS_ID}"] * len(centers)
            label_actor = DeferredLabel(self.plotter,
                centers + np.array([0, 0, 0.15]),
                labels,
                font_size=10,
                justification_vertical="bottom",        #ID above the point
                show_points=False,
                shape=None, 
                always_visible=True
            )
            label_actor.SetPickable(False)
            self.actors["TS"]["labels"][TS_ID] = label_actor

            energies = [energy_label_text(self.project.TS_data[TS_ID]['E_min'])] * len(centers)
            energy_actor = DeferredLabel(self.plotter,
                centers + np.array([0, 0, -0.15]),
                energies,
                font_size=9,
                text_color = "darkgray",
                justification_vertical="top",           #energy below the point
                show_points=False,
                shape=None,
                always_visible=True
            )
            energy_actor.SetPickable(False)
            self.actors["TS"]["energies"][TS_ID] = energy_actor
    
        return None

    def update_TS_actors(self, overlay=None):

        view_mode = self.project.view_mode
        if view_mode == "smooth" and not self.smooth_built:
            self.create_smooth_actors()

        for TS_ID in self.project.TS_data:

            color, opacity, visibility = self.project.display_style("TS", TS_ID, overlay)
            visibility = visibility and self.project.layer.shown
            label_visibility = self.project.visibility["TS_labels"][TS_ID]
            energy_visibility = self.project.visibility["TS_energies"][TS_ID]

            self.actors["TS"]["volume"][TS_ID].GetProperty().SetColor(*color)
            self.actors["TS"]["volume"][TS_ID].GetProperty().SetOpacity(opacity)
            self.actors["TS"]["volume"][TS_ID].SetVisibility(visibility and (view_mode == "volume"))
            self.update_smooth_actor("TS", TS_ID, color, opacity, visibility and (view_mode == "smooth"))
                
            self.actors["TS"]["graph"][TS_ID].GetProperty().SetColor(*color)
            self.actors["TS"]["graph"][TS_ID].GetProperty().SetOpacity(opacity)
            self.actors["TS"]["graph"][TS_ID].SetVisibility(visibility and (view_mode == "graph"))

            self.actors["TS"]["labels"][TS_ID].SetVisibility(visibility and label_visibility)

            self.actors["TS"]["energies"][TS_ID].SetVisibility(visibility and energy_visibility)

        return None


    #-----------------------------------------------------
    # PLAYBACK (▶ and the TuTraSt GIF): every frame is built before it plays
    #-----------------------------------------------------

    MESH_STYLE = dict(lighting=True, smooth_shading=True, ambient=0.3, diffuse=0.8, specular=0.0, reset_camera=False, show_edges=False)

    def build_playback(self, levels, styles, progress=None):
        """Actors of all frames of the playback, hidden: frame i shows the objects of styles at levels[i].
        styles: {(color, opacity): {"basins": [IDs], "TS": [IDs]}} (the objects shown when ▶ was pressed, by style).
        One merged surface per style and frame (volumetric / smooth view), or one actor per object that appears at its
        level (graph view). Playing then only switches actors on and off, so it runs smoothly.
        progress(done, total): called after every frame; returns False to cancel (then nothing is built)."""

        self.clear_playback()
        project = self.project
        final_B = np.asarray(project.final_data["matrices"]["Basin"])
        final_T = np.asarray(project.final_data["matrices"]["TS"])
        level_matrix = np.asarray(project.level_matrix)
        supercell = project.supercell
        a_vec, b_vec, c_vec = (np.asarray(v) for v in project.metadata["grid_vectors"])
        mode = project.view_mode
        self.playback_frames = [[] for _ in levels]

        if mode == "graph":                                 #every object appears at the level of its lowest point
            final = project.final_data["EnGOAT_data"]
            first_level = {}
            for kind, matrix in (("basins", final_B), ("TS", final_T)):
                IDs = matrix.ravel()
                keep = IDs > 0
                lowest = np.full(int(IDs.max()) + 1 if IDs.size else 1, np.iinfo(np.int64).max)
                np.minimum.at(lowest, IDs[keep], level_matrix.ravel()[keep])
                first_level[kind] = lowest
            for (color, opacity), objects in styles.items():
                for B in objects["basins"]:
                    i, j, k = final["basin_data"][str(B)]["center"]
                    positions = pbc_images(self.cartesian_points[i, j, k], project.metadata["grid_shape"], project.metadata["grid_vectors"],
                                           supercell, origin=project.metadata["origin"])
                    actor = self.plotter.add_mesh(pv.PolyData(positions), color=color, opacity=opacity, lighting=True,
                                                  point_size=20, render_points_as_spheres=True)
                    self.add_playback_actor(actor, levels, first_level["basins"][B])
                for T in objects["TS"]:
                    points, lines, _ = get_pbc_ts_geometry(final["TS_data"][str(T)], project.metadata["grid_shape"], (a_vec, b_vec, c_vec),
                                                           supercell, origin=project.metadata["origin"])
                    poly = pv.PolyData()
                    poly.points = np.array(points)
                    poly.lines = np.array(lines)
                    actor = self.plotter.add_mesh(poly, color=color, opacity=opacity, lighting=True, line_width=3)
                    self.add_playback_actor(actor, levels, first_level["TS"][T])
            if progress is not None:
                progress(len(levels), len(levels))
            return True

        for index, level in enumerate(levels):
            flooded = level_matrix <= level
            for (color, opacity), objects in styles.items():
                basins = flooded & np.isin(final_B, objects["basins"])
                TSs = flooded & np.isin(final_T, objects["TS"])
                if not (basins.any() or TSs.any()):
                    continue
                if mode == "smooth":                        #Surface Nets of the shown objects, merged per style
                    meshes = smooth_view.object_meshes(np.where(basins, final_B, 0), np.where(TSs, final_T, 0), supercell,
                                                       project.metadata["origin"], project.metadata["grid_vectors"])
                    parts = [mesh for kind in ("basins", "TS") for mesh in meshes[kind].values() if mesh.n_points]
                    if not parts:
                        continue
                    surface = parts[0] if len(parts) == 1 else pv.merge(parts)
                else:                                       #voxel surface of the shown objects, one per style
                    surface = voxel_surface(np.tile(basins | TSs, supercell), self.cartesian_points, a_vec, b_vec, c_vec)
                actor = self.plotter.add_mesh(surface, color=color, opacity=opacity, **self.MESH_STYLE)
                actor.SetPickable(False)
                actor.SetVisibility(False)
                self.playback_frames[index].append(actor)
            if progress is not None and progress(index + 1, len(levels)) is False:
                self.clear_playback()
                return False
        return True

    def add_playback_actor(self, actor, levels, first_level):
        """Graph view: an object shown in every frame from its first level on"""
        actor.SetPickable(False)
        actor.SetVisibility(False)
        for index, level in enumerate(levels):
            if level >= first_level:
                self.playback_frames[index].append(actor)
        return None

    def show_playback_frame(self, index):
        shown = set(map(id, self.playback_frames[index]))
        for frame in self.playback_frames:
            for actor in frame:
                actor.SetVisibility(id(actor) in shown)
        self.plotter.render()
        return None

    def clear_playback(self):
        removed = set()
        for frame in getattr(self, "playback_frames", []):
            for actor in frame:
                if id(actor) not in removed:
                    self.plotter.remove_actor(actor)
                    removed.add(id(actor))
        self.playback_frames = []
        return None

    #-----------------------------------------------------
    #-----------------------------------------------------
    # CLICKING LOGIC
    #-----------------------------------------------------
    #-----------------------------------------------------


    def set_click_mode(self, mode):

        if self.click_mode == ClickMode.SELECT:
            self.info_box.clear()

        self.click_mode = mode
        self.clear_click_state()

        return None

    def clear_click_state(self):

        self.selected_objects.clear()
        for actor in self.click_actors:
            self.plotter.remove_actor(actor)
        self.click_actors.clear()

        self.project.set_selected_basin(None)

        return None

    def mouse_clicked(self, actor):

        if actor is None or actor not in self.actor_metadata:
            return

        kind = self.actor_metadata[actor]["kind"]
        ID = self.actor_metadata[actor]["ID"]
        if kind == "atoms":
            obj = PickedObject(kind, ID, self.project.atoms[ID]["center"], self.PBC_atom_pos[ID])

        elif kind == "basins":
            if ID not in self.project.basin_data or ID not in self.PBC_basin_pos:     #a basin of another layer
                return None
            obj = PickedObject(kind, ID, self.project.basin_data[ID]["center"], self.PBC_basin_pos[ID])
        
        self.dispatch_click(obj)
        return None

    def dispatch_click(self, obj):

        if self.click_mode == ClickMode.SELECT:
            self.selection_mode(obj)

        elif self.click_mode == ClickMode.DISTANCE:
            self.distance_mode(obj)

        elif self.click_mode == ClickMode.ANGLE:
            self.angle_mode(obj)

        return None



    def selection_mode(self, obj):

        self.clear_click_state()
        self.selected_objects = [obj]
        self.highlight(obj)
        self.display_object(obj)
        if obj.kind == "basins":
            self.project.set_selected_basin(obj.ID)
        else:
            self.project.set_selected_basin(None)

        return None



    def distance_mode(self, obj):

        if len(self.selected_objects) == 2:
            self.clear_click_state()

        if obj in self.selected_objects:
            return

        self.selected_objects.append(obj)
        self.highlight(obj)

        if len(self.selected_objects) == 2:

            self.measure_distance(
                self.selected_objects[0],
                self.selected_objects[1]
            )

    def measure_distance(self, obj1, obj2):

        p1, p2 = self.closest_pbc_positions(
            obj1.copies,
            obj2.copies
        )

        self.draw_distance(p1, p2)

        distance = np.linalg.norm(p1 - p2)

        self.info_box.append(
            f"Distance ({obj1.ID} → {obj2.ID}) = {distance:.3f} Å"
        )

        self.plotter.render()


    def draw_distance(self, p1, p2):

        poly = pv.PolyData()

        poly.points = np.array([p1, p2])

        poly.lines = np.array([2, 0, 1])

        actor = self.plotter.add_mesh(
            poly,
            color="black",
            line_width=3,
            lighting=False,
            reset_camera=False
        )

        actor.SetPickable(False)

        self.click_actors.append(actor)

    def closest_pbc_positions(self, copies1, copies2):

        best1 = None
        best2 = None

        min_dist = np.inf

        for p1 in copies1:

            for p2 in copies2:

                dist = np.linalg.norm(p1 - p2)

                if dist < min_dist:

                    min_dist = dist

                    best1 = p1
                    best2 = p2

        return best1, best2

    def angle_mode(self, obj):

        if len(self.selected_objects) == 3:

            self.clear_click_state()

        if obj in self.selected_objects:
            return

        self.selected_objects.append(obj)

        self.highlight(obj)

        if len(self.selected_objects) == 3:

            self.measure_angle(
                self.selected_objects
            )

    def measure_angle(self, objects):

        obj1, obj2, obj3 = objects

        p1, p2 = self.closest_pbc_positions(
            obj1.copies,
            obj2.copies
        )

        # Image of obj3 closest to the SAME image of obj2 (both arms start at one vertex)
        p2_1, p3 = self.closest_pbc_positions(
            [p2],
            obj3.copies
        )

        v1 = p1 - p2
        v2 = p3 - p2_1

        v1 /= np.linalg.norm(v1)
        v2 /= np.linalg.norm(v2)

        angle = np.degrees(
            np.arccos(
                np.clip(np.dot(v1, v2), -1.0, 1.0)
            )
        )

        self.draw_distance(p2, p1)
        self.draw_distance(p2_1, p3)

        self.info_box.append(
            f"Angle ({obj1.ID} - {obj2.ID} - {obj3.ID}) = {angle:.2f}°"
        )


    def highlight(self, obj):

        if obj.kind == "atoms":
            radius = (
                self.project.plotting_data["atoms"]["radii"][
                    self.project.atoms[obj.ID]["type"]
                ] * 1.2
            )

            points = pv.PolyData(np.array(obj.copies))

            points["radius"] = np.full(len(obj.copies), radius)

            spheres = points.glyph(
                scale="radius",
                geom=pv.Sphere(theta_resolution=24, phi_resolution=24),
                orient=False
            )

            actor = self.plotter.add_mesh(
                spheres,
                color="yellow",
                opacity=0.4,
                reset_camera=False
            )




        elif obj.kind == "basins":
            points = pv.PolyData(np.array(obj.copies))
            poly = pv.PolyData(points)
            actor = self.plotter.add_mesh(
                poly,
                color = "yellow",
                opacity = 0.4,
                point_size=30,
                render_points_as_spheres=True,
                reset_camera = False
            )

        actor.SetPickable(False)
        self.click_actors.append(actor)


    def display_object(self, obj):

        self.info_box.clear()

        if obj.kind == "atoms":

            atom = self.project.atoms[obj.ID]

            pos = cartesian_to_fractional(obj.center, self.project.metadata["origin"], self.project.metadata["grid_vectors"], self.project.metadata["grid_shape"])

            self.info_box.append(f"Atom: {obj.ID}")
            self.info_box.append(f"Element: {atom['type']}")
            self.info_box.append(
                f"Position: ({pos[0]:.2f}, "
                f"{pos[1]:.2f}, "
                f"{pos[2]:.2f})"
            )

        elif obj.kind == "basins":

            basin = self.project.basin_data[obj.ID]

            pos = [basin["center"][0]/self.project.metadata["grid_shape"][0], basin["center"][1]/self.project.metadata["grid_shape"][1], basin["center"][2]/self.project.metadata["grid_shape"][2]]

            self.info_box.append(f"Basin {obj.ID}")
            self.info_box.append(
                f"Position: ({pos[0]:.2f}, "
                f"{pos[1]:.2f}, "
                f"{pos[2]:.2f})"
            )
            self.info_box.append(f"Emin: {units.energy_with_unit(basin['E_min'])}")
            V, A, _, _ = volume_area(basin)
            self.info_box.append(f"Volume: {V:.2f} Å³")
            self.info_box.append(f"Area: {A:.2f} Å²")

#-----------------------------------
# camera control
#-----------------------------------

class CameraWidget(QWidget):

    def __init__(self, plotter, parent=None):
        super().__init__(parent)

        self.plotter = plotter
        self._updating = False
        self.expanded = False

        self.setObjectName("cameraWidget")
        self.setFixedWidth(220)
        self.setAttribute(Qt.WA_StyledBackground, True)

        self.setStyleSheet("""
            QWidget#cameraWidget {
                background-color: #f8f8f8;
                border: 1px solid #999;
                border-radius: 4px;
            }
            QWidget#cameraHeader {
                background-color: #e1e1e1;
                border-radius: 3px;
            }
            QLabel {
                font-size: 8pt;
            }
            QLabel#cameraHeaderLabel {
                font-size: 8pt;
                font-weight: bold;
            }
            QDoubleSpinBox {
                font-size: 8pt;
                padding: 1px;
            }
            QPushButton {
                font-size: 8pt;
            }
        """)

        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(4, 4, 4, 4)
        main_layout.setSpacing(2)

        # Header
        self.header = QWidget()
        self.header.setObjectName("cameraHeader")
        self.header.setFixedHeight(26)
        self.header.setAttribute(Qt.WA_StyledBackground, True)

        header_layout = QHBoxLayout(self.header)
        header_layout.setContentsMargins(6, 0, 6, 0)
        header_layout.setSpacing(0)

        self.header_label = QLabel("Camera")
        self.header_label.setObjectName("cameraHeaderLabel")

        self.header_arrow = QLabel("▼")

        header_layout.addWidget(self.header_label)
        header_layout.addStretch()
        header_layout.addWidget(self.header_arrow)

        self.header.mousePressEvent = self.toggle
        self.header_label.mousePressEvent = self.toggle
        self.header_arrow.mousePressEvent = self.toggle

        main_layout.addWidget(self.header)

        # Collapsible content
        self.content = QWidget()
        self.content.setVisible(False)
        main_layout.addWidget(self.content)

        layout = QVBoxLayout(self.content)
        layout.setContentsMargins(2, 2, 2, 2)
        layout.setSpacing(3)

        # Camera fields
        grid = QGridLayout()
        grid.setSpacing(2)

        self.fields = {}

        # Position
        grid.addWidget(QLabel("Position"), 0, 0, 1, 4)

        for row, axis in enumerate(("X", "Y", "Z"), start=1):
            grid.addWidget(QLabel(axis), row, 0)
            spin = self.make_spinbox()
            self.fields[f"position_{axis}"] = spin
            grid.addWidget(spin, row, 1, 1, 3)

        # Focal point
        grid.addWidget(QLabel("Focal point"), 4, 0, 1, 4)

        for row, axis in enumerate(("X", "Y", "Z"), start=5):
            grid.addWidget(QLabel(axis), row, 0)
            spin = self.make_spinbox()
            self.fields[f"focal_{axis}"] = spin
            grid.addWidget(spin, row, 1, 1, 3)

        # Up vector
        grid.addWidget(QLabel("Up"), 8, 0, 1, 4)

        for row, axis in enumerate(("X", "Y", "Z"), start=9):
            grid.addWidget(QLabel(axis), row, 0)
            spin = self.make_spinbox()
            self.fields[f"up_{axis}"] = spin
            grid.addWidget(spin, row, 1, 1, 3)

        # Parallel scale
        grid.addWidget(QLabel("Scale"), 12, 0)

        self.scale_spin = self.make_spinbox()
        grid.addWidget(self.scale_spin, 12, 1, 1, 3)

        layout.addLayout(grid)

        # Projection
        projection_layout = QHBoxLayout()
        projection_layout.addWidget(QLabel("Projection"))

        self.projection = QComboBox()
        self.projection.addItems(["Perspective", "Orthographic"])

        projection_layout.addWidget(self.projection)
        layout.addLayout(projection_layout)

        # Reset button
        self.reset_button = QPushButton("Reset")
        layout.addWidget(self.reset_button)

        self.reset_button.clicked.connect(self.reset_camera)
        self.projection.currentIndexChanged.connect(self.apply_camera)

        # Listen for camera changes caused by mouse interaction
        self.plotter.camera.AddObserver(
            "ModifiedEvent",
            self.camera_modified
        )

        self.update_from_camera()

    def save_initial_camera(self):
        camera = self.plotter.camera

        self.initial_camera = {
            "position": np.array(camera.position, dtype=float),
            "focal_point": np.array(camera.focal_point, dtype=float),
            "up": np.array(camera.up, dtype=float),
            "parallel_scale": float(camera.parallel_scale),
            "parallel_projection": bool(camera.parallel_projection),
            "clipping_range": np.array(camera.clipping_range, dtype=float),
        }

    def toggle(self, event=None):
        self.expanded = not self.expanded

        self.content.setVisible(self.expanded)

        if self.expanded:
            self.header_arrow.setText("▲")
        else:
            self.header_arrow.setText("▼")

        self.adjustSize()
        self.update()
        self.repaint()
        self.raise_()

    def make_spinbox(self):
        spin = QDoubleSpinBox()
        spin.setDecimals(4)
        spin.setRange(-100000.0, 100000.0)
        spin.setSingleStep(0.1)
        spin.setFixedHeight(22)
        spin.setMinimumWidth(135)
        spin.setButtonSymbols(QAbstractSpinBox.UpDownArrows)
        spin.valueChanged.connect(self.apply_camera)
        return spin

    def camera_modified(self, caller=None, event=None):
        if self._updating:
            return

        self.update_from_camera()

    def update_from_camera(self):
        self._updating = True

        camera = self.plotter.camera

        for axis, value in zip(("X", "Y", "Z"), camera.position):
            self.fields[f"position_{axis}"].setValue(value)

        for axis, value in zip(("X", "Y", "Z"), camera.focal_point):
            self.fields[f"focal_{axis}"].setValue(value)

        for axis, value in zip(("X", "Y", "Z"), camera.up):
            self.fields[f"up_{axis}"].setValue(value)

        self.scale_spin.setValue(camera.parallel_scale)

        self.projection.setCurrentText(
            "Orthographic"
            if camera.parallel_projection
            else "Perspective"
        )

        self._updating = False

    def apply_camera(self):
        if self._updating:
            return

        self._updating = True

        camera = self.plotter.camera

        camera.position = [
            self.fields["position_X"].value(),
            self.fields["position_Y"].value(),
            self.fields["position_Z"].value()
        ]

        camera.focal_point = [
            self.fields["focal_X"].value(),
            self.fields["focal_Y"].value(),
            self.fields["focal_Z"].value()
        ]

        camera.up = [
            self.fields["up_X"].value(),
            self.fields["up_Y"].value(),
            self.fields["up_Z"].value()
        ]

        camera.parallel_scale = self.scale_spin.value()

        camera.parallel_projection = (
            self.projection.currentText() == "Orthographic"
        )

        self.plotter.render()

        self._updating = False

    def reset_camera(self):
        #if not hasattr(self.plotter, "_initial_camera"):
        #    self.plotter.reset_camera()
        #else:
        camera = self.plotter.camera
        state = getattr(self, "initial_camera", None)
        if state is None:                   # nothing loaded yet
            self.plotter.reset_camera()
            self.update_from_camera()
            return

        camera.position = state["position"]
        camera.focal_point = state["focal_point"]
        camera.up = state["up"]
        camera.parallel_scale = state["parallel_scale"]
        camera.parallel_projection = state["parallel_projection"]
        camera.clipping_range = state["clipping_range"]

        self.update_from_camera()
        self.plotter.render()