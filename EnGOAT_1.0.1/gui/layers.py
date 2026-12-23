"""
Layers of the 3D view.

A layer shows the result at one energy level (FES_analysis/levels.py: identity of basins and transition states from the
final result, tunnel systems and isolated groups of that level). Every layer has its own states:

    level           energy level shown (slider of the Volumetric data panel)
    shown           show / hide the whole layer
    view_mode       "volume", "smooth" or "graph" (every layer has its own view)
    visibility      individual_basins, basin_labels, basin_energies, individual_TS, TS_labels, TS_energies
                    (final basin / TS IDs: the same at every level), tunnel_systems, isolated_groups, MEPs (IDs of the level)
    plotting_data   basins, TS (final IDs), tunnel_systems, isolated_groups (IDs of the level; "MEP": direction)

The project shows the selected layer in the control panel; its states are the project's visibility and plotting_data
(Project.activate). All layers are drawn on top of each other.

When the level of a layer changes (inherit_states), the states of the basins and transition states do not change at
all: an object that is visible is visible at every level where it exists, in its color. Only the entries of the groups
of the new level are made: a group is shown if one of its basins is shown, and has the color of its lowest basin.
Tunnel systems and isolated groups have the same default color, so nothing changes color when a group changes type.
"""
import copy

from gui import coloring

DEFAULT_COLOR = (0.161, 0.502, 0.725)    #the default color of earlier versions; now that of the color scheme
                                        #(gui/coloring.py default_color: all basins, TS, tunnel systems, isolated groups)
DEFAULT_OPACITY = 0.5
GROUP_TYPES = ("tunnel_systems", "isolated_groups")

VISIBILITY_KEYS = ("individual_basins", "basin_labels", "basin_energies",
                   "individual_TS", "TS_labels", "TS_energies", "tunnel_systems", "MEPs", "isolated_groups")
PLOTTING_KEYS = ("basins", "TS", "tunnel_systems", "isolated_groups")


class Layer:

    def __init__(self, ID, level, view_mode="volume"):
        self.ID = ID
        self.level = level
        self.shown = True
        self.view_mode = view_mode
        self.view = None                                    #(EnGOAT_data, matrices) of its level (Project.level_view)
        self.visibility = {key: {} for key in VISIBILITY_KEYS}
        self.plotting_data = {key: {} for key in PLOTTING_KEYS}

    def copy(self, ID):
        """A new layer with the same level and states"""
        layer = Layer(ID, self.level, self.view_mode)
        layer.view = self.view
        layer.visibility = copy.deepcopy(self.visibility)
        layer.plotting_data = copy.deepcopy(self.plotting_data)
        return layer

    def name(self):
        return f"Layer {self.ID}"

    # --- Save view (EnGOAT_view.json) ---

    def to_json(self):
        return {"ID": self.ID, "level": self.level, "shown": self.shown, "view_mode": self.view_mode,
                "visibility": copy.deepcopy(self.visibility), "plotting_data": copy.deepcopy(self.plotting_data)}


def initial_states(layer, final_data):
    """States of a new layer: every basin and transition state of the final result hidden, default colors"""

    for B_ID in final_data["basin_data"]:
        for key in ("individual_basins", "basin_labels", "basin_energies"):
            layer.visibility[key][str(B_ID)] = False
        layer.plotting_data["basins"][str(B_ID)] = {"color": coloring.default_color(), "opacity": DEFAULT_OPACITY}

    for TS_ID in final_data["TS_data"]:
        for key in ("individual_TS", "TS_labels", "TS_energies"):
            layer.visibility[key][str(TS_ID)] = False
        layer.plotting_data["TS"][str(TS_ID)] = {"color": coloring.default_color(), "opacity": DEFAULT_OPACITY}

    return None


def inherit_states(layer, old_view, new_view):
    """The group entries of the new level of a layer (see the module docstring); the basins and transition states
    keep their states. old_view: EnGOAT_data of the level shown before (None: a new layer; not needed any more)."""

    visibility = layer.visibility
    plotting_data = layer.plotting_data

    for group_type in GROUP_TYPES:
        visibility[group_type] = {}
        plotting_data[group_type] = {}
        if group_type == "tunnel_systems":
            visibility["MEPs"] = {}

        for ID, group in new_view[group_type].items():
            basins = [str(B) for B in group["basin_list"]]
            first = plotting_data["basins"][min(basins, key=int)]
            visibility[group_type][str(ID)] = any(visibility["individual_basins"][B] for B in basins)
            plotting_data[group_type][str(ID)] = {"color": first["color"], "opacity": first["opacity"]}
            if group_type == "tunnel_systems":
                first_direction = next((d for d, MEP in group["MEPs"].items() if MEP is not None), None)
                plotting_data[group_type][str(ID)]["MEP"] = first_direction
                visibility["MEPs"][str(ID)] = False

    return None
