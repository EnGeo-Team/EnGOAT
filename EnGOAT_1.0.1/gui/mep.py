"""
MEPs (minimum energy pathways) of the tunnel systems: a highlight on top of the states of the basins and transition
states, which stay the real ones.

    show    the basins and transition states of the path are shown, with the basin labels (what was off is switched
            on, and remembered: plotting_data["tunnel_systems"][ID]["MEP_switched_on"]); nothing else changes state. The path
            is drawn with its own states, so hiding or recoloring a path object while the MEP is shown works as usual.
    context the other objects of the tunnel system are drawn as CONTEXT says, without changing their states:
                "dim"     in the color of the tunnel system, at DIM_OPACITY
                "hide"    not drawn
                "as is"   drawn with their own states
    hide    the objects switched on by show (and still shown) are switched off again; the changes made in between stay.

The transition states of the path are drawn black. View > Color MEPs (gui/coloring.py, for all MEPs) draws the
basins of the path in the colors of the color scheme (View > Color scheme); their own colors come back when it is
switched off, the MEP is hidden or another direction is shown:
    "symmetry"  by the symmetry type of each basin (FES_analysis/basin_types.py), type n the n-th color of the scheme,
                as in Color basins by type: equivalent basins of the path get the same color (no symmetry found: as
                "basins")
    "basins"    in the order of the path, every basin its own color
    "off"       the basins keep their own colors

A new direction while the MEP is shown: hide, then show along the new direction.
"""
from gui.palettes import palette_colors

CONTEXT = "dim"
DIM_OPACITY = 0.15
TS_COLOR = (0.0, 0.0, 0.0)



def path_colors(basins, scheme, types=None):
    """{basin ID: color} of the basins of a path in a color scheme (repeated if needed): by the type number of each basin
    (types: {basin ID: 0, 1, ...}; a basin without a type: after the types, in path order), or without types in
    path order"""
    if not types:
        colors = palette_colors(scheme, len(basins))
        return {ID: colors[index] for index, ID in enumerate(basins)}
    N_types = len(set(types.values()))
    extra = {ID: N_types + n for n, ID in enumerate(ID for ID in basins if ID not in types)}
    colors = palette_colors(scheme, N_types + len(extra))         #the type colors: as in Color basins by type
    return {ID: colors[types[ID] if ID in types else extra[ID]] for ID in basins}


def path_objects(tunnel, direction):
    """(basin IDs, TS IDs) of the MEP of a tunnel system along a direction, as strings ([] if there is none)"""
    MEP = tunnel["MEPs"].get(direction) if direction is not None else None
    if MEP is None:
        return [], []
    basins, TS = [], []
    for step in MEP["path"]:
        for ID in (str(step["start_basin"]), str(step["end_basin"])):
            if ID not in basins:
                basins.append(ID)
        if str(step["transition_state"]) not in TS:
            TS.append(str(step["transition_state"]))
    return basins, TS


def show(visibility, plotting_data, tunnel_ID, tunnel):
    """Switch on the hidden objects of the path and its basin labels (remembered); the MEP is shown"""
    style = plotting_data["tunnel_systems"][str(tunnel_ID)]
    basins, TS = path_objects(tunnel, style.get("MEP"))
    switched_on = {"basins": [], "TS": [], "basin_labels": []}
    for kind, key, IDs in (("basins", "individual_basins", basins), ("TS", "individual_TS", TS),
                           ("basin_labels", "basin_labels", basins)):
        for ID in IDs:
            if not visibility[key].get(ID):
                visibility[key][ID] = True
                switched_on[kind].append(ID)
    style["MEP_switched_on"] = switched_on
    visibility["MEPs"][str(tunnel_ID)] = True
    return None


def hide(visibility, plotting_data, tunnel_ID):
    """Switch off what show switched on (if still shown); the MEP is hidden"""
    style = plotting_data["tunnel_systems"].get(str(tunnel_ID), {})
    switched_on = style.pop("MEP_switched_on", None) or {}
    for kind, key in (("basins", "individual_basins"), ("TS", "individual_TS"), ("basin_labels", "basin_labels")):
        for ID in switched_on.get(kind, []):
            if ID in visibility[key]:
                visibility[key][ID] = False
    if str(tunnel_ID) in visibility["MEPs"]:
        visibility["MEPs"][str(tunnel_ID)] = False
    return None


def hide_all(visibility, plotting_data):
    for tunnel_ID, shown in list(visibility["MEPs"].items()):
        if shown:
            hide(visibility, plotting_data, tunnel_ID)
    return None


def shown_paths(visibility, plotting_data, tunnel_systems):
    """{tunnel ID: (direction, basin IDs, TS IDs)} of the MEPs shown"""
    paths = {}
    for tunnel_ID, shown in visibility["MEPs"].items():
        if shown and tunnel_ID in tunnel_systems:
            direction = plotting_data["tunnel_systems"][tunnel_ID].get("MEP")
            paths[tunnel_ID] = (direction, *path_objects(tunnel_systems[tunnel_ID], direction))
    return paths


def overlay(visibility, plotting_data, tunnel_systems, context=None, basin_types=None, mode="symmetry", scheme="tab10"):
    """How the objects of the tunnel systems with a shown MEP are drawn: {(kind, ID): (color, opacity, visible)}
    (None: their own color / opacity / visibility). On the path: the transition states black, the basins in their own
    colors or those of the Color MEP scheme; off the path: as CONTEXT says.
    basin_types: a function that returns {basin ID: type number} (or None: no symmetry), called only when needed;
    mode, scheme: View > Color MEPs and View > Color scheme (gui/coloring.py)"""
    context = context or CONTEXT
    result = {}
    for tunnel_ID, (_, basins, TS) in shown_paths(visibility, plotting_data, tunnel_systems).items():
        tunnel = tunnel_systems[tunnel_ID]
        group_style = plotting_data["tunnel_systems"][tunnel_ID]
        for ID in TS:
            result[("TS", ID)] = (TS_COLOR, None, None)
        if mode in ("symmetry", "basins"):
            types = basin_types() if basin_types is not None and mode == "symmetry" else None
            for ID, color in path_colors(basins, scheme, types).items():
                result[("basins", ID)] = (color, None, None)
        if context == "as is":
            continue
        on_path = {("basins", ID) for ID in basins} | {("TS", ID) for ID in TS}
        for kind, IDs in (("basins", tunnel["basin_list"]), ("TS", tunnel["TS_list"])):
            for ID in IDs:
                if (kind, str(ID)) in on_path:
                    continue
                if context == "hide":
                    result[(kind, str(ID))] = (None, None, False)
                else:
                    result[(kind, str(ID))] = (group_style["color"], DIM_OPACITY, None)
    return result
