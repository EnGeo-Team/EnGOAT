"""
Energy levels: the EnGOAT result as it looks at a lower energy level, made from the final result.

Identity is assigned at the highest level (the cutoff) and inherited by the lower levels:
    basin           the final basin. Points that are combined into one basin during the flooding carry its ID
                    at every level (if B3 is combined into B2 at some level, both parts are B2 at every level,
                    even before they touch).
    transition state the final transition state.
At level L the points at or below L are shown (Basin and TS matrices masked with the Level matrix), so a basin
or a transition state exists from the level of its lowest point on.

What depends on the level is computed from two records of the flooding (EnGOAT_data["level_graph"], level_graph):
    merges          [basin, basin, level]: two cluster families joined (merge or combine) at that level
    breakthroughs   [basin, direction, level]: a breakthrough was found in that basin's family at that level
Groups at level L = the basins present at L, connected by the merges up to L. A group with a breakthrough
up to L is a tunnel system (directions and dimensionality from those breakthroughs), the others are isolated
groups, exactly as Organize_TuTraSt.Organize_tunnel_systems does with the families at the end of the flooding.
Only the descriptors (volumes, areas, histograms, Boltzmann volumes) and the MEPs are computed per level
(level_view); no flooding is repeated.

During the flooding a cheap record of every level is kept as well (EnGOAT_data["level_history"]): the flooded
volume and the breakthrough directions at each level, for volume-vs-energy plots.
"""
import copy
import logging
from contextlib import contextmanager

import numpy as np

from FES_analysis import data
from FES_analysis import Read_cube_data
from FES_analysis import get_topological_descriptors
from FES_analysis import PBC_minimax
from FES_analysis import smooth_surfaces
from FES_analysis.Organize_TuTraSt import descriptor_placeholders

logger = logging.getLogger("EnGOAT." + __name__.rsplit(".", 1)[-1])      #child of the "EnGOAT" logger (output.log, GUI)

DESCRIPTOR_KEYS = ("V", "A", "V_rel", "A_rel", "histogram", "V_B", "V_smooth", "A_smooth", "group_type", "group_ID")


@contextmanager
def quiet():
    """No log output (the descriptors and MEPs of a level use the same functions as the final analysis, which log)"""
    root = logging.getLogger("EnGOAT")
    previous = root.level
    root.setLevel(logging.WARNING)
    try:
        yield
    finally:
        root.setLevel(previous)


# ----------------------------------------------------------------------------------------------
# Records of the flooding (EnGOAT engine)
# ----------------------------------------------------------------------------------------------

def level_graph(state):
    """Merges and breakthroughs of the flooding with the final basin IDs (as relabelled in Organize_TuTraSt:
    the active clusters, numbered 1..N in order). Each pair / basin and direction is kept with its first level."""
    active = [cluster.ID for cluster in state.Cluster_list if cluster.active]
    new_ID = {ID: index + 1 for index, ID in enumerate(active)}

    def final_ID(ID):                                                   #Follow the combines to the surviving cluster
        while ID in state.absorbed_into:
            ID = state.absorbed_into[ID]
        return new_ID[ID]

    merges = {}
    for cluster1, cluster2, level in state.family_merges:
        a, b = sorted((final_ID(cluster1), final_ID(cluster2)))
        if a != b:
            merges[(a, b)] = min(level, merges.get((a, b), level))

    breakthroughs = {}
    for tunnel in state.Tunnel_set:
        key = (final_ID(tunnel.cluster), tuple(int(x) for x in tunnel.direction))
        breakthroughs[key] = min(tunnel.level, breakthroughs.get(key, tunnel.level))

    return {"merges": [[a, b, int(level)] for (a, b), level in sorted(merges.items())],
            "breakthroughs": [[basin, list(direction), int(level)] for (basin, direction), level in sorted(breakthroughs.items())]}


def flooding_record(history, E_step, V_voxel, V_UC):
    """EnGOAT_data["level_history"] from the per-level record of the flooding [(level, points, breakthrough)]"""
    return {
        "level": [int(level) for level, _, _ in history],
        "E": [round(level * E_step, 10) for level, _, _ in history],
        "V": [float(points * V_voxel) for _, points, _ in history],
        "V_rel": [float(points * V_voxel / V_UC) for _, points, _ in history],
        "breakthrough": [list(b) for _, _, b in history],
    }


# ----------------------------------------------------------------------------------------------
# The result at a level
# ----------------------------------------------------------------------------------------------

def available(EnGOAT_data):
    """True if the result has the records needed for the energy levels (results of EnGOAT before 2026-11: no)"""
    return bool(EnGOAT_data.get("level_graph")) and EnGOAT_data.get("level_history") is not None


def level_range(EnGOAT_data):
    """(lowest, highest) level that can be shown: the first flooded level and the final one"""
    history = EnGOAT_data["level_history"]
    return int(history["level"][0]), int(history["level"][-1])


def masked_matrices(matrices, level, E_step):
    """Basin, TS, Level and Energy matrices at a level: only the points at or below it"""
    flooded = np.asarray(matrices["Level"]) <= level
    Energy_matrix, level_matrix = Read_cube_data.make_level_matrix(np.asarray(matrices["Energy"]), E_step, level * E_step)
    return {
        "Basin": np.where(flooded, np.asarray(matrices["Basin"]), 0),
        "TS": np.where(flooded, np.asarray(matrices["TS"]), 0),
        "Level": level_matrix,
        "Energy": Energy_matrix,
    }


def partition(EnGOAT_data, level_matrices, level):
    """Groups at a level: {"tunnel_systems": [...], "isolated_groups": [...]} (each: basin_list, TS_list,
    directions, direction_breakthroughs), basins and transition states present at that level"""
    graph = EnGOAT_data["level_graph"]
    basins = sorted(int(ID) for ID in np.unique(level_matrices["Basin"]) if ID > 0)
    TSs = sorted(int(ID) for ID in np.unique(level_matrices["TS"]) if ID > 0)

    parent = {B: B for B in basins}                                     #Union-find over the merges up to this level
    def find(B):
        while parent[B] != B:
            parent[B] = parent[parent[B]]
            B = parent[B]
        return B
    for a, b, merge_level in graph["merges"]:
        if merge_level <= level and a in parent and b in parent:
            parent[find(a)] = find(b)

    families = {}
    for B in basins:
        families.setdefault(find(B), []).append(B)

    TS_data = EnGOAT_data["TS_data"]
    TS_of = {}
    for ID in TSs:
        a = int(TS_data[ID]["basins"][0])
        TS_of.setdefault(find(a) if a in parent else None, []).append(ID)

    breakthroughs = {}                                                  #family root -> {direction: first level}
    for basin, direction, breakthrough_level in graph["breakthroughs"]:
        if breakthrough_level <= level and basin in parent:
            first = breakthroughs.setdefault(find(basin), {})
            direction = tuple(direction)
            first[direction] = min(breakthrough_level, first.get(direction, breakthrough_level))

    groups = {"tunnel_systems": [], "isolated_groups": []}
    for root, basin_list in sorted(families.items(), key=lambda item: min(item[1])):     #Numbered by their lowest basin ID
        group = {"basin_list": sorted(basin_list), "TS_list": sorted(TS_of.get(root, []))}
        if root in breakthroughs:
            directions = sorted(breakthroughs[root])
            group["directions"] = [list(d) for d in directions]
            group["direction_breakthroughs"] = [float(breakthroughs[root][d]) for d in directions]
            groups["tunnel_systems"].append(group)
        else:
            groups["isolated_groups"].append(group)
    return groups, basins, TSs


def level_view(EnGOAT_data, matrices, level, smooth=False):
    """The result at a level, in the form of the final result: (EnGOAT_data, matrices).
    EnGOAT_data and matrices: the final result (EnGOAT_data with integer keys, see data.restore_types).
    The basin and TS IDs are the final ones; tunnel systems and isolated groups are numbered at this level.
    smooth=True: also the volumes and areas of the smoothed surfaces (slower)."""
    metadata = EnGOAT_data["metadata"]
    E_step = metadata["E_step"]
    E_level = round(level * E_step, 10)
    level_matrices = masked_matrices(matrices, level, E_step)
    groups, basins, TSs = partition(EnGOAT_data, level_matrices, level)

    def plain(entry):                                                   #The final entry without its descriptors
        return {key: copy.deepcopy(value) for key, value in entry.items() if key not in DESCRIPTOR_KEYS}

    basin_data = {B: {**plain(EnGOAT_data["basin_data"][B]), **descriptor_placeholders()} for B in basins}
    TS_data = {T: {**plain(EnGOAT_data["TS_data"][T]), **descriptor_placeholders()} for T in TSs}

    level_data = {"metadata": dict(metadata, E_cutoff=E_level, N_levels=level, E_cutoff_mode="level"),
                  "unit_cell": {}, "atoms": EnGOAT_data.get("atoms", {}),
                  "basin_data": basin_data, "TS_data": TS_data,
                  "tunnel_systems": {}, "isolated_groups": {}, "kMC_data": None}

    Tunnel_matrix = np.zeros(level_matrices["Basin"].shape, dtype=np.int64)
    for group_type in ("tunnel_systems", "isolated_groups"):
        for ID, group in enumerate(groups[group_type], start=1):
            entry = {"basin_list": group["basin_list"], "TS_list": group["TS_list"],
                     "E_min": min(basin_data[B]["E_min"] for B in group["basin_list"]), **descriptor_placeholders()}
            if group_type == "tunnel_systems":
                directions = np.array(group["directions"])
                entry.update(dimensionality=int(np.linalg.matrix_rank(directions)),
                             graph_network=graph_network(group, TS_data), MEPs={},
                             directions=group["directions"], direction_breakthroughs=group["direction_breakthroughs"])
                for B in group["basin_list"]:
                    Tunnel_matrix[level_matrices["Basin"] == B] = ID
                for T in group["TS_list"]:
                    Tunnel_matrix[level_matrices["TS"] == T] = ID
            level_data[group_type][ID] = entry
            for B in group["basin_list"]:
                basin_data[B].update(group_type=group_type.rstrip("s"), group_ID=ID)
            for T in group["TS_list"]:
                TS_data[T].update(group_type=group_type.rstrip("s"), group_ID=ID)
    level_matrices["Tunnel"] = Tunnel_matrix

    with quiet():
        get_topological_descriptors.get_topological_descriptors(level_data, level_matrices)
        if smooth:
            smooth_surfaces.add_smooth_descriptors(level_data, level_matrices)
        barriers = PBC_minimax.get_MEPs(level_data)

    directions = [d for t in level_data["tunnel_systems"].values() for d in t["directions"]]
    level_data["level"] = {"level": level, "E": E_level,
                           "breakthrough": [int(any(d[axis] for d in directions)) for axis in range(3)],
                           "barriers": {axis: min([E_level] + [b[axis] for b in barriers.values()]) for axis in PBC_minimax.AXES}}
    return level_data, level_matrices


def graph_network(group, TS_data):
    """Graph network of a tunnel system at a level (as Organize_TuTraSt.graph_network): forward and backward
    process of every transition state, with the crossing vectors of the final result"""
    graph = {str(B): [] for B in group["basin_list"]}
    for T in group["TS_list"]:
        if TS_data[T].get("crossing_unknown"):                          #no processes (Organize_TuTraSt.TuTraSt_output)
            continue
        a, b = (int(x) for x in TS_data[T]["basins"])
        cross = [int(x) for x in TS_data[T]["cross_vector"]]
        graph[str(a)].append({"end_basin": str(b), "TS": str(T), "cross_vector": cross})
        graph[str(b)].append({"end_basin": str(a), "TS": str(T), "cross_vector": [-x for x in cross]})
    return graph
