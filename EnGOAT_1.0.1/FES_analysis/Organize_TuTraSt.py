import logging
from collections import defaultdict

import numpy as np

from FES_analysis import data
from FES_analysis import get_process_cross_vector

logger = logging.getLogger("EnGOAT." + __name__.rsplit(".", 1)[-1])      #child of the "EnGOAT" logger (output.log, GUI)


def Organize_TuTraSt(state, level_max):
    """Organize the results of the grid exploration and convert them into EnGOAT_data form.

    1. Flag clusters touching the unit cell boundary
    2. Organize TS points into transition states
    3. Organize cluster families into tunnel systems and isolated groups (incl. processes)
    4. Relabel basins 1..N and build the EnGOAT_data dictionaries and the ID matrices

    Returns (EnGOAT_data_part, matrices_part, groups), where groups holds the tunnel system
    and isolated group information that is only needed during the run (directions etc.).
    """
    flag_boundary_clusters(state)
    Organize_transition_states(state)
    Organize_tunnel_systems(state, level_max)
    return TuTraSt_output(state)


def flag_boundary_clusters(state):
    """Identify clusters at the boundary of the unit cell"""
    Cluster_ID = np.array(state.Cluster_ID, dtype=np.int64).reshape(state.shape)
    border_IDs = set(np.unique(np.concatenate([
        Cluster_ID[0, :, :].ravel(), Cluster_ID[-1, :, :].ravel(),
        Cluster_ID[:, 0, :].ravel(), Cluster_ID[:, -1, :].ravel(),
        Cluster_ID[:, :, 0].ravel(), Cluster_ID[:, :, -1].ravel()])).tolist())
    border_IDs.discard(0)
    for ID in border_IDs:
        state.Cluster_list[ID - 1].boundary = True


def Organize_transition_states(state):
    """Group neighbouring TS points between the same pair of clusters into transition states,
    and fill the TS_ID matrix."""

    cluster_pair_map = defaultdict(list)                                #cluster pair -> list of TS points on the interface between the two clusters
    for TS_point in state.TS_point_list:
        cluster_pair_map[frozenset(TS_point.clusters)].append(TS_point)

    TS_ID = state.TS_ID
    E = state.E
    ID = 0
    for clusters, cluster_pair_interface in cluster_pair_map.items():
        position = {point.p: idx for idx, point in enumerate(cluster_pair_interface)}
        for point in cluster_pair_interface:
            if point.organized:
                continue
            ID += 1                                                     #Initiate a new transition state and assign points to it
            TS_points = [point.p]
            members = {point.p}
            point.organized = True
            point_index = 0
            while point_index < len(TS_points):
                q = TS_points[point_index]
                TS_ID[q] = ID
                new = sorted(position[n] for n in PBC3D_diagonal_neighbours(state, q)
                             if n in position and n not in members)
                for idx in new:                                         #Same order as the interface list
                    neighbour_point = cluster_pair_interface[idx]
                    TS_points.append(neighbour_point.p)
                    members.add(neighbour_point.p)
                    neighbour_point.organized = True
                point_index += 1
            E_min = min(E[q] for q in TS_points)
            state.Transition_state_list.append(data.Transition_state(ID, tuple(clusters), TS_points, E_min))


def PBC3D_diagonal_neighbours(state, p):
    """Flat indices of the 26 PBC neighbours (incl. diagonals) of point p"""
    Na, Nb, Nc = state.shape
    i, j, k = state.coordinates(p)
    neighbours = set()
    for dx in (-1, 0, 1):
        ni = ((i + dx) % Na) * Nb
        for dy in (-1, 0, 1):
            nij = (ni + (j + dy) % Nb) * Nc
            for dz in (-1, 0, 1):
                if dx == 0 and dy == 0 and dz == 0:
                    continue
                neighbours.add(nij + (k + dz) % Nc)
    return neighbours


def get_process_list(state, cluster_family):
    """All transitions cluster1 --TS--> cluster2 within a cluster family.
    Each process is a dictionary; processes are listed forward/backward per transition state."""

    transition_state_list = [TS for TS in state.Transition_state_list if set(TS.clusters) & cluster_family]
    TS_list = [TS.ID for TS in transition_state_list]

    TS_point_of = {point.p: point for point in state.TS_point_list}

    process_list = []
    for transition_state in transition_state_list:

        if -1 in transition_state.clusters:                             #Single cluster tunnel: crossing stored in the TS point
            cluster1 = state.Cluster_list[next(x for x in transition_state.clusters if x != -1) - 1]
            cluster2 = cluster1
            process_cross_vector = np.array(TS_point_of[transition_state.points[0]].cross_vector)
        else:
            cluster1 = state.Cluster_list[transition_state.clusters[0] - 1]
            cluster2 = state.Cluster_list[transition_state.clusters[1] - 1]

            if not (cluster1.boundary or cluster2.boundary):
                process_cross_vector = np.zeros(3, dtype=int)
            else:
                blocked = set()                                         #Other transition states between the same pair of clusters
                for transition_state_2 in transition_state_list:
                    if (cluster1.ID in transition_state_2.clusters and cluster2.ID in transition_state_2.clusters
                            and transition_state.ID != transition_state_2.ID):
                        blocked.update(transition_state_2.points)
                process_cross_vector = get_process_cross_vector.get_process_cross_vector(
                    cluster1.center, cluster2.center, (cluster1.ID, cluster2.ID, transition_state.ID),
                    state.Cluster_ID, state.shape, state.TS_ID, blocked)

        transition_state.Process_cross_vector = process_cross_vector
        if process_cross_vector is None:                                #Crossing not found: the transition state is kept,
            continue                                                    #but has no processes (warning in TuTraSt_output)

        process_list.append({"start": cluster1.ID, "end": cluster2.ID, "TS": transition_state.ID,
                             "dE": transition_state.E_min - cluster1.E_min, "cross_vector": process_cross_vector})
        process_list.append({"start": cluster2.ID, "end": cluster1.ID, "TS": transition_state.ID,
                             "dE": transition_state.E_min - cluster2.E_min, "cross_vector": -process_cross_vector})

    return process_list, TS_list


def Organize_tunnel_systems(state, level_max):
    """Sort cluster families into tunnel systems (at least one breakthrough) and isolated groups."""
    tunnel_ID = 1
    isolated_ID = 1
    for cluster_family in state.Cluster_families:
        family_tunnel_list = [tunnel for tunnel in state.Tunnel_set if tunnel.cluster in cluster_family]

        height = min(state.Cluster_list[ID - 1].E_min for ID in cluster_family)      #Lowest energy point of the group
        process_list, transition_state_list = get_process_list(state, cluster_family)

        if len(family_tunnel_list) == 0:
            state.Isolated_group_list.append(
                data.Group(isolated_ID, list(cluster_family), height, transition_state_list, process_list))
            isolated_ID += 1
            continue

        directions = set()                                              #Directions of the tunnel system
        for tunnel in family_tunnel_list:
            directions.add(tunnel.direction)
        directions = np.array(list(directions))
        direction_breakthroughs = np.zeros(len(directions))            #Level at which the breakthrough in a given direction first occurs
        direction_breakthroughs[:] = level_max
        for idx, direction in enumerate(directions):
            for tunnel in family_tunnel_list:
                if tuple(tunnel.direction) == tuple(direction):
                    if direction_breakthroughs[idx] > tunnel.level:
                        direction_breakthroughs[idx] = tunnel.level

        state.Tunnel_system_list.append(
            data.Group(tunnel_ID, list(cluster_family), height, transition_state_list, process_list,
                       directions, direction_breakthroughs))
        tunnel_ID += 1


def TuTraSt_output(state):
    """Convert the organized exploration results into EnGOAT_data dictionaries and ID matrices.
    Basins are relabelled 1..N here (in order of their original ID)."""

    active = [cluster for cluster in state.Cluster_list if cluster.active]
    new_ID = {cluster.ID: idx + 1 for idx, cluster in enumerate(active)}    #Old cluster ID -> new basin ID
    new_ID[-1] = -1
    new_ID[0] = 0

    # ID matrices
    lookup = np.zeros(len(state.Cluster_list) + 2, dtype=np.int64)    #Old ID -> new ID (index -1 -> -1)
    for old, new in new_ID.items():
        lookup[old] = new
    Cluster_ID = np.array(state.Cluster_ID, dtype=np.int64)
    TS_ID = np.array(state.TS_ID, dtype=np.int64)

    tunnel_lookup = np.zeros(len(state.Cluster_list) + 2, dtype=np.int64)   #Tunnel matrix includes TS points of the clusters
    for tunnel_system in state.Tunnel_system_list:
        tunnel_lookup[tunnel_system.cluster_family] = tunnel_system.ID
    Tunnel_ID = tunnel_lookup[Cluster_ID]

    Cluster_ID[TS_ID != 0] = -1                                         #TS points are marked with -1 in the basin matrix
    Basin_ID = lookup[Cluster_ID]

    matrices = {
        "Basin": state.matrix(Basin_ID),
        "TS": state.matrix(TS_ID),
        "Tunnel": state.matrix(Tunnel_ID),
    }

    # Basins
    basin_data = {}
    for cluster in active:
        basin_data[new_ID[cluster.ID]] = {"center": tuple(cluster.center), "E_min": cluster.E_min, **descriptor_placeholders()}

    # Transition states
    TS_data = {}
    for TS in state.Transition_state_list:
        if TS.clusters[1] == -1:                                        #Single cluster transition states connect a basin to itself
            basins = (new_ID[TS.clusters[0]], new_ID[TS.clusters[0]])
        elif TS.clusters[0] == -1:
            basins = (new_ID[TS.clusters[1]], new_ID[TS.clusters[1]])
        else:
            basins = (new_ID[TS.clusters[0]], new_ID[TS.clusters[1]])
        crossing_found = TS.Process_cross_vector is not None
        TS_data[TS.ID] = {"basins": basins,
                          "start_center": basin_data[basins[0]]["center"],
                          "end_center": basin_data[basins[1]]["center"],
                          "cross_vector": TS.Process_cross_vector.tolist() if crossing_found else [0, 0, 0],
                          "E_min": TS.E_min, **descriptor_placeholders()}
        if not crossing_found:                                          #see get_process_cross_vector: endpoint not reached
            TS_data[TS.ID]["crossing_unknown"] = True                   #(cross_vector [0, 0, 0] is only a placeholder)
            logger.warning(f"Transition state {TS.ID} between basins {basins[0]} and {basins[1]}: the periodic crossing "
                           f"of this transition could not be found. It is kept (volume, area), but left out of the "
                           f"minimum energy pathways and the kMC simulations.")

    # Tunnel systems and isolated groups (relabelled)
    groups = {"tunnel_systems": [], "isolated_groups": []}
    for key, group_list in (("tunnel_systems", state.Tunnel_system_list), ("isolated_groups", state.Isolated_group_list)):
        for group in group_list:
            group.cluster_family = [new_ID[ID] for ID in group.cluster_family]
            for process in group.process_list:
                process["start"] = new_ID[process["start"]]
                process["end"] = new_ID[process["end"]]
            groups[key].append(group)

    EnGOAT_data = {"basin_data": basin_data, "TS_data": TS_data}
    EnGOAT_data["tunnel_systems"] = {}
    for tunnel in groups["tunnel_systems"]:
        EnGOAT_data["tunnel_systems"][tunnel.ID] = {
            "basin_list": list(tunnel.cluster_family), "TS_list": list(tunnel.transition_state_list),
            "E_min": tunnel.height, "dimensionality": tunnel.dimension,
            **descriptor_placeholders(),
            "graph_network": graph_network(tunnel),
            "MEPs": {},
            "directions": tunnel.directions.tolist(),
            "direction_breakthroughs": tunnel.direction_breakthroughs.tolist(),
        }
    EnGOAT_data["isolated_groups"] = {}
    for iso in groups["isolated_groups"]:
        EnGOAT_data["isolated_groups"][iso.ID] = {
            "basin_list": list(iso.cluster_family), "TS_list": list(iso.transition_state_list),
            "E_min": iso.height,
            **descriptor_placeholders(),
        }

    for group_type in ("tunnel_systems", "isolated_groups"):
        for group_ID, group in EnGOAT_data[group_type].items():
            for B_ID in group["basin_list"]:
                basin_data[B_ID]["group_type"] = group_type.rstrip("s")
                basin_data[B_ID]["group_ID"] = group_ID
            for TS_ID_ in group["TS_list"]:
                TS_data[TS_ID_]["group_type"] = group_type.rstrip("s")
                TS_data[TS_ID_]["group_ID"] = group_ID

    return EnGOAT_data, matrices


def descriptor_placeholders():
    """Filled in by get_topological_descriptors"""
    return {"V": None, "A": None, "V_rel": None, "A_rel": None, "histogram": None, "V_B": None}


def graph_network(tunnel):
    """Graph network of a tunnel system: {basin: [processes starting in that basin]}"""
    graph = {}
    for cluster in tunnel.cluster_family:
        graph[str(cluster)] = [
            {"end_basin": str(process["end"]), "TS": str(process["TS"]), "cross_vector": list(process["cross_vector"])}
            for process in tunnel.process_list if process["start"] == cluster]
    return graph


def processes(EnGOAT_data, tunnel_ID):
    """Process list of a tunnel system, rebuilt from its graph network (works on loaded EnGOAT_data too)."""
    basin_data = EnGOAT_data["basin_data"]
    TS_data = EnGOAT_data["TS_data"]
    process_list = []
    for start, transitions in EnGOAT_data["tunnel_systems"][tunnel_ID]["graph_network"].items():
        start = int(start)
        for transition in transitions:
            end, TS = int(transition["end_basin"]), int(transition["TS"])
            process_list.append({"start": start, "end": end, "TS": TS,
                                 "dE": TS_data[TS]["E_min"] - basin_data[start]["E_min"],
                                 "cross_vector": np.array(transition["cross_vector"], dtype=np.int64),
                                 "start_point": np.array(basin_data[start]["center"], dtype=np.int64),
                                 "end_point": np.array(basin_data[end]["center"], dtype=np.int64)})
    return process_list
