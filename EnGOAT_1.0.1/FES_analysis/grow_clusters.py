"""
The operations of the flooding (FES_analysis/flood_level.py explores each level in the order of the energies):

    assign_remaining_points     points that the exploration never reached (after the last level)
    add_tunnel                  a breakthrough (tunnel) of a cluster
    combine_clusters            two clusters become one (barrier below the energy step)
    merge_clusters              two clusters keep their identity, separated by a TS point
    add_TS_point                the TS point between two merging clusters
"""
from FES_analysis import data


def assign_remaining_points(state, last_level):
    """Assign unexplored points at or below last_level that the exploration never reached.

    Such points are only surrounded by TS points (which do not grow), points above the cutoff and
    other such points. Each one joins its lowest energy explored neighbour: the cluster of that
    neighbour, or its transition state if the neighbour is a TS point. Repeated until nothing changes.
    Returns the number of assigned points."""
    Na, Nb, Nc = state.shape
    NbNc = Nb * Nc
    E = state.E
    level_matrix = state.level
    Cluster_level, Cluster_ID, TS_level = state.Cluster_level, state.Cluster_ID, state.TS_level
    cross_i, cross_j, cross_k = state.cross_i, state.cross_j, state.cross_k

    remaining = [p for p in range(len(level_matrix)) if Cluster_level[p] == 0 and level_matrix[p] <= last_level]
    remaining.sort(key=lambda p: (level_matrix[p], p))
    TS_point_of = {point.p: point for point in state.TS_point_list}

    assigned = 0
    changed = True
    while remaining and changed:
        changed = False
        still_remaining = []
        for p in remaining:
            i, rest = divmod(p, NbNc)
            j, k = divmod(rest, Nc)
            neighbours = (                                              #(flat index, crossing from the neighbour to p)
                (p - i * NbNc + ((i + 1) % Na) * NbNc, (-1 if i == Na - 1 else 0, 0, 0)),
                (p - i * NbNc + ((i - 1) % Na) * NbNc, (1 if i == 0 else 0, 0, 0)),
                (p - j * Nc + ((j + 1) % Nb) * Nc, (0, -1 if j == Nb - 1 else 0, 0)),
                (p - j * Nc + ((j - 1) % Nb) * Nc, (0, 1 if j == 0 else 0, 0)),
                (p - k + (k + 1) % Nc, (0, 0, -1 if k == Nc - 1 else 0)),
                (p - k + (k - 1) % Nc, (0, 0, 1 if k == 0 else 0)),
            )
            best = None
            for n, step in neighbours:
                if Cluster_level[n] != 0 and (best is None or E[n] < E[best[0]]):
                    best = (n, step)
            if best is None:
                still_remaining.append(p)
                continue

            n, step = best
            Cluster_level[p] = level_matrix[p]
            Cluster_ID[p] = Cluster_ID[n]
            cross_i[p] = cross_i[n] + step[0]
            cross_j[p] = cross_j[n] + step[1]
            cross_k[p] = cross_k[n] + step[2]
            cluster = state.Cluster_list[Cluster_ID[n] - 1]
            cluster.points.append(p)
            cluster.boundary_flags.append(0)
            if TS_level[n] != 0 and n in TS_point_of:                  #Neighbour is a TS point: p becomes part of the same transition state
                TS_level[p] = level_matrix[p]
                point = data.TS_point(p, 0, 0, TS_point_of[n].cross_vector)
                point.clusters = set(TS_point_of[n].clusters)
                state.TS_point_list.append(point)
                TS_point_of[p] = point
            assigned += 1
            changed = True
        remaining = still_remaining
    return assigned


def add_tunnel(state, tunnel_direction, cluster_ID, level):
    state.Tunnel_set.add(data.Tunnel(tunnel_direction, cluster_ID, level))
    tbd = state.total_breakthrough_dimension
    tbd[0] += tunnel_direction[0]
    tbd[1] += tunnel_direction[1]
    tbd[2] += tunnel_direction[2]


def shift_crossing(state, points, crossing):
    """Shift the crossing information of points (as if they had been grown from the current cluster origin)"""
    if crossing == (0, 0, 0):
        return
    di, dj, dk = crossing
    cross_i, cross_j, cross_k = state.cross_i, state.cross_j, state.cross_k
    for q in points:
        cross_i[q] += di
        cross_j[q] += dj
        cross_k[q] += dk


def combine_clusters(state, current_cluster, neighbour_cluster, current_cluster_family, neighbour_cluster_family,
                     crossing, level):
    """The two clusters become one: the neighbour cluster is absorbed by the current cluster."""
    c_ID, n_ID = current_cluster.ID, neighbour_cluster.ID

    if current_cluster_family == neighbour_cluster_family:
        """Same cluster family: check the crossing information for possible tunnels"""
        if crossing != (0, 0, 0):
            add_tunnel(state, (abs(crossing[0]), abs(crossing[1]), abs(crossing[2])), c_ID, level)
        shift_crossing(state, neighbour_cluster.points, crossing)
        absorb(state, current_cluster, neighbour_cluster)
        current_cluster_family.discard(n_ID)
        del state.family_of[n_ID]

        for tunnel in state.Tunnel_set:
            if tunnel.cluster == n_ID:
                tunnel.cluster = c_ID

    else:
        """Different cluster families: a tunnel is impossible. Update the crossing information of the
        neighbour's cluster family as if it had been grown from the current cluster origin"""
        if crossing != (0, 0, 0):
            for combining_cluster in neighbour_cluster_family:
                shift_crossing(state, state.Cluster_list[combining_cluster - 1].points, crossing)
        absorb(state, current_cluster, neighbour_cluster)
        state.family_merges.append((c_ID, n_ID, level))

        merged_cluster_family = current_cluster_family | neighbour_cluster_family
        state.Cluster_families.remove(current_cluster_family)
        state.Cluster_families.remove(neighbour_cluster_family)
        merged_cluster_family.discard(n_ID)
        state.Cluster_families.append(merged_cluster_family)
        del state.family_of[n_ID]
        for ID in merged_cluster_family:
            state.family_of[ID] = merged_cluster_family

    """Update the transition state points: replace the absorbed cluster ID, and delete TS points that now separate a cluster from itself"""
    TS_level = state.TS_level
    kept = []
    for TS in state.TS_point_list:
        if n_ID in TS.clusters:
            TS.clusters.remove(n_ID)
            TS.clusters.add(c_ID)
        if len(TS.clusters) == 1:
            TS_level[TS.p] = 0
        else:
            kept.append(TS)
    state.TS_point_list = kept

    for tunnel in state.Tunnel_set:
        if tunnel.cluster == n_ID:
            tunnel.cluster = c_ID


def absorb(state, current_cluster, neighbour_cluster):
    """Move all points of neighbour_cluster to current_cluster and deactivate it"""
    Cluster_ID = state.Cluster_ID
    c_ID = current_cluster.ID
    for q in neighbour_cluster.points:
        Cluster_ID[q] = c_ID
    current_cluster.points.extend(neighbour_cluster.points)
    current_cluster.boundary_flags.extend(neighbour_cluster.boundary_flags)
    neighbour_cluster.active = False
    state.absorbed_into[neighbour_cluster.ID] = c_ID
    if current_cluster.E_min > neighbour_cluster.E_min:                 #Update the minimum energy and the center of the combined cluster
        current_cluster.E_min = neighbour_cluster.E_min
        current_cluster.center = neighbour_cluster.center


def merge_clusters(state, current_cluster, neighbour_cluster, current_cluster_family, neighbour_cluster_family,
                   crossing, level, n, p):
    """The two clusters keep their identity but join a common cluster family; a TS point separates them."""
    c_ID, n_ID = current_cluster.ID, neighbour_cluster.ID

    if current_cluster_family == neighbour_cluster_family:
        """Same cluster family: check the crossing information for possible tunnels"""
        if crossing != (0, 0, 0):
            add_tunnel(state, (abs(crossing[0]), abs(crossing[1]), abs(crossing[2])), c_ID, level)
        add_TS_point(state, n, p, c_ID, n_ID)

    else:
        """Different cluster families: a tunnel is impossible. Merge the families and update the crossing
        information of the neighbour's family as if it had been grown from the current cluster origin"""
        merged_cluster_family = current_cluster_family | neighbour_cluster_family
        state.Cluster_families.remove(current_cluster_family)
        state.Cluster_families.remove(neighbour_cluster_family)
        state.Cluster_families.append(merged_cluster_family)
        for ID in merged_cluster_family:
            state.family_of[ID] = merged_cluster_family
        state.family_merges.append((c_ID, n_ID, level))

        add_TS_point(state, n, p, c_ID, n_ID)

        if crossing != (0, 0, 0):
            for merging_cluster in neighbour_cluster_family:
                shift_crossing(state, state.Cluster_list[merging_cluster - 1].points, crossing)


def add_TS_point(state, n, p, c_ID, n_ID):
    """Identify the TS point between two merging clusters: the higher energy one of the current point p and its neighbour n"""
    TS_level = state.TS_level
    if TS_level[n] == 0 and TS_level[p] == 0:
        E = state.E
        if E[n] >= E[p]:
            TS_level[n] = state.level[n]
            state.TS_point_list.append(data.TS_point(n, c_ID, n_ID))
        else:
            TS_level[p] = state.level[p]
            state.TS_point_list.append(data.TS_point(p, c_ID, n_ID))
