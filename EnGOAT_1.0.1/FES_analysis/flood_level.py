"""
Energy-ordered flooding of one energy level (EnGOAT 4.1). EnGOAT 4.0 grew the clusters breadth-first, in the order
they reached the points, so that two clusters could meet below the saddle between them when the energy step was coarse.

All points of the level (and earlier points that are still unexplored) are taken in the order of their energy
(a priority flood, i.e. the exact watershed of the grid). Each point p, when its turn comes:

    no explored neighbour           p is a local minimum: it starts a new cluster
    only TS neighbours              p stays unexplored for now (TS points do not grow); it is taken up again as
                                    soon as one of its neighbours joins a cluster (and as before, points that are
                                    never reached are assigned at the end, grow_clusters.assign_remaining_points)
    neighbours in a cluster         p joins the cluster of its lowest energy (non-TS) neighbour, and its six
                                    neighbours are examined exactly as before (grow_clusters):
                                      - another point of the same cluster reached across the cell boundary:
                                        a breakthrough (tunnel), with a TS point if its barrier exceeds E_threshold
                                      - a point of another cluster: COMBINE (dE < E_threshold) or MERGE (a TS point)
                                    E_threshold: TuTraSt "E_threshold", by default the energy step

Because the points come in the order of their energy, two clusters first touch at the lowest point where they meet,
i.e. at the saddle between them, whatever the energy step. The transition states (their points and energies) and
everything that depends on them (barriers, merge trees, kMC rates) therefore no longer depend on how the energy
levels cut the range of energies. The levels themselves are unchanged: every point gets the level at which it was
explored (Cluster_level, TS_level), so levels.py, the breakthrough levels and the flooding table work as before.

When two clusters COMBINE, the one with the higher minimum is absorbed by the one with the lower minimum (an existing
cluster absorbs a new one that it meets within the same level, as when it grew into it before).
"""
import heapq
import logging

from FES_analysis import data
from FES_analysis.grow_clusters import add_tunnel, combine_clusters, merge_clusters

logger = logging.getLogger("EnGOAT." + __name__.rsplit(".", 1)[-1])      #child of the "EnGOAT" logger (output.log, GUI)


def neighbours_of(p, shape):
    """The six periodic neighbours of p: (flat index, crossing from p to the neighbour)"""
    Na, Nb, Nc = shape
    NbNc = Nb * Nc
    i, rest = divmod(p, NbNc)
    j, k = divmod(rest, Nc)
    return (
        (p - i * NbNc + ((i + 1) % Na) * NbNc, (1 if i == Na - 1 else 0, 0, 0)),
        (p - i * NbNc + ((i - 1) % Na) * NbNc, (-1 if i == 0 else 0, 0, 0)),
        (p - j * Nc + ((j + 1) % Nb) * Nc, (0, 1 if j == Nb - 1 else 0, 0)),
        (p - j * Nc + ((j - 1) % Nb) * Nc, (0, -1 if j == 0 else 0, 0)),
        (p - k + (k + 1) % Nc, (0, 0, 1 if k == Nc - 1 else 0)),
        (p - k + (k - 1) % Nc, (0, 0, -1 if k == 0 else 0)),
    )


def flood_level(state, level, E_threshold, candidates):
    """Explore all points of the current level in the order of their energy (see the module docstring).
    E_threshold: barrier below which two clusters are combined, and above which a breakthrough within one cluster gets
    a TS point (TuTraSt "E_threshold"; by default the energy step).
    candidates: the points of this level (flat indices); the points of earlier levels that are still unexplored
    (only TS neighbours) are kept in state.pending."""
    E = state.E
    level_matrix = state.level
    Cluster_level, Cluster_ID, TS_level = state.Cluster_level, state.Cluster_ID, state.TS_level

    pending = getattr(state, "pending", None)
    if pending is None:
        pending = state.pending = set()

    heap = [(E[p], p) for p in candidates if Cluster_level[p] == 0]
    heap += [(E[p], p) for p in pending if Cluster_level[p] == 0]
    heapq.heapify(heap)
    pending.clear()

    while True:
        if not heap:                                                    #A waiting point can have got a cluster neighbour
            heap = [(E[p], p) for p in pending if Cluster_level[p] == 0 and has_source(state, p)]   #(a TS point removed)
            if not heap:
                break
            heapq.heapify(heap)
            pending.difference_update(p for _, p in heap)
        _, p = heapq.heappop(heap)
        if Cluster_level[p] != 0:                                       #Explored in the meantime
            continue
        neighbours = neighbours_of(p, state.shape)

        # Where does p go: its lowest energy non-TS explored neighbour
        source = None
        explored = False
        for n, step in neighbours:
            if Cluster_level[n] == 0:
                continue
            explored = True
            if TS_level[n] == 0 and (source is None or (E[n], n) < (E[source[0]], source[0])):
                source = (n, step)

        if source is None:
            if explored:                                                #Only TS neighbours: wait (TS points do not grow)
                pending.add(p)
                continue
            new_cluster(state, p, level)
        else:
            join_cluster(state, p, source, level)
            examine_neighbours(state, p, neighbours, level, E_threshold)

        for n, _ in neighbours:                                         #The neighbours of p get their turn
            if Cluster_level[n] == 0 and level_matrix[n] <= level:
                heapq.heappush(heap, (E[n], n))
                pending.discard(n)

    state.total_breakthrough_dimension = [1 if x != 0 else 0 for x in state.total_breakthrough_dimension]


def has_source(state, p):
    """p has an explored neighbour that is not a TS point"""
    return any(state.Cluster_level[n] != 0 and state.TS_level[n] == 0 for n, _ in neighbours_of(p, state.shape))


def new_cluster(state, p, level):
    """A new cluster at the local minimum p"""
    state.N_clusters = len(state.Cluster_list) + 1
    cluster_id = state.N_clusters
    state.Cluster_level[p] = level
    state.Cluster_ID[p] = cluster_id
    cluster = data.Cluster(cluster_id, [p], [1], state.E[p], state.coordinates(p))
    state.Cluster_list.append(cluster)
    family = {cluster_id}
    state.Cluster_families.append(family)
    state.family_of[cluster_id] = family


def join_cluster(state, p, source, level):
    """p joins the cluster of its neighbour source = (n, crossing from p to n)"""
    n, step = source
    c_ID = state.Cluster_ID[n]
    state.Cluster_level[p] = level
    state.Cluster_ID[p] = c_ID
    state.cross_i[p] = state.cross_i[n] - step[0]
    state.cross_j[p] = state.cross_j[n] - step[1]
    state.cross_k[p] = state.cross_k[n] - step[2]
    cluster = state.Cluster_list[c_ID - 1]
    cluster.points.append(p)
    cluster.boundary_flags.append(1)
    if state.E[p] < cluster.E_min:                                      #(a point left over from an earlier level)
        cluster.E_min = state.E[p]
        cluster.center = state.coordinates(p)


def examine_neighbours(state, p, neighbours, level, E_threshold):
    """The explored neighbours of p (which has just joined a cluster): breakthroughs, COMBINE or MERGE, with the
    rules of grow_clusters.grow_clusters"""
    E = state.E
    Cluster_level, Cluster_ID, TS_level = state.Cluster_level, state.Cluster_ID, state.TS_level
    cross_i, cross_j, cross_k = state.cross_i, state.cross_j, state.cross_k

    for n, step in neighbours:
        if TS_level[p] != 0:                                            #p became a TS point: it does not grow further
            return
        if Cluster_level[n] == 0:
            continue
        c_ID = Cluster_ID[p]
        current_cluster = state.Cluster_list[c_ID - 1]
        crossing = (cross_i[p] + step[0] - cross_i[n], cross_j[p] + step[1] - cross_j[n],
                    cross_k[p] + step[2] - cross_k[n])

        if Cluster_ID[n] == c_ID:
            """The neighbour belongs to the same cluster: if it was reached across the boundary, there is a tunnel"""
            if crossing == (0, 0, 0):
                continue
            tunnel_direction = (abs(crossing[0]), abs(crossing[1]), abs(crossing[2]))
            add_tunnel(state, tunnel_direction, c_ID, level)
            if TS_level[n] == 0 and TS_level[p] == 0:
                if E[n] - current_cluster.E_min > E_threshold or E[p] - current_cluster.E_min > E_threshold:
                    q = n if E[n] >= E[p] else p                        #The higher of the two points becomes the TS point
                    TS_level[q] = state.level[q]
                    state.TS_point_list.append(data.TS_point(q, c_ID, -1, crossing))
                elif tunnel_direction not in state.zero_barrier_warnings:
                    state.zero_barrier_warnings.add(tunnel_direction)
                    logger.warning(f"Zero energy barrier tunnel found! Infinite diffusion in {tunnel_direction} direction!")
            continue

        """The neighbour belongs to another cluster: COMBINE (dE < E_threshold) or MERGE (dE >= E_threshold)"""
        neighbour_cluster = state.Cluster_list[Cluster_ID[n] - 1]
        E_max_min = max(current_cluster.E_min, neighbour_cluster.E_min)
        dE = max(E[n] - E_max_min, E[p] - E_max_min)
        current_family = state.family_of[c_ID]
        neighbour_family = state.family_of[neighbour_cluster.ID]

        if dE < E_threshold:
            if neighbour_cluster.E_min <= current_cluster.E_min:        #The cluster with the lower minimum stays
                combine_clusters(state, neighbour_cluster, current_cluster, neighbour_family, current_family,
                                 (-crossing[0], -crossing[1], -crossing[2]), level)
            else:
                combine_clusters(state, current_cluster, neighbour_cluster, current_family, neighbour_family,
                                 crossing, level)
        else:
            merge_clusters(state, current_cluster, neighbour_cluster, current_family, neighbour_family,
                           crossing, level, n, p)
