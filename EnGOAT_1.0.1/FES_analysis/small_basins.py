"""
Small basins (noise) after the flooding.

Basins of at most Small_basins grid points (not counting their transition state points) are usually noise of the energy grid: tiny dips on the wall of a larger
basin (e.g. where the statistics of a multi-particle histogram run out), or a few isolated points. They are removed
before the transition states and tunnel systems are organized (Organize_TuTraSt):

    appended    the basin is connected (transition state points) to a basin with a lower (or equal) minimum: it is
                combined with the one of those behind the lowest transition state point (as a COMBINE of
                grow_clusters: its points, transition state points, identity and breakthrough records go to that basin;
                the percolation of the group does not change)
    isolated    the basin is connected to no other basin: its points become unexplored (removed)

A small basin is kept when it matters for percolation or is a real minimum:
    - it is isolated, but has a breakthrough (a tunnel through the basin alone);
    - it touches the basin it would join across two different cell images (joining would make a tunnel);
    - all basins it is connected to have a higher minimum (a narrow, but real, site).
"""
from FES_analysis.grow_clusters import combine_clusters


def remove_small_basins(state, max_points):
    """Combine / remove the small basins of the state (see the module docstring). Returns (combined, removed)."""
    if not max_points or max_points < 1:
        return 0, 0

    def size(cluster):                                                  #basin points (without its transition state points)
        return sum(1 for p in cluster.points if state.TS_level[p] == 0)

    combined, removed = 0, 0
    small = sorted((cluster for cluster in state.Cluster_list if cluster.active and size(cluster) <= max_points),
                   key=lambda cluster: (-cluster.E_min, cluster.ID))   #from the highest (noise first)
    for cluster in small:
        if not cluster.active or size(cluster) > max_points:            #already absorbed / grown by an earlier step
            continue

        neighbours = {}                                                 #cluster ID -> lowest TS point energy to it
        for TS in state.TS_point_list:
            if cluster.ID in TS.clusters:
                for other in TS.clusters:
                    if other not in (cluster.ID, -1):
                        neighbours[other] = min(state.E[TS.p], neighbours.get(other, float("inf")))

        if not neighbours:
            if any(tunnel.cluster == cluster.ID for tunnel in state.Tunnel_set):
                continue                                                #a tunnel through the basin alone
            remove(state, cluster)
            removed += 1
            continue

        lower = [ID for ID in neighbours if state.Cluster_list[ID - 1].E_min <= cluster.E_min]
        if not lower:
            continue
        target = state.Cluster_list[min(lower, key=lambda ID: (neighbours[ID], ID)) - 1]
        crossings = contact_crossings(state, target, cluster)
        if len(crossings) != 1:                                         #joins two images of the target: a tunnel
            continue
        family = state.family_of[target.ID]
        combine_clusters(state, target, cluster, family, state.family_of[cluster.ID], crossings.pop(),
                         max(state.level[p] for p in cluster.points))
        combined += 1
    return combined, removed


def contact_crossings(state, target, cluster):
    """Crossings (as in grow_clusters) of every contact between a point of target and a point of cluster"""
    Na, Nb, Nc = state.shape
    NbNc = Nb * Nc
    Cluster_ID = state.Cluster_ID
    cross_i, cross_j, cross_k = state.cross_i, state.cross_j, state.cross_k
    crossings = set()
    for n in cluster.points:                                            #from each point of the small basin to the target
        i, rest = divmod(n, NbNc)
        j, k = divmod(rest, Nc)
        for p, step in (
            (n - i * NbNc + ((i + 1) % Na) * NbNc, (-1 if i == Na - 1 else 0, 0, 0)),
            (n - i * NbNc + ((i - 1) % Na) * NbNc, (1 if i == 0 else 0, 0, 0)),
            (n - j * Nc + ((j + 1) % Nb) * Nc, (0, -1 if j == Nb - 1 else 0, 0)),
            (n - j * Nc + ((j - 1) % Nb) * Nc, (0, 1 if j == 0 else 0, 0)),
            (n - k + (k + 1) % Nc, (0, 0, -1 if k == Nc - 1 else 0)),
            (n - k + (k - 1) % Nc, (0, 0, 1 if k == 0 else 0)),
        ):
            if Cluster_ID[p] == target.ID:                              #grown from p into n: n_c = cross(p) + (p -> n)
                crossings.add((cross_i[p] + step[0] - cross_i[n], cross_j[p] + step[1] - cross_j[n],
                               cross_k[p] + step[2] - cross_k[n]))
    return crossings


def remove(state, cluster):
    """The points of an isolated basin become unexplored; the basin, its family and its records are deleted"""
    points = set(cluster.points)
    for p in points:
        state.Cluster_ID[p] = 0
        state.Cluster_level[p] = 0
        state.TS_level[p] = 0
        state.cross_i[p] = state.cross_j[p] = state.cross_k[p] = 0
    cluster.active = False
    state.TS_point_list = [TS for TS in state.TS_point_list if TS.p not in points and cluster.ID not in TS.clusters]

    family = state.family_of.pop(cluster.ID, None)
    if family is not None:
        family.discard(cluster.ID)
        if not family:
            state.Cluster_families = [f for f in state.Cluster_families if f is not family]

    gone = {cluster.ID} | {ID for ID in state.absorbed_into if final(state, ID) == cluster.ID}
    state.family_merges = [m for m in state.family_merges if m[0] not in gone and m[1] not in gone]
    for ID in gone - {cluster.ID}:
        del state.absorbed_into[ID]
    cluster.points, cluster.boundary_flags = [], []


def final(state, ID):
    while ID in state.absorbed_into:
        ID = state.absorbed_into[ID]
    return ID
