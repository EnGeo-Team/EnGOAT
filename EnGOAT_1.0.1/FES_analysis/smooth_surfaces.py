"""
Smooth surfaces of labelled grid regions (basins, transition states, ...) with Surface Nets,
and the volume and surface area enclosed by them.

Why Surface Nets and not marching cubes of each object: marching cubes of each binary mask (or of a blurred
mask) gives every object its own surface, and neighbouring objects then overlap or leave gaps. Surface Nets
(the dual of marching cubes) works on all labels at once: every interface between two labels is ONE shared
surface, used by both objects (with opposite orientation), so basins and transition states stay in exact
contact after smoothing. Interfaces with the empty space (label 0) are surfaces too.

    voxel centres       integer indices (i, j, k); the label of a voxel is labels[i, j, k]
    dual cells          the cube between 8 neighbouring voxel centres; a cell whose 8 voxels have more than
                        one label gets one vertex, starting at its centre (= a corner of the voxels)
    faces               one quad for every pair of neighbouring voxels with different labels (a, b), between
                        the 4 cells around that pair; oriented with its normal from a to b
    smoothing           every vertex moves towards the mean of its neighbours (relaxation), but stays inside its
                        cell. Vertices on lines where 3 labels meet only follow neighbours on such lines,
                        vertices where 4 or more labels meet stay fixed, so junctions keep their shape.

Before smoothing, the faces are exactly the voxel faces (the "volumetric" surfaces). Volumes are therefore
computed exactly as the voxel volume plus the volume swept by every face while it was smoothed (a closed
prism per face), which also works for objects that cross the periodic boundaries. Areas are the sums of the
triangle areas.

Used by the engine (V_smooth, A_smooth in EnGOAT_data, periodic grid) and by the 3D view ("Smooth view",
smooth isosurfaces; the shown supercell, not periodic).
"""
import numpy as np

ITERATIONS = 20                 #Smoothing iterations
RELAXATION = 0.5                #Fraction of the way towards the neighbour mean per iteration
INFLATION = 0.05                #Taubin pass band (no shrinking): inflating step = -RELAXATION / (1 - INFLATION * RELAXATION)
EDGES = ((0, 1), (1, 2), (2, 3), (3, 0))
QUAD_CORNERS = ((-1, -1), (0, -1), (0, 0), (-1, 0))     #(u, v) offsets of the 4 cells around a voxel pair, counter-clockwise


def surface_net(labels, periodic=True, iterations=ITERATIONS, relaxation=RELAXATION):
    """Smoothed interfaces between all labels of a 3D integer array.

    periodic=True: the grid is periodic (unit cell). False: the array is surrounded by label 0 (the surfaces
    are closed at the borders, like the volumetric view of a supercell).

    Returns a dict with
        "smooth"    (F, 4, 3) quad corners after smoothing, in voxel index coordinates (voxel centres at integers),
                    unwrapped per face (the 4 corners of a face are next to each other)
        "voxel"     (F, 4, 3) the same corners before smoothing (the voxel faces)
        "labels"    (F, 2) labels (a, b) on both sides of each face; the normal points from a to b
        "vertex"    (F, 4) vertex index of each corner (corners of different faces in the same cell share it)
    """
    L = np.asarray(labels)
    if not periodic:
        L = np.pad(L, 1, constant_values=0)
    shape = np.array(L.shape)
    n_cells = shape if periodic else shape - 1

    corners, face_labels = [], []
    for d in range(3):
        u, v = (d + 1) % 3, (d + 2) % 3
        if periodic:
            other = np.roll(L, -1, axis=d)
            p = np.argwhere(L != other)
            a, b = L[tuple(p.T)], other[tuple(p.T)]
        else:
            first = np.take(L, np.arange(shape[d] - 1), axis=d)
            second = np.take(L, np.arange(1, shape[d]), axis=d)
            p = np.argwhere(first != second)
            a, b = first[tuple(p.T)], second[tuple(p.T)]
        cells = np.repeat(p[:, None, :], 4, axis=1)                     #(n, 4, 3) unwrapped cell indices
        for corner, (du, dv) in enumerate(QUAD_CORNERS):
            cells[:, corner, u] += du
            cells[:, corner, v] += dv
        corners.append(cells)
        face_labels.append(np.stack([a, b], axis=1))

    if not corners or sum(len(c) for c in corners) == 0:
        empty = np.zeros((0, 4, 3))
        return {"smooth": empty, "voxel": empty, "labels": np.zeros((0, 2), dtype=L.dtype),
                "vertex": np.zeros((0, 4), dtype=np.int64)}

    cells = np.concatenate(corners)                                     #(F, 4, 3)
    face_labels = np.concatenate(face_labels)
    wrapped = cells % n_cells if periodic else cells
    flat = (wrapped[..., 0] * n_cells[1] + wrapped[..., 1]) * n_cells[2] + wrapped[..., 2]
    cell_ids, vertex = np.unique(flat.ravel(), return_inverse=True)
    vertex = vertex.reshape(flat.shape)
    n_vertices = len(cell_ids)

    # Number of different labels around each vertex (its 8 voxels)
    ci = np.stack(np.unravel_index(cell_ids, n_cells), axis=1)
    around = np.stack([L[tuple(((ci + np.array([x, y, z])) % shape).T)]
                       for x in (0, 1) for y in (0, 1) for z in (0, 1)], axis=1)
    around.sort(axis=1)
    n_labels = 1 + np.count_nonzero(np.diff(around, axis=1), axis=1)

    # Mesh edges (both directions) with the cell offset from the first to the second vertex
    src = np.concatenate([vertex[:, i] for i, j in EDGES] + [vertex[:, j] for i, j in EDGES])
    dst = np.concatenate([vertex[:, j] for i, j in EDGES] + [vertex[:, i] for i, j in EDGES])
    delta = np.concatenate([cells[:, j] - cells[:, i] for i, j in EDGES] + [cells[:, i] - cells[:, j] for i, j in EDGES])
    _, unique_edges = np.unique(src * n_vertices + dst, return_index=True)
    src, dst, delta = src[unique_edges], dst[unique_edges], delta[unique_edges].astype(float)

    # Junction lines (3 labels) follow only junction neighbours; points where 4+ labels meet stay fixed
    use = np.where(n_labels[src] >= 3, n_labels[dst] >= 3, True) & (n_labels[src] < 4)
    src, dst, delta = src[use], dst[use], delta[use]
    count = np.bincount(src, minlength=n_vertices).astype(float)
    moving = count > 0

    offset = np.zeros((n_vertices, 3))                                  #vertex position relative to its cell centre
    for step in range(2 * iterations):                                  #Taubin smoothing: shrink, then inflate
        factor = relaxation if step % 2 == 0 else -relaxation / (1 - INFLATION * relaxation)
        target = np.zeros((n_vertices, 3))
        for axis in range(3):
            target[:, axis] = np.bincount(src, weights=offset[dst, axis] + delta[:, axis], minlength=n_vertices)
        target[moving] /= count[moving, None]
        offset[moving] += factor * (target[moving] - offset[moving])
        np.clip(offset, -0.5, 0.5, out=offset)                          #stay inside the cell

    shift = 0.5 if periodic else -0.5                                   #cell centre in voxel coordinates (padding removed)
    voxel = cells + shift
    smooth = voxel + offset[vertex]
    return {"smooth": smooth, "voxel": voxel.astype(float), "labels": face_labels, "vertex": vertex}


def triangles(quads):
    """(F, 4, 3) quads -> (2F, 3, 3) triangles (same diagonal for both objects of a shared face)"""
    return np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])


def face_areas(net, vectors):
    """Area of every smoothed face in A^2 (vectors: rows = voxel vectors a, b, c)"""
    q = net["smooth"] @ np.asarray(vectors, dtype=float)
    t1 = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])
    t2 = np.cross(q[:, 2] - q[:, 0], q[:, 3] - q[:, 0])
    return 0.5 * (np.linalg.norm(t1, axis=1) + np.linalg.norm(t2, axis=1))


def face_volume_changes(net):
    """Volume (in voxel units) swept by every face while smoothing: positive where the face moved along its normal,
    i.e. a gain for label a and a loss for label b. Each face gives a closed prism: the smoothed quad, the reversed
    voxel quad and 4 side faces. The diagonal of a side face is chosen by vertex index, so neighbouring prisms use
    the same side triangles and the sum is exact."""
    P0, P1, vid = net["voxel"], net["smooth"], net["vertex"]
    ref = P0.mean(axis=1, keepdims=True)                                #local origin (any point gives the same closed volume)
    P0, P1 = P0 - ref, P1 - ref

    def tri(a, b, c):
        return np.einsum("ij,ij->i", a, np.cross(b, c)) / 6.0

    V = tri(P1[:, 0], P1[:, 1], P1[:, 2]) + tri(P1[:, 0], P1[:, 2], P1[:, 3])      #smoothed quad
    V += tri(P0[:, 0], P0[:, 2], P0[:, 1]) + tri(P0[:, 0], P0[:, 3], P0[:, 2])     #voxel quad, reversed
    for i, j in EDGES:
        first = vid[:, i] < vid[:, j]
        a0, b0, a1, b1 = P0[:, i], P0[:, j], P1[:, i], P1[:, j]
        V += np.where(first, tri(a0, b0, b1) + tri(a0, b1, a1), tri(a0, b0, a1) + tri(b0, b1, a1))
    return V


def measures(net, voxel_counts, vectors, group_of=None):
    """Smoothed volume (A^3) and surface area (A^2) of every label, or of groups of labels.

    voxel_counts    {label: number of voxels}
    group_of        optional {label: group}; faces between labels of the same group are inside the group
    Returns {label or group: (V, A)} (label 0 / group None = empty space is left out)."""
    vectors = np.asarray(vectors, dtype=float)
    V_voxel = abs(np.linalg.det(vectors))
    area = face_areas(net, vectors)
    dV = face_volume_changes(net) * V_voxel
    a, b = net["labels"][:, 0], net["labels"][:, 1]

    if group_of is None:
        key_a, key_b = a, b
        keys = [label for label in voxel_counts if label != 0]
        volume = {label: voxel_counts[label] * V_voxel for label in keys}
    else:
        names = sorted({g for g in group_of.values() if g is not None})
        index = {g: n for n, g in enumerate(names)}
        group_index = {label: index[g] for label, g in group_of.items() if g is not None}
        lookup = np.vectorize(lambda label: group_index.get(int(label), -1), otypes=[np.int64])
        key_a, key_b = lookup(a), lookup(b)
        inside = key_a != key_b
        key_a, key_b, area, dV = key_a[inside], key_b[inside], area[inside], dV[inside]
        keys = list(range(len(names)))
        volume = {n: 0.0 for n in keys}
        for label, count in voxel_counts.items():
            if label in group_index:
                volume[group_index[label]] += count * V_voxel

    results = {}
    for key in keys:
        side_a, side_b = key_a == key, key_b == key
        V = volume[key] + dV[side_a].sum() - dV[side_b].sum()
        A = area[side_a].sum() + area[side_b].sum()
        results[key] = (float(V), float(A))

    if group_of is not None:
        results = {names[n]: value for n, value in results.items()}
    return results


def object_labels(basin_matrix, TS_matrix):
    """One label field for basins and transition states: basin ID, TS ID + offset, 0 elsewhere.
    Returns (labels, offset)."""
    B = np.asarray(basin_matrix)
    T = np.asarray(TS_matrix)
    offset = int(max(B.max(), 0))
    labels = np.where(T > 0, T + offset, np.where(B > 0, B, 0))
    return labels, offset


def add_smooth_descriptors(EnGOAT_data, matrices, iterations=ITERATIONS):
    """Adds V_smooth and A_smooth (volume A^3, surface area A^2 of the smoothed surfaces) to every basin,
    transition state, tunnel system and isolated group, and V_tot/V_acc/A_tot/A_acc _smooth to the unit cell.
    The voxel values (V, A) are unchanged."""
    from FES_analysis import data

    vectors = data.grid_info(EnGOAT_data)["vectors"]
    labels, offset = object_labels(matrices["Basin"], matrices["TS"])
    net = surface_net(labels, periodic=True, iterations=iterations)
    IDs, counts = np.unique(labels, return_counts=True)
    voxel_counts = {int(ID): int(n) for ID, n in zip(IDs, counts)}

    per_label = measures(net, voxel_counts, vectors)
    for ID, entry in EnGOAT_data["basin_data"].items():
        entry["V_smooth"], entry["A_smooth"] = per_label.get(int(ID), (0.0, 0.0))
    for ID, entry in EnGOAT_data["TS_data"].items():
        entry["V_smooth"], entry["A_smooth"] = per_label.get(int(ID) + offset, (0.0, 0.0))

    unit_cell = EnGOAT_data["unit_cell"]
    totals = {"V_tot_smooth": 0.0, "A_tot_smooth": 0.0, "V_acc_smooth": 0.0, "A_acc_smooth": 0.0}
    for group_type in ("tunnel_systems", "isolated_groups"):
        group_of = {}
        for group_ID, group in EnGOAT_data[group_type].items():
            for ID in group["basin_list"]:
                group_of[int(ID)] = group_ID
            for ID in group["TS_list"]:
                group_of[int(ID) + offset] = group_ID
        per_group = measures(net, voxel_counts, vectors, group_of) if group_of else {}
        for group_ID, group in EnGOAT_data[group_type].items():
            group["V_smooth"], group["A_smooth"] = per_group.get(group_ID, (0.0, 0.0))
            totals["V_tot_smooth"] += group["V_smooth"]
            totals["A_tot_smooth"] += group["A_smooth"]
            if group_type == "tunnel_systems":
                totals["V_acc_smooth"] += group["V_smooth"]
                totals["A_acc_smooth"] += group["A_smooth"]
    unit_cell.update(totals)
    return EnGOAT_data
