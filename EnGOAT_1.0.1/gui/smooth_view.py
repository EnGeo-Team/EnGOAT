"""
Meshes of the "Smooth view" (basins, transition states) and of smooth isosurfaces.

    Basins and TS       Surface Nets of all basins and transition states together (FES_analysis/smooth_surfaces.py):
                        neighbouring objects share their interface, so they stay in contact. The same smoothing
                        gives V_smooth and A_smooth in EnGOAT_data.
    Isosurfaces         the same Surface Nets, of the points at or below the level (with their basin/TS labels,
                        so the highest isosurface is exactly the outer surface of the smoothed tunnel systems).

Like the volumetric view, the grids are tiled over the supercell and closed at its borders.
Coordinates: voxel (i, j, k) is at origin + i a + j b + k c (a, b, c = grid vectors), as in voxel_surface.
"""
import numpy as np
import pyvista as pv

from FES_analysis.smooth_surfaces import surface_net, object_labels


def to_cartesian(index_points, origin, grid_vectors):
    return np.asarray(origin, dtype=float) + np.asarray(index_points, dtype=float) @ np.asarray(grid_vectors, dtype=float)


def _polydata(points, quads):
    """PolyData of quads (vertex indices into points), triangulated, with the unused points removed"""
    if len(quads) == 0:
        return pv.PolyData()
    used, inverse = np.unique(quads.ravel(), return_inverse=True)
    quads = inverse.reshape(quads.shape)
    tri = np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
    faces = np.hstack([np.full((len(tri), 1), 3), tri]).ravel()
    return pv.PolyData(points[used], faces)


def object_meshes(basin_matrix, TS_matrix, supercell, origin, grid_vectors):
    """{"basins": {ID: PolyData}, "TS": {ID: PolyData}} (IDs as strings) of the smoothed objects in the supercell"""
    labels, offset = object_labels(np.tile(basin_matrix, supercell), np.tile(TS_matrix, supercell))
    net = surface_net(labels, periodic=False)

    # One point per vertex (not periodic: every vertex has one position)
    n_vertices = int(net["vertex"].max()) + 1 if len(net["vertex"]) else 0
    points = np.zeros((n_vertices, 3))
    points[net["vertex"].ravel()] = net["smooth"].reshape(-1, 3)
    points = to_cartesian(points, origin, grid_vectors)

    a, b = net["labels"][:, 0], net["labels"][:, 1]
    meshes = {"basins": {}, "TS": {}}
    for label in np.unique(net["labels"]):
        if label == 0:
            continue
        quads = np.concatenate([net["vertex"][a == label], net["vertex"][b == label][:, ::-1]])   #outward normals
        kind, ID = ("TS", label - offset) if label > offset else ("basins", label)
        meshes[kind][str(int(ID))] = _polydata(points, quads)
    return meshes


def isosurface_mesh(level, level_matrix, basin_matrix, TS_matrix, supercell, origin, grid_vectors):
    """Smooth isosurface of an energy level: the boundary of all points at or below the level, smoothed with the
    same Surface Nets as the basins and TS. The points keep their basin/TS labels (when the TuTraSt results are
    loaded), so the smoothing is the same as in the smooth view: the isosurface of the highest level is exactly
    the outer surface of the smoothed tunnel systems and isolated groups."""
    below = np.tile(np.asarray(level_matrix) <= level, supercell)
    if basin_matrix is not None and TS_matrix is not None:
        labels, _ = object_labels(np.tile(basin_matrix, supercell), np.tile(TS_matrix, supercell))
        labels = np.where(below, np.where(labels > 0, labels, labels.max() + 1), 0)    #+1: below the level, no object
    else:
        labels = below.astype(np.int64)
    net = surface_net(labels, periodic=False)

    n_vertices = int(net["vertex"].max()) + 1 if len(net["vertex"]) else 0
    points = np.zeros((n_vertices, 3))
    points[net["vertex"].ravel()] = net["smooth"].reshape(-1, 3)
    points = to_cartesian(points, origin, grid_vectors)
    a, b = net["labels"][:, 0], net["labels"][:, 1]
    outer = np.concatenate([net["vertex"][(a != 0) & (b == 0)], net["vertex"][(a == 0) & (b != 0)][:, ::-1]])
    return _polydata(points, outer)


def volume_area(entry):
    """(V, A, V_rel, smooth) of a basin, TS or group for display: the smoothed values (V_smooth, A_smooth) when the
    results have them, otherwise the voxel values (results of older EnGOAT versions)"""
    if "V_smooth" in entry and "A_smooth" in entry:
        V_UC = entry["V"] / entry["V_rel"] if entry.get("V_rel") else None
        V_rel = entry["V_smooth"] / V_UC if V_UC else entry.get("V_rel", 0.0)
        return entry["V_smooth"], entry["A_smooth"], V_rel, True
    return entry["V"], entry["A"], entry.get("V_rel", 0.0), False
