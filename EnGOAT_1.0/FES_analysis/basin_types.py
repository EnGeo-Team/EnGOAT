"""
Basin types: basins that are equivalent by the symmetry of the structure.

The space group comes from the atoms (FES_analysis/symmetry.py); only the operations that map the grid onto itself and
match the energies are used (as for Apply symmetry). Each operation maps every point of a basin A onto an image
point; A is equivalent to the basin B that holds most of its images when the image of A and B overlap well:

    overlap = (images of A inside B) / max(points of A, points of B)  >=  MIN_OVERLAP

The larger of the two basins in the denominator: a small basin that maps into a part of a large one is not equivalent
to it (sizes must match too). Equivalent basins are joined (union-find): a type is a set of basins that symmetry maps
onto each other.

    types     [{"ID", "basins": [basin IDs], "E_min", "V"}], sorted by the energy of their lowest basin
              (types of one basin: no symmetry found, or a basin on its own)
"""
import logging

import numpy as np

from FES_analysis import symmetry

logger = logging.getLogger("EnGOAT.basin_types")

MIN_OVERLAP = 0.5               #overlap of a basin's image with the other basin, relative to the larger of the two


def basin_types(atoms, metadata, Energy_matrix, Basin_matrix, basin_data, symprec=symmetry.SYMPREC):
    """Types of the basins of Basin_matrix (final basin IDs). Returns (types, symbol of the space group or None)."""
    B = np.asarray(Basin_matrix).ravel()
    IDs = sorted(int(ID) for ID in basin_data)
    parent = {ID: ID for ID in IDs}

    def find(ID):
        while parent[ID] != ID:
            parent[ID] = parent[parent[ID]]
            ID = parent[ID]
        return ID

    symbol = None
    try:
        shape = tuple(int(n) for n in metadata["grid_shape"])
        vectors = np.asarray(metadata["grid_vectors"], dtype=float)
        cell = vectors * np.array(shape, dtype=float)[:, None]
        symbol, _, ops = symmetry.space_group(atoms, cell, symprec)
        origin_frac = np.linalg.solve(cell.T, np.asarray(metadata["origin"], dtype=float))
        E = np.asarray(Energy_matrix, dtype=float).ravel()
        maps, _ = symmetry.grid_maps(shape, ops, origin_frac)
        rms = symmetry.consistency(E, maps)
        E_low = E[E <= E.min() + symmetry.CONSISTENCY_WINDOW]
        tolerance = max(symmetry.OP_TOLERANCE, symmetry.OP_RELATIVE * float(E_low.std()))
        maps = [m for m, r in zip(maps, rms) if r <= tolerance]
    except Exception as error:
        logger.warning(f"Basin types: no symmetry used, it could not be determined ({error.__class__.__name__}: {error}).")
        maps = []

    points = {ID: np.flatnonzero(B == ID) for ID in IDs}
    for m in maps:
        for ID, index in points.items():
            if index.size == 0:
                continue
            images = B[m[index]]
            images = images[images > 0]
            if images.size == 0:
                continue
            labels, counts = np.unique(images, return_counts=True)
            best = int(np.argmax(counts))
            other = int(labels[best])
            if other in parent and counts[best] >= MIN_OVERLAP * max(index.size, points[other].size):
                a, b = find(ID), find(other)
                if a != b:
                    parent[max(a, b)] = min(a, b)

    groups = {}
    for ID in IDs:
        groups.setdefault(find(ID), []).append(ID)

    def E_min(ID):
        return float(basin_data[ID]["E_min"] if ID in basin_data else basin_data[str(ID)]["E_min"])

    def V(ID):
        data = basin_data[ID] if ID in basin_data else basin_data[str(ID)]
        return float(data.get("V", 0.0))

    types = sorted((sorted(members, key=lambda ID: (E_min(ID), ID)) for members in groups.values()),
                   key=lambda members: (E_min(members[0]), members[0]))
    return [{"ID": n, "basins": members, "E_min": E_min(members[0]), "V": V(members[0])}
            for n, members in enumerate(types, start=1)], (symbol if maps else None)
