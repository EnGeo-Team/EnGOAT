"""
Sampling grid of the unit cell (from make_sampling_grid.py): symmetry operations, grid shape,
symmetry orbits of the grid points and the excluded volume around the atoms.

Grid point (i, j, k) sits at the fractional coordinates (i/Na, j/Nb, k/Nc), i.e. the cube origin is 0.
"""
import math
from fractions import Fraction

import numpy as np

DEFAULT_SPACING = 0.2           #A (per method: Grid_preparation/probes.py METHOD_DEFAULTS)
DEFAULT_VDW_SCALE = 0.8         #excluded volume: points closer than 0.8 vdW radii to an atom
DEFAULT_SYMPREC = 1e-3

WALL_ENERGY = 1.0e5             #kJ/mol above the minimum: points that are walls (inside atoms, never visited by the
                                #ions or the mobile atoms); the FES analysis treats energies >= 1e4 kJ/mol as walls


def supercell_repeats(cell, min_width):
    """Repetitions along a, b, c so that every lattice plane distance of the supercell is >= min_width (A)"""
    cell = np.asarray(cell, dtype=float)
    volume = abs(np.linalg.det(cell))
    widths = [volume / np.linalg.norm(np.cross(cell[(i + 1) % 3], cell[(i + 2) % 3])) for i in range(3)]
    return [max(1, int(math.ceil(min_width / w - 1e-9))) for w in widths]


def _dataset_field(dataset, name):
    """spglib returns a dict on old versions and an object on new ones"""
    if isinstance(dataset, dict):
        return dataset[name]
    return getattr(dataset, name)


def symmetry(structure, symprec=DEFAULT_SYMPREC):
    """Space group and symmetry operations (rotations, translations in the fractional coordinates of the cell).
    Returns (international symbol, number, [(R, t), ...]); P1 identity only if spglib finds nothing."""
    import spglib
    from ase.data import atomic_numbers

    numbers = [atomic_numbers[e] for e in structure.elements]
    dataset = spglib.get_symmetry_dataset((structure.cell, structure.frac, numbers), symprec=symprec)
    if dataset is None:
        return "P1", 1, [(np.eye(3, dtype=int), np.zeros(3))]
    rotations = _dataset_field(dataset, "rotations")
    translations = _dataset_field(dataset, "translations")
    return (str(_dataset_field(dataset, "international")), int(_dataset_field(dataset, "number")),
            [(np.asarray(R), np.asarray(t, dtype=float)) for R, t in zip(rotations, translations)])


def translation_denominators(ops, max_denominator=12):
    """Per axis: the least common multiple of the denominators of the fractional translations.
    A grid with N a multiple of this maps onto itself under (almost) all operations."""
    denominators = []
    for axis in range(3):
        d = 1
        for _, t in ops:
            d = math.lcm(d, Fraction(float(t[axis]) % 1.0).limit_denominator(max_denominator).denominator)
        denominators.append(d)
    return denominators


def default_shape(cell_lengths, denominators=(1, 1, 1), spacing=DEFAULT_SPACING):
    """Number of grid points per axis closest to the spacing, among the multiples of the denominator"""
    shape = []
    for length, d in zip(cell_lengths, denominators):
        n = max(1, round(length / spacing / d)) * d
        shape.append(int(n))
    return shape


def grid_fractional(shape):
    Na, Nb, Nc = shape
    i, j, k = np.meshgrid(np.arange(Na), np.arange(Nb), np.arange(Nc), indexing="ij")
    return np.stack([i, j, k], axis=-1).reshape(-1, 3) / np.array(shape, dtype=float)


def orbit_labels(shape, ops, tol=1e-3, log=None):
    """For every grid point (C order), the raveled index of the smallest point of its symmetry orbit.

    Only operations that map every grid point exactly onto a grid point are used. Those form a group
    (closed under composition), so the minimum image over all of them is the same for every point of an orbit.
    Memory O(N) instead of the O(N x n_ops) sparse graph."""
    shape_arr = np.array(shape, dtype=float)
    Na, Nb, Nc = shape
    frac = grid_fractional(shape)
    labels = np.arange(len(frac), dtype=np.int64)
    used, dropped = 0, 0
    for R, t in ops:
        index_float = ((frac @ np.asarray(R, dtype=float).T + t) % 1.0) * shape_arr
        index = np.round(index_float)
        error = np.abs(index_float - index)
        if np.max(np.minimum(error, shape_arr - error)) > tol:
            dropped += 1
            continue
        index = index.astype(np.int64) % np.array(shape)
        np.minimum(labels, (index[:, 0] * Nb + index[:, 1]) * Nc + index[:, 2], out=labels)
        used += 1
    if log is not None and dropped:
        log(f"Note: {dropped} of {len(ops)} symmetry operations do not map the grid onto itself; they are not used.")
    return labels, used


def vdw_radius(element):
    from ase.data import atomic_numbers, covalent_radii, vdw_radii
    Z = atomic_numbers[element]
    radius = vdw_radii[Z]
    if not np.isfinite(radius):
        radius = covalent_radii[Z]
    return float(radius)


def excluded_points(structure, shape, vdw_scale=DEFAULT_VDW_SCALE):
    """True where a grid point lies within vdw_scale x vdW radius (covalent radius if no vdW radius) of an atom,
    including periodic images"""
    from scipy.spatial import cKDTree

    points = grid_fractional(shape) @ structure.cell
    excluded = np.zeros(len(points), dtype=bool)
    shifts = np.array([[i, j, k] for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)]) @ structure.cell
    elements = np.array(structure.elements)
    positions = structure.positions
    for element in sorted(set(structure.elements)):
        radius = vdw_scale * vdw_radius(element)
        images = (positions[elements == element][:, None, :] + shifts[None, :, :]).reshape(-1, 3)
        distance, _ = cKDTree(images).query(points, k=1, distance_upper_bound=radius)
        excluded |= np.isfinite(distance)
    return excluded


def spacing(cell, shape):
    """Grid spacing along a, b and c (A)"""
    return [float(np.linalg.norm(cell[i])) / shape[i] for i in range(3)]
