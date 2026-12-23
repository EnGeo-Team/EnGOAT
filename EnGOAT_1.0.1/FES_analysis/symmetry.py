"""
Symmetry averaging of a cube file ("Apply symmetry"): equivalent grid points get the same energy.

    space group     spglib, from the atoms of the cube file without the Li atoms (tolerance SYMPREC, looser than
                    for CIF files, because atoms in DFT cube files are often only approximately symmetric). Li is
                    the mobile species: the Li of a cube file are one ordered arrangement (e.g. of a CIF for
                    disordered Li, as in cubic LLZO: P2_12_12_1 with Li, Ia-3d without), which is not a symmetry
                    of the energy landscape of the Li (IGNORED_ELEMENTS; kept if the cube has no other atoms)
    operations      only those that map every grid point exactly onto a grid point (with the cube origin), AND
                    whose image of the energies matches the energies (RMS difference <= OP_TOLERANCE for the points
                    within 50 kJ/mol of the minimum). An operation of the atoms that the energies do not follow
                    (e.g. energies shifted by a grid point relative to the atoms) is not used and logged with a
                    warning, so non-equivalent points are never averaged.
                    Apply symmetry "force": all operations that map the grid are used, without this check (for
                    noisy grids, e.g. from Monte Carlo, whose equivalent points differ by more than the tolerance);
                    the cube must then be aligned with its atoms (no grid shift, see best_shift).
    orbits          connected components of the used operations (each point labelled with the smallest index)
    average         Boltzmann average of each orbit at temperature T:
                        E_orbit = -RT ln( mean_i exp(-E_i / RT) )
                    For nearly equal energies this is the arithmetic mean; very high energies (points inside
                    atoms, 1e5 placeholders) have a probability of ~0 and do not swamp the low ones.

Grid shape, atoms and everything else are unchanged; only the energies are replaced.
"""
import logging

import numpy as np

from FES_analysis.logformat import LINE, header, kv, done
from FES_analysis.energy_units import g as E_g, text as E_text, unit as unit_name      #energies in output.log

logger = logging.getLogger("EnGOAT.symmetry")

SYMPREC = 0.01                  #A, tolerance for the space group of the cube atoms
GRID_TOLERANCE = 1e-3           #fraction of a grid spacing: an operation must map grid points onto grid points
OP_TOLERANCE = 1.0              #kJ/mol: an operation is used if the RMS difference between the energies and their images
OP_RELATIVE = 0.1               #  is at most max(OP_TOLERANCE, OP_RELATIVE x standard deviation of those energies)
CONSISTENCY_WINDOW = 50.0       #kJ/mol above the minimum: points used to check an operation
IGNORED_ELEMENTS = {3}          #atomic numbers left out of the space group: Li (the mobile ions)
R = 8.314462618e-3              #kJ/(mol K)


def space_group(atoms, cell, symprec=SYMPREC):
    """(international symbol, number, [(R, t), ...]) in the fractional coordinates of the cell"""
    try:
        import spglib
    except ImportError as error:
        raise ImportError("'Apply symmetry' needs the spglib package (pip install spglib).") from error

    used = [atom for atom in atoms.values() if int(atom["Z"]) not in IGNORED_ELEMENTS]
    used = used or list(atoms.values())                                 #only Li atoms: all of them
    centers = np.array([atom["center"] for atom in used], dtype=float)
    numbers = [int(atom["Z"]) for atom in used]
    frac = np.linalg.solve(cell.T, centers.T).T % 1.0
    dataset = spglib.get_symmetry_dataset((cell, frac, numbers), symprec=symprec)
    if dataset is None:
        return "P1", 1, [(np.eye(3, dtype=int), np.zeros(3))]

    def field(name):
        return dataset[name] if isinstance(dataset, dict) else getattr(dataset, name)

    ops = [(np.asarray(Rot), np.asarray(t, dtype=float)) for Rot, t in zip(field("rotations"), field("translations"))]
    return str(field("international")), int(field("number")), ops


def grid_maps(shape, ops, origin_frac):
    """Flat index of the image of every grid point (C order) for each operation that maps the grid onto itself.
    Grid point (i, j, k) is at fractional coordinates origin_frac + (i/Na, j/Nb, k/Nc).
    Returns ([map per usable operation], [the operation index])."""
    shape_arr = np.array(shape, dtype=float)
    Na, Nb, Nc = shape
    i, j, k = np.meshgrid(np.arange(Na), np.arange(Nb), np.arange(Nc), indexing="ij")
    frac = origin_frac + np.stack([i, j, k], axis=-1).reshape(-1, 3) / shape_arr
    maps, used = [], []
    for n, (Rot, t) in enumerate(ops):
        mapped = ((frac @ np.asarray(Rot, dtype=float).T + t - origin_frac) % 1.0) * shape_arr
        rounded = np.round(mapped)
        error = np.abs(mapped - rounded)
        if np.max(np.minimum(error, shape_arr - error)) > GRID_TOLERANCE:
            continue
        m = rounded.astype(np.int64) % np.array(shape)
        maps.append((m[:, 0] * Nb + m[:, 1]) * Nc + m[:, 2])
        used.append(n)
    return maps, used


def consistency(E_flat, maps, window=CONSISTENCY_WINDOW):
    """RMS energy difference between every point and its image, per map (points within `window` kJ/mol of the minimum)"""
    low = E_flat <= E_flat.min() + window
    return [float(np.sqrt(np.mean((E_flat[low] - np.minimum(E_flat[m][low], E_flat.min() + 10 * window)) ** 2)))
            for m in maps]


def orbit_labels(n_points, maps):
    """Smallest flat index of the orbit of every point: connected components of the maps (min-propagation;
    works for any set of maps, also when it is not a complete group)"""
    labels = np.arange(n_points, dtype=np.int64)
    changed = True
    while changed:
        changed = False
        for m in maps:
            new = np.minimum(labels, labels[m])
            np.minimum.at(new, m, labels)
            if not np.array_equal(new, labels):
                labels, changed = new, True
    while True:                                                         #point every label at its root
        root = labels[labels]
        if np.array_equal(root, labels):
            return labels
        labels = root


def best_shift(E, maps, max_shift=1):
    """Integer shift of the energies (in grid points) that makes them most consistent with the symmetry of the
    atoms: (shift, mean RMS difference over the maps)"""
    best = None
    for shift in np.ndindex(*(2 * max_shift + 1,) * 3):
        shift = tuple(int(x) - max_shift for x in shift)
        score = float(np.mean(consistency(np.roll(E, shift, axis=(0, 1, 2)).ravel(), maps)))
        if best is None or score < best[1] - 1e-9:
            best = (shift, score)
    return best


def boltzmann_average(energies, labels, T):
    """-RT ln(mean exp(-E/RT)) over every orbit, returned for every point"""
    E = np.asarray(energies, dtype=float).ravel()
    RT = R * T
    E_min = np.full(len(E), np.inf)
    np.minimum.at(E_min, labels, E)                                     #orbit minimum (numerical stability)
    weights = np.exp(-(E - E_min[labels]) / RT)
    total = np.bincount(labels, weights=weights, minlength=len(E))
    count = np.bincount(labels, minlength=len(E))
    with np.errstate(divide="ignore", invalid="ignore"):
        orbit_E = E_min - RT * np.log(total / np.maximum(count, 1))
    return orbit_E[labels]


def symmetry_of_grid(atoms, grid, Energy_matrix, symprec=SYMPREC, force=False):
    """The operations of the atoms that map the grid onto itself and match the energies (see the module docstring):
    dict with symbol, number, ops (all), maps (the grid maps), rms (per map), tolerance, consistent (the maps used)
    and E (the energies as an array). force: every map is used, whether the energies match it or not."""
    shape = tuple(int(n) for n in grid["shape"])
    vectors = np.asarray(grid["vectors"], dtype=float)
    cell = vectors * np.array(shape, dtype=float)[:, None]
    symbol, number, ops = space_group(atoms, cell, symprec)
    origin_frac = np.linalg.solve(cell.T, np.asarray(grid["origin"], dtype=float))
    E = np.asarray(Energy_matrix, dtype=float)
    maps, _ = grid_maps(shape, ops, origin_frac)
    rms = consistency(E.ravel(), maps)
    E_low = E[E <= E.min() + CONSISTENCY_WINDOW]
    tolerance = max(OP_TOLERANCE, OP_RELATIVE * float(E_low.std()))
    return {"symbol": symbol, "number": number, "ops": ops, "maps": maps, "rms": rms, "tolerance": tolerance,
            "consistent": list(maps) if force else [m for m, r in zip(maps, rms) if r <= tolerance], "E": E}


def grid_orbits(atoms, grid, Energy_matrix, symprec=SYMPREC, force=False):
    """Orbit label of every grid point (C order) for the operations that map the grid and match the energies (as in
    apply_symmetry), without log output; None if the space group cannot be found (e.g. for the multi-particle
    correction of a cube file)"""
    try:
        found = symmetry_of_grid(atoms, grid, Energy_matrix, symprec, force)
        return orbit_labels(found["E"].size, found["consistent"])
    except Exception as error:
        logger.warning(f"Symmetry not used: the symmetry of the grid could not be determined "
                       f"({error.__class__.__name__}: {error}).")
        return None


def apply_symmetry(atoms, grid, Energy_matrix, T=300.0, symprec=SYMPREC, force=False):
    """Symmetry-averaged copy of Energy_matrix (energies in kJ/mol, any zero); logs the section APPLYING SYMMETRY.
    force: all operations that map the grid are used (Apply symmetry "force")"""
    import time
    timer = time.process_time()
    header(logger, "APPLYING SYMMETRY")

    found = symmetry_of_grid(atoms, grid, Energy_matrix, symprec, force)
    symbol, number, ops, maps, rms = found["symbol"], found["number"], found["ops"], found["maps"], found["rms"]
    tolerance, consistent, E = found["tolerance"], found["consistent"], found["E"]
    labels = orbit_labels(E.size, consistent)
    n_orbits = int(np.count_nonzero(labels == np.arange(E.size)))
    averaged = boltzmann_average(E, labels, T).reshape(E.shape)

    kv(logger, "Space group (atoms, no Li):", f"{symbol} (No. {number})", f"(tolerance {symprec:g} A)")
    kv(logger, "Symmetry operations:", len(ops))
    kv(logger, "  mapping the grid:", len(maps))
    if force:
        matching = sum(r <= tolerance for r in rms)
        kv(logger, "  matching the energies:", matching, f"(RMS difference <= {E_text(tolerance)} {unit_name()})")
        kv(logger, "  used:", len(consistent), "(all that map the grid: Apply symmetry = force)")
    else:
        kv(logger, "  matching the energies:", len(consistent), f"(RMS difference <= {E_text(tolerance)} {unit_name()})")
    kv(logger, "Symmetry orbits:", n_orbits, f"({E.size} grid points)")
    kv(logger, "Average:", "Boltzmann", f"(T = {T:g} K)")

    if force and any(r > tolerance for r in rms):
        shift, score = best_shift(E, maps)
        logger.info(LINE)
        logger.info(f"Note: {sum(r > tolerance for r in rms)} of the operations used do not match the energies within the "
                    f"tolerance (largest RMS difference {E_text(max(rms))} {unit_name()});")
        logger.info("they are used anyway (force): the differences are averaged out.")
        if shift != (0, 0, 0) and score < 0.5 * float(np.mean(rms)):
            logger.info(f"Warning: the energies match the symmetry of the atoms much better when shifted by {shift} grid points")
            logger.info(f"(mean RMS difference {E_text(score)} instead of {E_text(np.mean(rms))} {unit_name()}): the cube file is probably not")
            logger.info("aligned with its atoms, so forcing the symmetry averages points that are not equivalent.")
            logger.info("Correct the cube file (origin / first grid point) first.")
    elif len(consistent) < len(maps):
        shift, score = best_shift(E, maps)
        logger.info(LINE)
        logger.info(f"Warning: {len(maps) - len(consistent)} operation(s) of the atoms do not match the energies "
                    f"(largest RMS difference {E_text(max(rms))} {unit_name()});")
        logger.info("they are not used, so the grid is averaged only over the operations that match.")
        if shift != (0, 0, 0) and score < 0.5 * float(np.mean(rms)):
            logger.info(f"The energies match the symmetry of the atoms much better when shifted by {shift} grid points")
            logger.info(f"(mean RMS difference {E_text(score)} instead of {E_text(np.mean(rms))} {unit_name()}): check how the cube file")
            logger.info("was written (origin / first grid point).")
        logger.info('For noisy grids (e.g. from Monte Carlo), Apply symmetry "force" uses all the operations.')
    if len(maps) < len(ops):
        logger.info(f"Note: {len(ops) - len(maps)} operation(s) do not map the grid onto itself (grid shape or origin")
        logger.info("not compatible with their fractional translations); they are not used.")

    low = E <= E.min() + 100.0                                          #points within 100 kJ/mol of the minimum
    change = np.abs(averaged - E)[low]
    if change.size:
        logger.info(LINE)
        kv(logger, "Largest change:", E_text(change.max(), 4), f"{unit_name()} (points < {E_g(100.0)} {unit_name()} above the minimum)")
        kv(logger, "RMS change:", E_text(np.sqrt(np.mean(change ** 2)), 4), unit_name())
    done(logger, "Symmetry applied", time.process_time() - timer)
    return averaged
