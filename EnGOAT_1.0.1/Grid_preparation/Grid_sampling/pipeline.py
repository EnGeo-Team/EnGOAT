"""
CIF -> energy grid of a probe -> cube file for EnGOAT.

    structure  = read_cif(CIF_file)                      (Grid_preparation/structure.py)
    symmetry   = spglib operations, orbits of the grid   (Grid_preparation/grid.py)
    excluded   = points within 0.8 vdW radii of an atom
    energies   = UFF LJ of the probe, one point per orbit (Grid_preparation/Grid_sampling/uff.py), copied to the whole orbit
    excluded points get the highest energy of their non-excluded face neighbours, otherwise EXCLUDED_ENERGY
    cube file  = kJ/mol, Bohr, origin 0, atoms of the P1 cell

Output folder: <cube>, <stem>_P1.cif, <stem>_grid.npz, sampling.json
The log is the GRID SAMPLING section of the EnGOAT log (output.log), see FES_analysis.run(..., sampling=...).
"""
import json
import logging
import time
from pathlib import Path

import numpy as np

from FES_analysis.logformat import LINE, header, kv, xyz, done
from Grid_preparation import grid as grid_tools
from Grid_preparation.probes import PROBES, method_defaults, is_mace, file_tag, is_custom_probe, probe_definition
from Grid_preparation.probes import mace_model as probe_mace_model
from Grid_preparation.structure import read_cif
from Grid_preparation.Grid_sampling.uff import DEFAULT_CUTOFF, lj_energies

logger = logging.getLogger("EnGOAT.sampling")         #part of the EnGOAT log (FES_analysis.run(..., sampling=...))

BOHR_PER_ANGSTROM = 1 / 0.529177249        #same constant as the cube reader of the engine
EXCLUDED_ENERGY = grid_tools.WALL_ENERGY   #kJ/mol, excluded points without a non-excluded neighbour


def default_sampling(CIF_file, output_folder, probe="CH4", method="UFF", grid_shape=None, remove_probe_atoms=True,
                     interpolation=0, mace_model="medium", multiparticle=None, vdW_scale=None, probe_parameters=None):
    """Sampling parameters with the defaults. Cube files in the output folder:
    <stem>_<probe>_<method>.cube                 the single-particle energies
    <stem>_<probe>_<method>_multiparticle.cube   single particle + multi-particle correction (if on; analysed by EnGOAT)
    remove_probe_atoms: remove the atoms of the probe element (e.g. all Li) from the host before the calculation
    (default: one probe in the empty framework; the symmetry is then that of the framework); they stay in the cube
    file and in the 3D view."""
    stem = Path(CIF_file).stem
    parameters = {
        "CIF_file": str(CIF_file),
        "probe": probe,
        "method": method,
        "grid_shape": list(grid_shape) if grid_shape is not None else None,
        "FF_cutoff": DEFAULT_CUTOFF,
        "vdW_scale": float(vdW_scale) if vdW_scale is not None else grid_tools.DEFAULT_VDW_SCALE,
        "symprec": grid_tools.DEFAULT_SYMPREC,
        "cube_file": str(Path(output_folder) / f"{stem}_{probe}_{file_tag(method)}.cube"),
        "single_particle_cube": str(Path(output_folder) / f"{stem}_{probe}_{file_tag(method)}.cube"),
        "interpolation": int(interpolation),                            #points inserted between calculated points
    }
    if "element" in PROBES[probe]:
        parameters["remove_probe_atoms"] = bool(remove_probe_atoms)
    if is_custom_probe(probe):              #{"sigma" (A), "epsilon_K" (K), "mass" (kg/mol)} of the user
        parameters["probe_parameters"] = {key: float(value) for key, value in (probe_parameters or {}).items()}
    if multiparticle:                       #{"loading", "charge", "temperature", "cycles"} (Grid_preparation/Multiparticle_correction/multiparticle.py)
        parameters["multiparticle"] = dict(multiparticle)
        parameters["cube_file"] = str(Path(output_folder) / f"{stem}_{probe}_{file_tag(method)}_multiparticle.cube")
    if is_mace(method):
        parameters["mace_model"] = probe_mace_model(method, mace_model)
        del parameters["FF_cutoff"]
    return parameters


def host_structure(structure, sampling):
    """The structure the energies are calculated for: without the probe atoms if requested"""
    element = PROBES[sampling["probe"]].get("element")
    if element and sampling.get("remove_probe_atoms") and element in structure.elements:
        return structure.without([element])
    return structure


def preview_metadata(structure, grid_shape):
    """Grid metadata as the engine creates it from the cube file (FES_analysis.EnGOAT_engine.grid_metadata),
    so the structure can be shown before the grid is computed"""
    vectors = structure.cell / np.array(grid_shape, dtype=float)[:, None]
    return {
        "origin": [0.0, 0.0, 0.0],
        "grid_shape": [int(n) for n in grid_shape],
        "grid_vectors": vectors.tolist(),
        "grid_spacing": np.linalg.norm(vectors, axis=1).tolist(),
        "V_voxel": float(abs(np.linalg.det(vectors))),
        "energy_unit": "kJ/mol",
        "E_min_cube": None,
    }


def grid_orbits(sampling, shape):
    """Symmetry orbit of every point (C order) of a grid of this shape in the unit cell of the CIF of the sampling
    parameters (host structure: without the probe atoms if they were removed), for the multi-particle correction"""
    structure = read_cif(Path(sampling["CIF_file"]))
    host = host_structure(structure, sampling)
    _, _, ops = grid_tools.symmetry(host, sampling.get("symprec", grid_tools.DEFAULT_SYMPREC))
    labels, _ = grid_tools.orbit_labels(list(shape), ops)
    return labels


def assimilate_excluded(energies, excluded):
    """Excluded points take the highest energy of their non-excluded face neighbours (periodic),
    the others EXCLUDED_ENERGY. Arrays are 3D (Na, Nb, Nc)."""
    best = np.full(energies.shape, -np.inf)
    for axis in range(3):
        for shift in (1, -1):
            neighbour = np.roll(energies, shift, axis=axis)
            neighbour_ok = ~np.roll(excluded, shift, axis=axis)
            best = np.where(neighbour_ok & (neighbour > best), neighbour, best)
    result = energies.copy()
    border = excluded & np.isfinite(best)
    result[border] = best[border]
    result[excluded & ~border] = EXCLUDED_ENERGY
    return result, int(border.sum())


def write_cube(path, energies, structure, comment):
    """Cube file: Bohr, energies in kJ/mol, one value per line (np.loadtxt in the engine needs equal rows)"""
    Na, Nb, Nc = energies.shape
    cell_bohr = structure.cell * BOHR_PER_ANGSTROM
    from ase.data import atomic_numbers
    lines = [comment, "Energies in kJ/mol, grid point (i,j,k) at fractional (i/Na, j/Nb, k/Nc)",
             f"{len(structure.elements):5d}{0.0:12.6f}{0.0:12.6f}{0.0:12.6f}"]
    for n, vector in zip((Na, Nb, Nc), cell_bohr):
        v = vector / n
        lines.append(f"{n:5d}{v[0]:12.6f}{v[1]:12.6f}{v[2]:12.6f}")
    for element, position in zip(structure.elements, structure.positions * BOHR_PER_ANGSTROM):
        Z = atomic_numbers[element]
        lines.append(f"{Z:5d}{float(Z):12.6f}{position[0]:12.6f}{position[1]:12.6f}{position[2]:12.6f}")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
        np.savetxt(f, energies.reshape(-1, 1), fmt="%.6f")


def run_sampling(sampling, progress=None, should_stop=None):
    """Compute the energy grid and write the cube file. Returns the path of the cube file.

    Logs through the "EnGOAT.sampling" logger in the format of the EnGOAT log: started by FES_analysis.run(..., sampling=...),
    this is the GRID SAMPLING section of output.log and of the EnGOAT output panel.
    progress(done, total): points calculated so far; should_stop(): checked between chunks
    (InterruptedError when it returns True)
    Parameters with a "trajectory_file": free energy grid of an MD trajectory instead (Grid_preparation/Trajectory_histogram/trajectory.py).
    Only the single-particle grid (sampling["single_particle_cube"], else sampling["cube_file"]); a "multiparticle"
    entry is not used here: the correction is its own step (Grid_preparation/Multiparticle_correction/multiparticle.py, correct_cube)."""
    if sampling.get("trajectory_file"):
        from Grid_preparation.Trajectory_histogram.trajectory import run_trajectory
        return run_trajectory(sampling, progress=progress, should_stop=should_stop)
    start = time.time()
    CIF_file = Path(sampling["CIF_file"])
    cube_file = Path(sampling["cube_file"])
    output_folder = cube_file.parent
    output_folder.mkdir(parents=True, exist_ok=True)
    probe_name, method = sampling["probe"], sampling["method"]
    probe = probe_definition(probe_name, sampling.get("probe_parameters"))
    if method == "MACE-MP-0":                                           #older parameters: method + "mace_model"
        method = f"MACE-MP-0 {sampling.get('mace_model', 'medium')}"
    if is_mace(method):
        sampling = dict(sampling, mace_model=probe_mace_model(method))
    if method not in probe["methods"]:
        raise ValueError(f"Method {method!r} is not available for the probe {probe_name!r}.")

    logger_kv = lambda label, value, unit="": kv(logger, label, value, unit)

    header(logger, "GRID SAMPLING")
    structure = read_cif(CIF_file)                                      #all atoms (cube file, 3D view)
    host = host_structure(structure, sampling)                         #the atoms the energies are calculated for
    symbol, number, ops = grid_tools.symmetry(host, sampling.get("symprec", grid_tools.DEFAULT_SYMPREC))
    logger_kv("Atoms:", len(structure.elements), f"({structure.formula()})")
    if host is not structure:
        removed = len(structure.elements) - len(host.elements)
        logger_kv("Probe atoms removed:", removed, f"({probe['element']}; host {host.formula()})")
    logger_kv("Space group:", f"{symbol} (No. {number})")
    xyz(logger, "Cell lengths (A):", structure.cellpar[:3])
    xyz(logger, "Cell angles (deg):", structure.cellpar[3:])
    for note in structure.log[1:]:                                      #disorder, data block (not the site count)
        logger.info(note)
    logger.info(LINE)

    FF_cutoff = sampling.get("FF_cutoff", DEFAULT_CUTOFF)
    vdw_scale = sampling.get("vdW_scale", grid_tools.DEFAULT_VDW_SCALE)
    logger_kv("Probe:", probe_name, f"({probe['label'].split('(')[-1].rstrip(')')})" if "(" in probe["label"] else "")
    if method == "UFF":
        logger_kv("Probe sigma:", f"{probe['sigma']:.3f}", "A")
        logger_kv("Probe epsilon/k:", f"{probe['epsilon_K']:.1f}", "K")
        if probe.get("custom"):
            logger_kv("Probe mass:", f"{1000 * probe['mass']:g}", "g/mol (custom probe)")
        logger_kv("Method:", method, "(Lennard-Jones)")
        logger_kv("LJ cutoff:", f"{FF_cutoff:g}", "A")
    else:
        from Grid_preparation.Grid_sampling import mace
        logger_kv("Method:", method)
        for label, value, unit in mace.describe(probe, sampling, host):
            logger_kv(label, value, unit)
    logger_kv("Excluded volume:", f"{vdw_scale:g}", "x vdW radius")
    logger.info(LINE)

    shape = sampling.get("grid_shape") or grid_tools.default_shape(np.linalg.norm(host.cell, axis=1),
                                                                   grid_tools.translation_denominators(ops),
                                                                   spacing=method_defaults(method)["spacing"])
    shape = [int(n) for n in shape]
    spacing = grid_tools.spacing(structure.cell, shape)
    xyz(logger, "Grid points (Na,Nb,Nc):", shape, "")
    xyz(logger, "Grid spacing (A):", spacing)

    labels, n_used = grid_tools.orbit_labels(shape, ops)
    excluded = grid_tools.excluded_points(host, shape, vdw_scale)

    #One point per orbit (the smallest index); points whose representative is excluded but which are not
    #excluded themselves (rounding at the exclusion radius) are calculated on their own
    index = np.arange(len(labels))
    calculate = ~excluded & ((labels == index) | excluded[labels])
    n_orbits = int(np.count_nonzero(labels == index))
    total = int(calculate.sum())
    logger_kv("Grid points:", int(np.prod(shape)))
    logger_kv("Symmetry orbits:", n_orbits, f"({n_used} of {len(ops)} operations)")
    logger_kv("Excluded points:", int(excluded.sum()))
    logger_kv("Points to calculate:", total)

    #Progress rows only for long calculations: every 10 %, at most every 10 s (the GUI shows a live progress bar)
    state = {"last": time.time(), "next": 0.1, "rows": False}

    def report(done_points, n):
        if progress is not None:
            progress(done_points, n)
        if n and done_points / n >= state["next"] - 1e-12:
            now = time.time()
            while state["next"] <= done_points / n + 1e-12:
                state["next"] += 0.1
            if now - state["last"] >= 10 and done_points < n:
                if not state["rows"]:
                    logger.info(LINE)
                    logger.info(f"{'Points done':>12} {'(%)':>8} {'Total(s)':>10}")
                    state["rows"] = True
                logger.info(f"{done_points:>12} {100 * done_points / n:>8.0f} {now - start:>10.2f}")
                state["last"] = now

    points = grid_tools.grid_fractional(shape)[calculate] @ host.cell
    if method == "UFF":
        chunk = max(200, min(2000, total // 10 + 1))
        calculated = lj_energies(host, points, probe, cutoff=FF_cutoff, chunk=chunk, progress=report,
                                 should_stop=should_stop)
    else:
        calculated = mace.mace_energies(host, points, probe, model=sampling.get("mace_model", mace.MODEL),
                                        progress=report, should_stop=should_stop)

    energies = np.full(len(labels), np.nan)
    energies[calculate] = calculated
    copy = ~excluded & ~calculate
    energies[copy] = energies[labels[copy]]
    energies = energies.reshape(shape)
    excluded3 = excluded.reshape(shape)
    energies, n_border = assimilate_excluded(energies, excluded3)

    open_points = energies[~excluded3]
    logger.info(LINE)
    logger_kv("Minimum energy:", f"{open_points.min():.4f}", "kJ/mol")
    logger_kv("Excluded, at the surface:", n_border, "(energy of the highest neighbour)")
    logger_kv("Excluded, inside:", int(excluded3.sum()) - n_border, f"({EXCLUDED_ENERGY:g} kJ/mol)")

    calculated_energies = energies
    n_insert = int(sampling.get("interpolation", 0) or 0)
    if n_insert > 0:                                                    #spline refinement (Grid_preparation/interpolation.py)
        from Grid_preparation.interpolation import interpolate
        energies = interpolate(energies, n_insert)
        logger.info(LINE)
        logger_kv("Interpolation:", f"{n_insert} point(s)", "between the calculated points (periodic cubic spline)")
        xyz(logger, "Grid points (Na,Nb,Nc):", energies.shape, "")
        xyz(logger, "Grid spacing (A):", grid_tools.spacing(structure.cell, energies.shape))
        logger_kv("Minimum energy:", f"{energies.min():.4f}", "kJ/mol")

    cube_file = Path(sampling.get("single_particle_cube") or cube_file)   #the multi-particle correction is a step of
    stem = CIF_file.stem                                                #its own (Grid_preparation/Multiparticle_correction/multiparticle.py, correct_cube)
    write_cube(cube_file, energies, structure, f"{structure.name}: {probe_name} {method} energy grid (EnGOAT)")
    written = [cube_file.name]
    structure.write_p1_cif(output_folder / f"{stem}_P1.cif")
    np.savez_compressed(output_folder / f"{stem}_grid.npz", energies=energies, calculated_energies=calculated_energies,
                        excluded=excluded3,
                        orbit=labels.reshape(shape), calculated=calculate.reshape(shape),
                        cell=structure.cell, atom_symbols=np.array(structure.elements),
                        atom_positions=structure.positions)
    info = dict(sampling, grid_shape=shape, spacing=spacing, space_group=symbol, space_group_number=number,
                cube_grid_shape=list(energies.shape),
                n_atoms=len(structure.elements), n_host_atoms=len(host.elements),
                n_points=int(np.prod(shape)), n_orbits=n_orbits,
                n_excluded=int(excluded.sum()), n_calculated=int(calculate.sum()),
                E_min=float(open_points.min()), time=round(time.time() - start, 2))
    (output_folder / "sampling.json").write_text(json.dumps(info, indent=4), encoding="utf-8")
    logger_kv("Files written:", written[0])
    for name in written[1:]:
        logger_kv("", name)
    logger_kv("", f"{stem}_P1.cif")
    logger_kv("", f"{stem}_grid.npz")
    logger_kv("", "sampling.json")
    done(logger, "Grid sampled", time.time() - start)
    return cube_file
