"""
Cube files derived from an input cube file (FES_analysis/EnGOAT_engine.py, Grid_preparation/Multiparticle_correction/multiparticle.py, run_*.py scripts):
the header (title, grid, atoms) of the input file with other energies, and the interpolation of a cube grid.
"""
import logging
import os

import numpy as np

from FES_analysis import Read_cube_data
from FES_analysis.logformat import LINE, kv, xyz

logger = logging.getLogger("EnGOAT")


def write_derived_cube(cube_file, energies_kJ, E_unit, output_dir, suffix, note, grid=None):
    """<cube name>_<suffix>.cube: the header (title, grid, atoms) of the input cube file and other energies (kJ/mol,
    written in the energy unit of the input file). grid: a grid other than the one of the input file (interpolation):
    its points and voxel vectors (Bohr) replace those of the header."""
    with open(cube_file, encoding="utf-8", errors="replace") as f:
        lines = [f.readline() for _ in range(3)]
        n_atoms = abs(int(float(lines[2].split()[0])))
        lines += [f.readline() for _ in range(3 + n_atoms)]
    lines[0] = lines[0].rstrip("\r\n") + f" ({note})\n"
    if grid is not None:
        for i in range(3):
            vector = np.asarray(grid["vectors"][i], dtype=float) / Read_cube_data.BOHR
            lines[3 + i] = f"{int(grid['shape'][i]):5d}" + "".join(f"{v:12.6f}" for v in vector) + "\n"
    stem = os.path.splitext(os.path.basename(cube_file))[0]
    path = os.path.join(output_dir, f"{stem}_{suffix}.cube")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.writelines(line if line.endswith("\n") else line + "\n" for line in lines)
        np.savetxt(f, (np.asarray(energies_kJ) / Read_cube_data.ENERGY_CONVERSION[E_unit]).reshape(-1, 1), fmt="%.6f")
    return path


def interpolate_grid(cube_file, grid, raw_Energy_matrix, n_insert, E_unit, output_dir, save=True):
    """Interpolation before the multi-particle correction (as for a CIF grid, Grid_preparation/interpolation.py): n_insert
    points between neighbouring grid points (periodic cubic spline); the grid becomes (n_insert + 1) x finer and the
    rest of the analysis runs on it. Writes <cube>_interpolated.cube; returns the new energies (grid is updated)."""
    from Grid_preparation.interpolation import interpolate

    energies = interpolate(raw_Energy_matrix, n_insert)
    factor = n_insert + 1
    grid["shape"] = np.array(energies.shape)
    grid["vectors"] = np.asarray(grid["vectors"], dtype=float) / factor
    grid["voxel_size"] = np.linalg.norm(grid["vectors"], axis=1)
    kv(logger, "Interpolation:", f"{n_insert} point(s)", "between the grid points (periodic cubic spline)")
    xyz(logger, "Grid points (Na,Nb,Nc):", grid["shape"], "")
    xyz(logger, "Grid spacing (A):", grid["voxel_size"])
    if save:
        path = write_derived_cube(cube_file, energies + grid["E_min"], E_unit, output_dir, "interpolated",
                                  f"{n_insert} point(s) interpolated between the grid points by EnGOAT", grid=grid)
        kv(logger, "Interpolated cube file:", os.path.basename(path))
    logger.info(LINE)
    return energies


