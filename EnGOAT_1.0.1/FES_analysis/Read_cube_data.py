import logging
from collections import defaultdict

import numpy as np
from ase.data import chemical_symbols

logger = logging.getLogger("EnGOAT." + __name__.rsplit(".", 1)[-1])      #child of the "EnGOAT" logger (output.log, GUI)

BOHR = 0.529177249                                                      #Bohr -> Angstrom

from FES_analysis.energy_units import ENERGY_CONVERSION                #Energy unit of the cube file -> kJ/mol


def Read_cube_data(cube_file, E_unit="kJ/mol"):
    """Read a .cube file.

    Accepted layouts (Gaussian cube format and its common variants):
        - any number of values per line (one per line, 6 per line, rows of the grid ending on a shorter line ...)
        - Fortran exponents (1.0D+02), Windows or Unix line ends, anything on the two title lines
        - a negative number of atoms (Gaussian: one more header line after the atoms, with the data set IDs; the first
          data set is read)
        - a negative number of grid points along an axis: the vectors (and the atoms) are in Angstrom instead of Bohr
        - an extra value on the origin line (number of values per point; only 1 is supported)

    Returns
    -------
    atoms : dict      {atom_ID: {"Z", "type", "center"}}
    grid : dict       {"shape", "vectors", "voxel_size", "origin"} (Angstrom),
                      "E_min": minimum energy of the cube file in kJ/mol (before shifting)
    Energy_matrix     3D array of energies in kJ/mol, shifted so that the minimum is 0
    """
    conversion = ENERGY_CONVERSION[E_unit]

    with open(cube_file, encoding="utf-8", errors="replace") as f:      #Title lines may contain any characters
        lines = iter(f.read().replace("\r", "").split("\n"))

    def numbers(line):
        return [float(value.replace("D", "E").replace("d", "e")) for value in line.split()]

    try:
        next(lines)
        next(lines)

        # Number of atoms and origin (and, optionally, values per point)
        header = numbers(next(lines))
        n_atoms_signed = int(header[0])
        n_atoms = abs(n_atoms_signed)
        if len(header) > 4 and int(header[4]) > 1:
            raise ValueError(f"{int(header[4])} values per grid point; only one (the energy) is supported")

        # Grid (a negative number of points: Angstrom)
        grid_shape = np.zeros(3, dtype=int)
        grid_vectors = np.zeros((3, 3))
        angstrom = False
        for i in range(3):
            line = numbers(next(lines))
            grid_shape[i] = abs(int(line[0]))
            angstrom = angstrom or line[0] < 0
            grid_vectors[i] = line[1:4]
        length = 1.0 if angstrom else BOHR
        grid_vectors *= length
        origin = np.array(header[1:4], dtype=float) * length

        # Atoms
        atoms = {}
        atom_counts = defaultdict(int)
        for _ in range(n_atoms):
            line = numbers(next(lines))
            Z = int(line[0])
            symbol = chemical_symbols[Z]
            atom_counts[symbol] += 1
            atoms[f"{symbol}{atom_counts[symbol]}"] = {
                "Z": Z,
                "type": symbol,
                "center": tuple(np.array(line[2:5], dtype=float) * length),
            }

        # Gaussian data set line (negative number of atoms): "number of data sets, their IDs" (may wrap)
        if n_atoms_signed < 0:
            line = numbers(next(lines))
            n_sets = int(line[0])
            while len(line) < n_sets + 1:
                line += numbers(next(lines))
        else:
            n_sets = 1
    except StopIteration:
        raise ValueError(f"{cube_file}: the header of the cube file ends early") from None
    except (ValueError, IndexError) as error:
        raise ValueError(f"{cube_file}: the header of the cube file could not be read ({error})") from None

    grid = {
        "shape": grid_shape,
        "vectors": grid_vectors,
        "voxel_size": np.linalg.norm(grid_vectors, axis=1),
        "origin": origin,
    }

    # Values: all numbers after the header, whatever the line layout
    text = " ".join(lines).replace("D", "E").replace("d", "e")
    volumetric_data = np.array(text.split(), dtype=float)
    n_points = int(np.prod(grid_shape))
    if volumetric_data.size < n_points * n_sets:
        raise ValueError(f"{cube_file}: {volumetric_data.size} values for a {' x '.join(map(str, grid_shape))} grid "
                         f"({n_points * n_sets} expected)")
    if n_sets > 1:                                                      #data sets interleaved per point: the first
        volumetric_data = volumetric_data[:n_points * n_sets].reshape(n_points, n_sets)[:, 0]
    volumetric_data = volumetric_data[:n_points]
    bad = np.isnan(volumetric_data) | np.isneginf(volumetric_data)     #(+inf is allowed: clipped at the cutoff)
    if bad.any():
        raise ValueError(f"{cube_file}: {int(bad.sum())} of the {n_points} energies are NaN or -inf "
                         f"(first at grid point {tuple(int(x) for x in np.unravel_index(int(np.argmax(bad)), grid_shape))})")

    grid["E_min"] = float(volumetric_data.min() * conversion)          #Absolute minimum energy (kJ/mol)
    Energy_matrix = ((volumetric_data - volumetric_data.min()) * conversion).reshape(grid_shape)

    return atoms, grid, Energy_matrix


def zero_cutoff(E_min, E_step):
    """Cutoff one level below absolute zero energy.

    The energies are shifted by the cube minimum E_min (< 0), so absolute 0 kJ/mol lies at -E_min
    in the shifted energies. The cutoff is the highest level boundary n*E_step strictly below -E_min,
    so that every explored point has a negative (attractive) absolute energy.
    Example: E_min = -6.7 kJ/mol, E_step = 0.5 -> cutoff 6.5 kJ/mol."""
    n_levels = int(np.ceil(-E_min / E_step - 1e-12)) - 1                  #Full levels strictly below absolute zero
    if n_levels < 1:
        raise ValueError(f"E_cutoff 'zero': the cube minimum ({E_min:.3f} kJ/mol) is less than one energy step "
                         f"({E_step} kJ/mol) below 0 kJ/mol, so no level lies entirely below zero.")
    return round(n_levels * E_step, 10)                                 #Rounding removes float noise (e.g. 76*0.1)


def make_level_matrix(Energy_matrix, E_step, E_cutoff):
    """Clip the energies at E_cutoff and round them up to energy levels.
    Returns (clipped Energy_matrix, level_matrix), both Fortran ordered."""
    Energy_matrix = np.array(Energy_matrix, dtype=np.float64, copy=True)
    Energy_matrix[Energy_matrix > E_cutoff] = E_cutoff
    Energy_matrix[np.isinf(Energy_matrix)] = E_cutoff
    level_matrix = np.ceil(Energy_matrix / E_step + 10**(-8))                   #+10**(-8) makes energy levels start from 1 to avoid 0 issues
    return (np.asfortranarray(Energy_matrix, dtype=np.float64),
            np.asfortranarray(level_matrix, dtype=np.int64))
