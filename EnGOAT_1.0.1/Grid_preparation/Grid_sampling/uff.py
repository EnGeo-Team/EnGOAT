"""
UFF Lennard-Jones energy of a single-site probe on grid points (run_energy_scan.py without OpenMM).

E(r) = sum over framework atoms within the cutoff (all periodic images) of 4 eps [(sigma/r)^12 - (sigma/r)^6],
sigma = sqrt(sigma_probe sigma_atom), eps = sqrt(eps_probe eps_atom) (UFF geometric mixing), plain truncation.
This is what OpenMM's CustomNonbondedForce (CutoffPeriodic) computed in run_energy_scan.py.
"""
import math

import numpy as np

KCAL_TO_KJ = 4.184
R_KJ = 0.0083144621                 #kJ/(mol K)
DEFAULT_CUTOFF = 12.0               #A

#UFF (x1 = r_min [A], D1 [kcal/mol]) per element. Source: OpenBabel UFF.prm (Rappe et al., JACS 1992, 114, 10024)
UFF_LJ = {
    "H": (2.886, 0.044), "He": (2.362, 0.056), "Li": (2.451, 0.025),
    "Be": (2.745, 0.085), "B": (4.083, 0.180), "C": (3.851, 0.105),
    "N": (3.660, 0.069), "O": (3.500, 0.060), "F": (3.364, 0.050),
    "Ne": (3.243, 0.042), "Na": (2.983, 0.030), "Mg": (3.021, 0.111),
    "Al": (4.499, 0.505), "Si": (4.295, 0.402), "P": (4.147, 0.305),
    "S": (4.035, 0.274), "Cl": (3.947, 0.227), "Ar": (3.868, 0.185),
    "K": (3.812, 0.035), "Ca": (3.399, 0.238), "Sc": (3.295, 0.019),
    "Ti": (3.175, 0.017), "V": (3.144, 0.016), "Cr": (3.023, 0.015),
    "Mn": (2.961, 0.013), "Fe": (2.912, 0.013), "Co": (2.872, 0.014),
    "Ni": (2.834, 0.015), "Cu": (3.495, 0.005), "Zn": (2.763, 0.124),
    "Ga": (4.383, 0.415), "Ge": (4.280, 0.379), "As": (4.230, 0.309),
    "Se": (4.205, 0.291), "Br": (4.189, 0.251), "Kr": (4.141, 0.220),
    "Rb": (4.114, 0.040), "Sr": (3.641, 0.235), "Y": (3.345, 0.072),
    "Zr": (3.124, 0.069), "Nb": (3.165, 0.059), "Mo": (3.052, 0.056),
    "Tc": (2.998, 0.048), "Ru": (2.963, 0.056), "Rh": (2.929, 0.053),
    "Pd": (2.899, 0.048), "Ag": (3.148, 0.036), "Cd": (2.848, 0.228),
    "In": (4.463, 0.599), "Sn": (4.392, 0.567), "Sb": (4.420, 0.449),
    "Te": (4.470, 0.398), "I": (4.500, 0.339), "Xe": (4.404, 0.332),
    "Cs": (4.517, 0.045), "Ba": (3.703, 0.364), "La": (3.522, 0.017),
    "Ce": (3.556, 0.013), "Pr": (3.606, 0.010), "Nd": (3.575, 0.010),
    "Pm": (3.547, 0.009), "Sm": (3.520, 0.008), "Eu": (3.493, 0.008),
    "Gd": (3.368, 0.009), "Tb": (3.451, 0.007), "Dy": (3.428, 0.007),
    "Ho": (3.409, 0.007), "Er": (3.391, 0.007), "Tm": (3.374, 0.006),
    "Yb": (3.355, 0.228), "Lu": (3.640, 0.041), "Hf": (3.141, 0.072),
    "Ta": (3.170, 0.081), "W": (3.069, 0.067), "Re": (2.954, 0.066),
    "Os": (3.120, 0.037), "Ir": (2.840, 0.073), "Pt": (2.754, 0.080),
    "Au": (3.293, 0.039), "Hg": (2.705, 0.385), "Tl": (4.347, 0.680),
    "Pb": (4.297, 0.663), "Bi": (4.370, 0.518), "Po": (4.709, 0.325),
    "At": (4.750, 0.284), "Rn": (4.765, 0.248), "Fr": (4.900, 0.050),
    "Ra": (3.677, 0.404), "Ac": (3.478, 0.033), "Th": (3.396, 0.026),
    "Pa": (3.424, 0.022), "U": (3.395, 0.022), "Np": (3.424, 0.019),
    "Pu": (3.424, 0.016), "Am": (3.381, 0.014), "Cm": (3.326, 0.013),
    "Bk": (3.339, 0.013), "Cf": (3.313, 0.013), "Es": (3.299, 0.012),
    "Fm": (3.286, 0.012), "Md": (3.274, 0.011), "No": (3.248, 0.011),
    "Lr": (3.236, 0.011),
}


def uff_sigma_epsilon(element):
    """UFF (x1, D1) -> standard LJ sigma (A) and epsilon (kJ/mol); x1 is r_min, so sigma = x1 / 2^(1/6)"""
    if element not in UFF_LJ:
        raise KeyError(f"No UFF Lennard-Jones parameters for element {element!r}.")
    x1, D1 = UFF_LJ[element]
    return x1 / 2 ** (1 / 6), D1 * KCAL_TO_KJ


def periodic_images(structure, cutoff):
    """Cartesian positions and element indices of all atom images that can lie within `cutoff` of a point
    inside the unit cell"""
    cell = structure.cell
    volume = abs(np.linalg.det(cell))
    widths = [volume / np.linalg.norm(np.cross(cell[(i + 1) % 3], cell[(i + 2) % 3])) for i in range(3)]
    n = [int(math.ceil(cutoff / w)) + 1 for w in widths]
    shifts = np.array([[i, j, k] for i in range(-n[0], n[0] + 1)
                       for j in range(-n[1], n[1] + 1) for k in range(-n[2], n[2] + 1)], dtype=float)
    frac = (structure.frac[None, :, :] + shifts[:, None, :]).reshape(-1, 3)
    owner = np.tile(np.arange(len(structure.elements)), len(shifts))

    #Keep only images within the cutoff of the cell (in fractional units, per axis)
    margin = np.array([cutoff / w for w in widths])
    keep = np.all((frac > -margin) & (frac < 1 + margin), axis=1)
    return frac[keep] @ cell, owner[keep]


def lj_energies(structure, points, probe, cutoff=DEFAULT_CUTOFF, chunk=2000, progress=None, should_stop=None):
    """LJ energy (kJ/mol) of the probe at each Cartesian point (inside the unit cell).
    progress(done, total) is called after every chunk; should_stop() is checked after every chunk."""
    from scipy.spatial import cKDTree

    sigma_probe, eps_probe = probe["sigma"], probe["epsilon_K"] * R_KJ
    parameters = [uff_sigma_epsilon(e) for e in structure.elements]
    sigma_atom = np.array([p[0] for p in parameters])
    eps_atom = np.array([p[1] for p in parameters])

    positions, owner = periodic_images(structure, cutoff)
    sigma = np.sqrt(sigma_probe * sigma_atom)[owner]
    four_eps = 4.0 * np.sqrt(eps_probe * eps_atom)[owner]
    atom_tree = cKDTree(positions)

    energies = np.empty(len(points))
    total = len(points)
    for start in range(0, total, chunk):
        stop = min(total, start + chunk)
        block = cKDTree(points[start:stop]).sparse_distance_matrix(atom_tree, cutoff, output_type="coo_matrix")
        r = np.maximum(block.data, 1e-6)                          #a point exactly on an atom (never sampled)
        s6 = (sigma[block.col] / r) ** 6
        energies[start:stop] = np.bincount(block.row, weights=four_eps[block.col] * (s6 * s6 - s6),
                                           minlength=stop - start)
        if progress is not None:
            progress(stop, total)
        if should_stop is not None and should_stop():
            raise InterruptedError("Grid sampling stopped.")
    return energies
