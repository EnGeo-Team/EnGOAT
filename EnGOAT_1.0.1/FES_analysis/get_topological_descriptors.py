"""
Topological descriptors: volumes, surface areas, Boltzmann weighted volumes and energy-volume
histograms of every basin, transition state, tunnel system, isolated group and the unit cell.

Input : EnGOAT_data (basin_data, TS_data, tunnel_systems, isolated_groups, metadata) + matrices
Output: the same EnGOAT_data, with V, A, V_rel, A_rel, histogram and V_B filled in, and the
        unit_cell entries A_tot, A_acc, V_tot, V_acc, V_UC and V_B_tot.

Standalone (e.g. to add temperatures to an existing analysis):
    python -m FES_analysis.get_topological_descriptors EnGOAT_data.json --temperatures 300 400 500
"""
import argparse
import logging
from collections import defaultdict

import numpy as np
from scipy import constants

from FES_analysis import data

logger = logging.getLogger("EnGOAT." + __name__.rsplit(".", 1)[-1])      #child of the "EnGOAT" logger (output.log, GUI)


def get_topological_descriptors(EnGOAT_data, matrices, T_list=None):
    metadata = EnGOAT_data["metadata"]
    if T_list is None:
        T_list = metadata["temperature_list"]
    E_step = metadata["E_step"]

    grid = Grid_geometry(EnGOAT_data, matrices)
    explored = np.asarray(matrices["Basin"]).ravel(order="C") != 0
    N_steps = max(int(grid.level_flat.max()) - 1,                       #Histogram bins: every level the exploration can reach
                  int(grid.level_flat[explored].max()) if explored.any() else 0)
    V_UC = grid.V_voxel * np.prod(grid.shape)                           #Unit cell volume

    basin_points = grid.points_by_ID(matrices["Basin"])
    TS_points = grid.points_by_ID(matrices["TS"])

    for ID, basin in EnGOAT_data["basin_data"].items():
        points = basin_points.get(ID, np.zeros(0, dtype=np.int64))
        fill_descriptors(basin, grid, points, matrices["Basin"], ID, V_UC, E_step, N_steps, T_list)

    for ID, TS in EnGOAT_data["TS_data"].items():
        points = TS_points.get(ID, np.zeros(0, dtype=np.int64))
        fill_descriptors(TS, grid, points, matrices["TS"], ID, V_UC, E_step, N_steps, T_list)

    V_tot = 0
    V_acc = 0
    A_tot = 0
    A_acc = 0
    for group_type in ("tunnel_systems", "isolated_groups"):
        for group in EnGOAT_data[group_type].values():
            group_descriptors(EnGOAT_data, group, grid, matrices, V_UC, T_list)
            V_tot += group["V"]
            A_tot += group["A"]
            if group_type == "tunnel_systems":
                V_acc += group["V"]
                A_acc += group["A"]

    Accessible_points = np.flatnonzero(explored)                       #All explored points
    V_B_tot = Get_Boltzmann_volume(grid.E_flat[Accessible_points], T_list)
    histogram = Get_histogram(grid.level_flat[Accessible_points], grid.V_voxel, E_step, N_steps)

    EnGOAT_data["unit_cell"] = {"A_tot": A_tot, "A_acc": A_acc, "V_tot": V_tot, "V_acc": V_acc, "V_UC": V_UC,
                                "V_B_tot": V_B_tot, "histogram": histogram}
    return EnGOAT_data


class Grid_geometry:
    """Grid quantities used by the descriptor functions"""

    def __init__(self, EnGOAT_data, matrices):
        info = data.grid_info(EnGOAT_data)
        self.shape = tuple(int(n) for n in info["shape"])
        self.vectors = info["vectors"]
        self.V_voxel = abs(np.linalg.det(self.vectors))
        a, b, c = self.vectors
        self.face_area = (np.linalg.norm(np.cross(b, c)),               #x-faces
                          np.linalg.norm(np.cross(a, c)),               #y-faces
                          np.linalg.norm(np.cross(a, b)))               #z-faces
        self.E_flat = np.asarray(matrices["Energy"]).ravel(order="C")
        self.level_flat = np.asarray(matrices["Level"]).ravel(order="C")

    def points_by_ID(self, ID_matrix):
        """{ID: flat indices (ascending) of the points with that ID}"""
        flat = np.array(ID_matrix).ravel(order="C")
        order = np.argsort(flat, kind="stable")
        IDs, starts = np.unique(flat[order], return_index=True)
        ends = np.append(starts[1:], len(flat))
        return {int(ID): order[s:e] for ID, s, e in zip(IDs, starts, ends) if ID > 0}

    def neighbours(self, points):
        """Flat indices of the (+a, -a, +b, -b, +c, -c) PBC neighbours of points, shape (len(points), 6)"""
        Na, Nb, Nc = self.shape
        i, rest = np.divmod(points, Nb * Nc)
        j, k = np.divmod(rest, Nc)
        return np.stack([
            (((i + 1) % Na) * Nb + j) * Nc + k, (((i - 1) % Na) * Nb + j) * Nc + k,
            (i * Nb + (j + 1) % Nb) * Nc + k, (i * Nb + (j - 1) % Nb) * Nc + k,
            (i * Nb + j) * Nc + (k + 1) % Nc, (i * Nb + j) * Nc + (k - 1) % Nc], axis=1)

    def area(self, points, outside):
        """Surface area of the point set. outside(neighbour flat indices) -> bool array.
        Faces are added in the same order as the original point-by-point loop (identical rounding)."""
        if len(points) == 0:
            return 0.0
        is_outside = outside(self.neighbours(points))
        bc, ac, ab = self.face_area
        contributions = is_outside * np.array([bc, bc, ac, ac, ab, ab])
        return float(np.cumsum(np.concatenate(([0.0], contributions.ravel())))[-1])


def fill_descriptors(entry, grid, points, ID_matrix, ID, V_UC, E_step, N_steps, T_list):
    flat_IDs = np.asarray(ID_matrix).ravel(order="C")
    entry["V"] = len(points) * grid.V_voxel
    entry["A"] = grid.area(points, lambda neighbours: flat_IDs[neighbours] != ID)
    entry["V_rel"] = entry["V"] / V_UC
    entry["A_rel"] = entry["A"] / V_UC
    entry["histogram"] = Get_histogram(grid.level_flat[points], grid.V_voxel, E_step, N_steps)
    entry["V_B"] = Get_Boltzmann_volume(grid.E_flat[points], T_list)


def group_descriptors(EnGOAT_data, group, grid, matrices, V_UC, T_list):
    """Volumes, histograms and Boltzmann volumes of a group are the sums over its basins and transition states"""
    V = 0
    V_B = {T: 0.0 for T in T_list}
    histogram = defaultdict(float)
    members = [EnGOAT_data["basin_data"][ID] for ID in sorted(EnGOAT_data["basin_data"]) if ID in group["basin_list"]] + \
              [EnGOAT_data["TS_data"][ID] for ID in sorted(EnGOAT_data["TS_data"]) if ID in group["TS_list"]]
    for member in members:
        V += member["V"]
        for T in T_list:
            V_B[T] += member["V_B"][T]
        for edge, count in member["histogram"].items():
            histogram[edge] += count

    B_IDs = np.array(group["basin_list"])
    TS_IDs = np.array(group["TS_list"])
    Basin_flat = np.asarray(matrices["Basin"]).ravel(order="C")
    TS_flat = np.asarray(matrices["TS"]).ravel(order="C")
    points = np.concatenate([np.flatnonzero(np.isin(Basin_flat, B_IDs)), np.flatnonzero(np.isin(TS_flat, TS_IDs))])
    A = grid.area(points, lambda nb: ~np.isin(Basin_flat[nb], B_IDs) & ~np.isin(TS_flat[nb], TS_IDs))

    group["V"] = V
    group["A"] = A
    group["V_rel"] = V / V_UC
    group["A_rel"] = A / V_UC
    group["histogram"] = histogram
    group["V_B"] = V_B


def Get_Boltzmann_volume(energies, T_list):
    V_B = {}
    for T in T_list:
        Beta = 1 / (constants.R * T)
        V_B[T] = np.sum(np.exp(-1000 * Beta * energies))
    return V_B


def Get_histogram(levels, V_voxel, E_step, N_steps):
    """Volume of the points per energy level, {E: V}, one bin for each level 1..N_steps.
    Level l contains the points with (l-1)*E_step < E <= l*E_step and is keyed by its upper edge l*E_step."""
    counts = np.bincount(levels, minlength=N_steps + 1)[1:N_steps + 1]
    volumes = counts * V_voxel
    edges = (np.arange(N_steps + 1) * E_step)[1:]
    return {float(edge): float(volume) for edge, volume in zip(edges, volumes)}


def add_temperatures(EnGOAT_data, matrices, T_list):
    """Compute Boltzmann weighted volumes for additional temperatures (used by the standalone kMC module)."""
    new = [T for T in T_list if T not in EnGOAT_data["metadata"]["temperature_list"]]
    if not new:
        return EnGOAT_data
    EnGOAT_data["metadata"]["temperature_list"] = list(EnGOAT_data["metadata"]["temperature_list"]) + new
    return get_topological_descriptors(EnGOAT_data, matrices, EnGOAT_data["metadata"]["temperature_list"])


def main(argv=None):
    parser = argparse.ArgumentParser(description="Recompute the topological descriptors of an EnGOAT analysis.")
    parser.add_argument("data_file", nargs="?", default=data.DATA_FILE, help="EnGOAT_data.json (default: ./EnGOAT_data.json)")
    parser.add_argument("--temperatures", type=float, nargs="+", help="Temperatures for the Boltzmann weighted volumes")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    EnGOAT_data, matrices = data.load(args.data_file)
    if args.temperatures:
        EnGOAT_data["metadata"]["temperature_list"] = [int(T) if float(T).is_integer() else T for T in args.temperatures]
    get_topological_descriptors(EnGOAT_data, matrices)
    data.save(EnGOAT_data, folder=_folder(args.data_file))
    logger.info("Topological descriptors updated.")


def _folder(path):
    import os
    return path if os.path.isdir(path) else (os.path.dirname(os.path.abspath(path)))


if __name__ == "__main__":
    main()
