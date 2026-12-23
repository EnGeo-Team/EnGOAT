"""
EnGOAT data model
=================

Two kinds of data live in EnGOAT:

1. EnGOAT_data (a plain dictionary)
   The results of the analysis, structured exactly like EnGOAT_data.json:

       EnGOAT_data = {
           "metadata":        {...},                       # grid and run parameters
           "unit_cell":       {...},                       # global descriptors
           "atoms":           {...},                       # atoms read from the .cube file
           "basin_data":      {basin_ID: {...}},           # one entry per basin (basins are numbered 1..N)
           "TS_data":         {TS_ID: {...}},              # one entry per transition state
           "tunnel_systems":  {tunnel_ID: {...}},          # percolating groups of basins
           "isolated_groups": {group_ID: {...}},           # non-percolating groups of basins
           "kMC_data":        {T: {...}} or None,          # diffusion coefficients
       }

   Every module after the grid exploration reads and writes this dictionary,
   so saving it is a plain json.dump and every module can be run on its own
   from a saved EnGOAT_data.json (see save() / load() below).

2. matrices (a plain dictionary of 3D numpy arrays, saved as NumPy_matrices/*.npy)

       matrices = {
           "Energy": Energy_matrix,     # energies (float), clipped at E_cutoff
           "Level":  level_matrix,      # energy levels (int)
           "Basin":  Basin_matrix,      # basin ID of each point (-1 = transition state point, 0 = unexplored)
           "TS":     TS_matrix,         # transition state ID of each point (0 = not a TS point)
           "Tunnel": Tunnel_matrix,     # tunnel system ID of each point (0 = none)
       }

The grid exploration (flood_level / grow_clusters / Organize_TuTraSt) needs a lot of
temporary bookkeeping that is never saved (cluster point lists, crossing information,
transition state points, tunnels, ...). This working memory lives in a TuTraSt_state
object, which replaces the module-level globals and class-level lists used previously.
For speed, its grid matrices are stored as flat Python lists (index p = (i*Nb + j)*Nc + k,
i.e. numpy C order); they are converted back to numpy arrays at the end.

WARNING: basin == cluster in the code!
"""

import os
import json
import numpy as np

MATRIX_FILES = {                                                        #Key in the matrices dictionary -> file name in the NumPy_matrices folder
    "Level": "Level_matrix.npy",
    "Basin": "Basin_matrix.npy",
    "TS": "TS_matrix.npy",
    "Tunnel": "Tunnel_matrix.npy",
    "Energy": "Energy_matrix.npy",
}
DATA_FILE = "EnGOAT_data.json"
MATRIX_FOLDER = "NumPy_matrices"


# ----------------------------------------------------------------------------------------------
# Working memory of the grid exploration
# ----------------------------------------------------------------------------------------------

class TuTraSt_state:
    """Working memory of the TuTraSt grid exploration (one per E_step attempt)."""

    def __init__(self, Energy_matrix, level_matrix):
        self.shape = tuple(int(n) for n in Energy_matrix.shape)        #Grid shape (Na, Nb, Nc)
        Na, Nb, Nc = self.shape
        N = Na * Nb * Nc

        self.E = Energy_matrix.ravel(order="C").tolist()               #Energy of each point (flat list)
        self.level = level_matrix.ravel(order="C").tolist()            #Energy level of each point (flat list)

        self.Cluster_level = [0] * N                                    #Level at which each point was assigned to a cluster (0 = unexplored)
        self.Cluster_ID = [0] * N                                       #Cluster ID of each point (set to -1 for TS points at the end of the organization)
        self.TS_level = [0] * N                                         #Level at which each point became a TS point (0 = not a TS point)
        self.TS_ID = [0] * N                                            #Transition state ID of each point (filled in Organize_transition_states)
        self.cross_i = [0] * N                                          #Crossing information of each point in a, b and c direction
        self.cross_j = [0] * N
        self.cross_k = [0] * N

        self.Cluster_list = []                                          #List of all identified clusters (index = ID-1)
        self.Cluster_families = []                                      #List of sets with IDs of merged clusters (cluster families)
        self.family_of = {}                                             #Cluster ID -> the cluster family (set object) it belongs to
        self.TS_point_list = []                                         #List of all transition state points
        self.Tunnel_set = set()                                         #Set of all recorded breakthroughs
        self.total_breakthrough_dimension = [0, 0, 0]                   #Breakthrough directions recorded so far (1 if any breakthrough along a, b, c)
        self.zero_barrier_warnings = set()                              #Directions for which a zero barrier tunnel warning was given

        self.family_merges = []                                         #(cluster ID, cluster ID, level) whenever two cluster families join
        self.absorbed_into = {}                                         #Cluster ID -> ID of the cluster that absorbed it (combine)
                                                                        #(both for the energy level views, FES_analysis/levels.py)

        self.Transition_state_list = []                                 #Filled in Organize_transition_states
        self.Tunnel_system_list = []                                    #Filled in Organize_tunnel_systems
        self.Isolated_group_list = []

    def coordinates(self, p):
        """Flat index -> (i, j, k)"""
        Nb, Nc = self.shape[1], self.shape[2]
        i, rest = divmod(p, Nb * Nc)
        j, k = divmod(rest, Nc)
        return (i, j, k)

    def matrix(self, flat_list, dtype=np.int64):
        """Flat list -> 3D numpy array (Fortran ordered, as in the original code)"""
        return np.asfortranarray(np.array(flat_list, dtype=dtype).reshape(self.shape))


class Cluster:                                                          #Each cluster (=basin) formed during the exploration:
    __slots__ = ("ID", "points", "boundary_flags", "E_min", "center", "active", "boundary")

    def __init__(self, ID, points, boundary_flags, E_min, center):
        self.ID = ID                                                    #Identity number
        self.points = points                                            #List of flat indices of the points in the cluster
        self.boundary_flags = boundary_flags                            #1 if the corresponding point lies at the cluster boundary, 0 if not
        self.E_min = E_min                                              #Energy of the lowest energy point in the cluster
        self.center = center                                            #Coordinates (i, j, k) of the lowest energy point
        self.active = True                                              #False once the cluster has been combined with another one
        self.boundary = False                                           #True if the cluster touches the unit cell boundary


class TS_point:                                                         #Each transition state point:
    __slots__ = ("p", "clusters", "organized", "cross_vector")

    def __init__(self, p, cluster1, cluster2, cross_vector=None):
        self.p = p                                                      #Flat index of the point
        self.clusters = {cluster1, cluster2}                            #IDs of the clusters separated by this point (-1 for single cluster tunnels)
        self.organized = False                                          #Flag used when organizing points into transition states
        self.cross_vector = cross_vector                                #Crossing information (single cluster tunnels only)


class Transition_state:                                                 #TS points between a pair of clusters, organized into a surface:
    __slots__ = ("ID", "clusters", "points", "E_min", "Process_cross_vector")

    def __init__(self, ID, clusters, points, E_min):
        self.ID = ID                                                    #Identity number
        self.clusters = clusters                                        #Tuple (cluster1, cluster2); -1 marks a single cluster tunnel
        self.points = points                                            #Flat indices of the points belonging to the transition state
        self.E_min = E_min                                              #Energy of the lowest energy point of the transition state
        self.Process_cross_vector = None                                #PBC crossing information (cluster1 -> cluster2)


class Tunnel:                                                           #Each recorded breakthrough:
    def __init__(self, direction, cluster, level):
        self.direction = direction                                      #Direction of the tunnel, e.g. (1, 0, 0)
        self.cluster = cluster                                          #Cluster in which the breakthrough was found
        self.level = level                                              #Level at which it was found

    def __eq__(self, other):                                            #Duplicate checking in Tunnel_set
        if not isinstance(other, Tunnel):
            return False
        return (self.direction == other.direction and
                self.cluster == other.cluster and
                self.level == other.level)

    def __hash__(self):
        return hash((self.direction, self.cluster, self.level))


class Group:                                                            #A tunnel system or an isolated group of clusters
    __slots__ = ("ID", "cluster_family", "height", "directions", "direction_breakthroughs",
                 "dimension", "transition_state_list", "process_list")

    def __init__(self, ID, cluster_family, height, transition_state_list, process_list,
                 directions=None, direction_breakthroughs=None):
        self.ID = ID
        self.cluster_family = cluster_family                            #List of cluster IDs in the group
        self.height = height                                            #Energy of the lowest energy point in the group
        self.transition_state_list = transition_state_list              #List of TS IDs in the group
        self.process_list = process_list                                #List of processes (dicts, see Organize_TuTraSt.get_process_list)
        self.directions = directions                                    #Tunnel systems only: breakthrough directions (np.array)
        self.direction_breakthroughs = direction_breakthroughs          #Tunnel systems only: level of the first breakthrough per direction
        self.dimension = None if directions is None else int(np.linalg.matrix_rank(directions))


# ----------------------------------------------------------------------------------------------
# Saving and loading (EnGOAT_data.json + NumPy_matrices)
# ----------------------------------------------------------------------------------------------

class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        return super().default(obj)


def save(EnGOAT_data, matrices=None, folder="."):
    """Write EnGOAT_data.json (and the NumPy_matrices folder, if matrices are given) to folder."""
    if matrices is not None:
        os.makedirs(os.path.join(folder, MATRIX_FOLDER), exist_ok=True)
        for key, file_name in MATRIX_FILES.items():
            if key in matrices:
                np.save(os.path.join(folder, MATRIX_FOLDER, file_name), np.asfortranarray(matrices[key]))
    with open(os.path.join(folder, DATA_FILE), "w", encoding="utf-8") as f:
        json.dump(EnGOAT_data, f, cls=NumpyEncoder, indent=4)


def load(path=".", matrices=True):
    """Read EnGOAT_data.json (path = the file or its folder) and, optionally, the NumPy matrices.
    JSON turns all dictionary keys into strings; they are converted back here, so that a loaded
    EnGOAT_data is indistinguishable from the one produced by EnGOAT.run()."""
    data_file = os.path.join(path, DATA_FILE) if os.path.isdir(path) else path
    folder = os.path.dirname(os.path.abspath(data_file))
    with open(data_file, encoding="utf-8") as f:
        EnGOAT_data = restore_types(json.load(f))
    loaded = None
    if matrices:
        loaded = {key: np.load(os.path.join(folder, MATRIX_FOLDER, file_name))
                  for key, file_name in MATRIX_FILES.items()
                  if os.path.exists(os.path.join(folder, MATRIX_FOLDER, file_name))}
    return EnGOAT_data, loaded


def restore_types(EnGOAT_data):
    """Convert string keys from JSON back into their in-memory types."""
    temperatures = {str(T): T for T in EnGOAT_data["metadata"].get("temperature_list", [])}

    def T_keys(d):
        return None if d is None else {temperatures.get(k, _number(k)): v for k, v in d.items()}

    def float_keys(d):
        return None if d is None else {float(k): v for k, v in d.items()}

    def descriptors(entry):
        if "histogram" in entry:
            entry["histogram"] = float_keys(entry["histogram"])
        if "V_B" in entry:
            entry["V_B"] = T_keys(entry["V_B"])
        return entry

    unit_cell = EnGOAT_data.get("unit_cell")
    if unit_cell:
        unit_cell["V_B_tot"] = T_keys(unit_cell.get("V_B_tot"))
        unit_cell["histogram"] = float_keys(unit_cell.get("histogram"))

    for atom in EnGOAT_data.get("atoms", {}).values():
        atom["center"] = tuple(atom["center"])

    EnGOAT_data["basin_data"] = {int(ID): descriptors(B) for ID, B in EnGOAT_data["basin_data"].items()}
    for B in EnGOAT_data["basin_data"].values():
        B["center"] = tuple(B["center"])

    EnGOAT_data["TS_data"] = {int(ID): descriptors(TS) for ID, TS in EnGOAT_data["TS_data"].items()}
    for TS in EnGOAT_data["TS_data"].values():
        TS["basins"] = tuple(TS["basins"])
        TS["start_center"] = tuple(TS["start_center"])
        TS["end_center"] = tuple(TS["end_center"])

    for group_type in ("tunnel_systems", "isolated_groups"):
        EnGOAT_data[group_type] = {int(ID): descriptors(G) for ID, G in EnGOAT_data[group_type].items()}

    if EnGOAT_data.get("kMC_data"):
        EnGOAT_data["kMC_data"] = T_keys(EnGOAT_data["kMC_data"])
        for T_data in EnGOAT_data["kMC_data"].values():
            T_data["tunnel_systems"] = {int(ID): v for ID, v in T_data["tunnel_systems"].items()}
    return EnGOAT_data


def _number(text):
    try:
        return int(text)
    except ValueError:
        return float(text)


def grid_info(EnGOAT_data):
    """Grid information needed by the analysis modules, taken from the metadata."""
    metadata = EnGOAT_data["metadata"]
    return {
        "shape": np.array(metadata["grid_shape"]),
        "vectors": np.array(metadata["grid_vectors"]),
        "voxel_size": np.array(metadata["grid_spacing"]),
        "V_voxel": metadata["V_voxel"],
    }


class EnGOATCancelled(Exception):
    """Raised when a run is stopped through its stop_event (e.g. the Stop button of the GUI)."""
