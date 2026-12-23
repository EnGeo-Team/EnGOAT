"""
Minimum energy pathways (MEPs) of the tunnel systems along a, b and c.

Input : EnGOAT_data (tunnel_systems with graph_network, basin_data, TS_data, metadata)
Output: the same EnGOAT_data with tunnel_systems[ID]["MEPs"] filled in.

Standalone:
    python -m FES_analysis.PBC_minimax EnGOAT_data.json
"""
import argparse
import heapq
import itertools
import logging
import os

import numpy as np

from FES_analysis import data
from FES_analysis import Organize_TuTraSt
from FES_analysis import energy_units

from FES_analysis.logformat import LINE, kv
logger = logging.getLogger("EnGOAT." + __name__.rsplit(".", 1)[-1])      #child of the "EnGOAT" logger (output.log, GUI)

AXES = ("a", "b", "c")


def minimax_periodic(adj, source, target_offset):
    """Path from source back to source (target_offset unit cells further along one axis) whose
    highest barrier is as low as possible. Among paths with the same barrier, fewer steps are preferred.

    adj: {node: [(next_node, barrier, boundary_crossing, transition_id), ...]}
    Returns (barrier, path) with path = [(node, transition_id, crossing), ...], or (inf, None).
    """
    source_state = (source, 0)
    cost = {source_state: (0.0, 0)}                                     #(highest barrier, number of steps)
    parent = {source_state: (None, None, 0)}                            #previous_state, transition_id, boundary_crossing
    order = itertools.count()                                           #Deterministic tie breaking (independent of node labels)
    pq = [(0.0, 0, next(order), source_state)]

    OFFSET_LIMIT = abs(target_offset) + 2                               #Safety margin

    while pq:
        c, steps, _, (u, offset) = heapq.heappop(pq)

        if cost[(u, offset)] < (c, steps):
            continue

        if u == source and offset >= target_offset:                     #Goal reached
            path = []
            state = (u, offset)
            while state is not None:
                node, off = state
                prev_state, trans_id, crossing = parent[state]
                path.append((node, trans_id, crossing))
                state = prev_state
            path.reverse()
            return c, path

        for v, w, shift, trans_id in adj[u]:
            new_offset = offset + shift
            if abs(new_offset) > OFFSET_LIMIT:
                continue
            state_v = (v, new_offset)
            new_cost = (max(c, w), steps + 1)
            if state_v not in cost or new_cost < cost[state_v]:
                cost[state_v] = new_cost
                parent[state_v] = ((u, offset), trans_id, shift)        #shift already represents boundary crossing info
                heapq.heappush(pq, (new_cost[0], new_cost[1], next(order), state_v))

    return float("inf"), None


def get_MEPs(EnGOAT_data):
    """Find the minimum energy pathway of every tunnel system along a, b and c.
    Logs the tunnel system blocks of the TuTraSt analysis section.
    Returns {tunnel_ID: {"a": Ea_a, "b": Ea_b, "c": Ea_c}} (E_cutoff where no path exists)."""
    metadata = EnGOAT_data["metadata"]
    E_step = metadata["E_step"]
    E_cutoff = float(metadata["E_cutoff"])
    V_UC = EnGOAT_data["unit_cell"]["V_UC"]
    margin = metadata.get("E_threshold", E_step)                         #Paths whose barriers differ by at most this energy are compared by length

    barriers = {}
    for tunnel_ID, tunnel_system in EnGOAT_data["tunnel_systems"].items():
        logger.info(LINE)
        logger.info(f"Tunnel system {tunnel_ID}")
        kv(logger, "Volume:", f"{tunnel_system['V']:.4f}", f"A^3 ({100 * tunnel_system['V'] / V_UC:.2f} %)")
        kv(logger, "Surface area:", f"{tunnel_system['A']:.4f}", f"A^2 ({tunnel_system['A'] / V_UC:.4f} A^2/A^3)")
        kv(logger, "Lowest energy:", energy_units.text(tunnel_system["E_min"], 4), energy_units.unit())
        kv(logger, "Dimensionality:", tunnel_system["dimensionality"])
        logger.info(f"{'Direction':<12} {f'Barrier dE ({energy_units.unit()})':>22}")

        # Graph of all transitions, one per axis: {basin: [(end basin, dE, crossing along axis, TS)]}
        graphs = [{str(B): [] for B in tunnel_system["basin_list"]} for _ in AXES]
        for process in Organize_TuTraSt.processes(EnGOAT_data, tunnel_ID):
            for axis in range(3):
                graphs[axis][str(process["start"])].append(
                    (str(process["end"]), float(process["dE"]), int(process["cross_vector"][axis]), int(process["TS"])))

        directions = np.array(tunnel_system["directions"])
        energies = np.array(tunnel_system["direction_breakthroughs"]) * E_step
        directions, energies = directions[np.argsort(energies)], np.sort(energies)

        # Minimax search for the lowest barrier along each axis with a breakthrough: the lowest barrier of the paths
        # from every basin; the MEP is the shortest of the paths within margin of it (fewest hops, then lowest barrier)
        Ea = [E_cutoff, E_cutoff, E_cutoff]
        paths = [None, None, None]
        for axis in range(3):
            if not any(d[axis] != 0 for d in directions):
                continue
            candidates = []
            for cluster in tunnel_system["basin_list"]:
                E_barrier, possible_path = minimax_periodic(graphs[axis], str(cluster), 1)
                if possible_path is not None:
                    candidates.append((E_barrier, possible_path))
            if candidates:
                lowest = min(E_barrier for E_barrier, _ in candidates)
                Ea[axis] = min(lowest, E_cutoff)
                paths[axis] = min((candidate for candidate in candidates if candidate[0] <= lowest + margin),
                                  key=lambda candidate: (len(candidate[1]), candidate[0]))[1]

        for direction in directions:
            E_abc = np.array([E_cutoff, E_cutoff, E_cutoff])
            for axis in range(3):
                if direction[axis]:
                    E_abc[axis] = Ea[axis]
            logger.info(f"{str(direction):<12} {energy_units.text(min(E_abc), 4):>22}")

        # Save the minimum energy pathways along a, b, c (if they exist)
        MEPs = {}
        for axis, path in enumerate(paths):
            if path:
                MEPs[AXES[axis]] = {"path": [
                    {"start_basin": int(path[idx][0]), "end_basin": int(path[idx + 1][0]),
                     "transition_state": int(path[idx + 1][1]), "crossing": int(path[idx + 1][2])}
                    for idx in range(len(path) - 1)]}
        tunnel_system["MEPs"] = MEPs
        barriers[tunnel_ID] = dict(zip(AXES, Ea))
    return barriers


def main(argv=None):
    parser = argparse.ArgumentParser(description="Recompute the minimum energy pathways of an EnGOAT analysis.")
    parser.add_argument("data_file", nargs="?", default=data.DATA_FILE, help="EnGOAT_data.json (default: ./EnGOAT_data.json)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    EnGOAT_data, _ = data.load(args.data_file, matrices=False)
    get_MEPs(EnGOAT_data)
    folder = args.data_file if os.path.isdir(args.data_file) else os.path.dirname(os.path.abspath(args.data_file))
    data.save(EnGOAT_data, folder=folder)


if __name__ == "__main__":
    main()
