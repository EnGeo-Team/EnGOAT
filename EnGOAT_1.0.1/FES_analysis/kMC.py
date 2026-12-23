"""
Kinetic Monte Carlo simulations of diffusion through the tunnel systems.

Input : EnGOAT_data (tunnel_systems with graph_network, basin_data, TS_data, unit_cell, metadata) + matrices
Output: EnGOAT_data["kMC_data"] = {T: {"D_tot": {...}, "tunnel_systems": {ID: {"weight", "directions"}}}}

On earlier results (e.g. new temperatures without repeating the TuTraSt analysis): run_on_results(), used by
Diffusion > Run kMC simulations in the application and by the command line (RunFromClient/run_kmc.py calls main):
    python -m FES_analysis.kMC input.json                      the "kmc" block of input.json
    python -m FES_analysis.kMC input.json --temperatures 800 900 --seed 1
    python -m FES_analysis.kMC --data results/ --temperatures 300 400 --mass 0.01604     (no input.json)
"""
import argparse
import bisect
import logging
import os
import random
import time

import numpy as np
from scipy import constants

from FES_analysis import data
from FES_analysis import Organize_TuTraSt
from FES_analysis import get_topological_descriptors

from FES_analysis.logformat import LINE, header, kv, done
logger = logging.getLogger("EnGOAT." + __name__.rsplit(".", 1)[-1])      #child of the "EnGOAT" logger (output.log, GUI)

DIRECTIONS = ("a", "b", "c", "x", "y", "z")
LOG_FILE = "kmc.log"                                                    #log of kMC runs on earlier results, next to them


def run_kMC(EnGOAT_data, matrices, T_list, N_kMC_steps, N_kMC_runs, particle_mass, stop_event=None, progress=None,
            step_progress=None):
    """Compute rate constants and run kMC simulations for every tunnel system at every temperature.
    Stores and returns EnGOAT_data["kMC_data"].
    progress: optional callable(T, results at T), called as soon as each temperature is finished.
    step_progress: optional callable(T, tunnel_ID, run, N_runs, step, N_steps), called during the random walks
                   (every 65536 steps), e.g. to show a live progress line."""

    get_topological_descriptors.add_temperatures(EnGOAT_data, matrices, T_list)    #Boltzmann volumes for new temperatures
    grid = data.grid_info(EnGOAT_data)
    tunnel_systems = EnGOAT_data["tunnel_systems"]
    V_B_tot = EnGOAT_data["unit_cell"]["V_B_tot"]

    E_flat = np.asarray(matrices["Energy"]).ravel(order="C")
    basin_points = _points_by_ID(matrices["Basin"])
    TS_points = _points_by_ID(matrices["TS"])
    Na, Nb, Nc = (int(n) for n in grid["shape"])

    kappa = 0.5                                                         #Value for an ideal transition state
    mean_voxel_size = sum(grid["voxel_size"]) * 10**(-10) / 3           #Mean voxel dimension in meters
    D_tot_arrays = {d: np.zeros((len(T_list), len(tunnel_systems), 2)) for d in DIRECTIONS + ("3D",)}

    Diffusion = {}
    for T_idx, T in enumerate(T_list):
        timer_kMC = time.process_time()
        header(logger, f"kMC SIMULATIONS (T = {T:g} K)")
        kv(logger, "Number of runs:", N_kMC_runs)
        kv(logger, "Number of steps:", f"{N_kMC_steps:,}")
        Beta = 1 / (constants.R * T)
        prefactor = kappa * np.sqrt(1. / (Beta * 2. * np.pi * particle_mass))

        Diffusion[T] = {"D_tot": {}, "tunnel_systems": {}}

        for tunnel_idx, (tunnel_ID, tunnel_system) in enumerate(tunnel_systems.items()):

            weight = tunnel_system["V_B"][T] / V_B_tot[T]                #Boltzmann weighted volume fraction of the tunnel system

            logger.info(LINE)
            logger.info(f"Tunnel system {tunnel_ID}")
            kv(logger, "Boltzmann weight:", f"{weight:.4g}")
            logger.info(f"{'Run':>8} {'D_a (cm^2/s)':>15} {'D_b (cm^2/s)':>15} {'D_c (cm^2/s)':>15} {'dt(s)':>10} {'Total(s)':>10}")

            process_list = Organize_TuTraSt.processes(EnGOAT_data, tunnel_ID)
            if not process_list:                                        #No transition state: nothing for kMC to hop over
                logger.warning(f"Tunnel system {tunnel_ID} has no transition processes (a tunnel without an energy "
                               f"barrier): no kMC simulation, it is left out of the diffusion coefficients.")
                continue
            for process in process_list:
                E_start = E_flat[(process["start_point"][0] * Nb + process["start_point"][1]) * Nc + process["start_point"][2]]
                TS_sum = np.sum(np.exp(-1000 * Beta * (E_flat[TS_points[process["TS"]]] - E_start)))       #Boltzmann weights of the TS points (relative to the basin minimum)
                cluster_sum = np.sum(np.exp(-1000 * Beta * (E_flat[basin_points[process["start"]]] - E_start))) + TS_sum
                process["k"] = prefactor * TS_sum / cluster_sum / mean_voxel_size
                distance = process["end_point"] + grid["shape"] * process["cross_vector"] - process["start_point"]   #PBC distance between the two basins
                process["distance"] = distance * grid["voxel_size"]

            run_progress = None
            if step_progress is not None:
                run_progress = lambda run, step, T=T, tunnel_ID=tunnel_ID: step_progress(T, tunnel_ID, run, N_kMC_runs, step, N_kMC_steps)
            kMC_results = kMC(tunnel_system, process_list, grid, N_kMC_runs, N_kMC_steps, stop_event, run_progress)

            Diffusion[T]["tunnel_systems"][tunnel_ID] = {"weight": float(weight), "directions": kMC_results}

            for d in DIRECTIONS + ("3D",):
                D_tot_arrays[d][T_idx, tunnel_idx] = weight * np.array([kMC_results[d]["D"], kMC_results[d]["sd"]])

            _log_D(kMC_results, "Average")

        D_tot = {d: {"D": float(np.sum(D_tot_arrays[d][T_idx, :, 0])), "sd": float(np.sum(D_tot_arrays[d][T_idx, :, 1]))}
                 for d in DIRECTIONS + ("3D",)}
        logger.info(LINE)
        logger.info("All tunnel systems (Boltzmann weighted)")
        _log_D(D_tot, "Joint")
        done(logger, f"kMC simulations at T = {T:g} K performed", time.process_time() - timer_kMC)
        Diffusion[T]["D_tot"] = D_tot
        EnGOAT_data["kMC_data"] = merge(EnGOAT_data.get("kMC_data"), {T: Diffusion[T]})  #kept if a later T is stopped
        if progress is not None:
            progress(T, Diffusion[T])

    return Diffusion


def merge(kMC_data, new):
    """kMC results at new temperatures added to earlier ones (a temperature computed again is replaced), by temperature"""
    merged = {**(kMC_data or {}), **new}
    return dict(sorted(merged.items(), key=lambda item: float(item[0])))


def _log_D(results, label):
    """Diffusion coefficients (cm^2/s) in a, b, c, in x, y, z (only if different: non-orthogonal cell) and isotropic"""
    def value(d):
        return f"{results[d]['D']:.3e} +- {results[d]['sd']:.2e}"
    for d in "abc":
        kv(logger, f"{label} D_{d}:", value(d), "cm^2/s")
    if any(value(x) != value(a) for x, a in zip("xyz", "abc")):
        for d in "xyz":
            kv(logger, f"{label} D_{d}:", value(d), "cm^2/s")
    kv(logger, f"{label} D (isotropic):", value("3D"), "cm^2/s")


def _points_by_ID(ID_matrix):
    flat = np.asarray(ID_matrix).ravel(order="C")
    order = np.argsort(flat, kind="stable")
    IDs, starts = np.unique(flat[order], return_index=True)
    ends = np.append(starts[1:], len(flat))
    return {int(ID): order[s:e] for ID, s, e in zip(IDs, starts, ends) if ID > 0}


class basis_site:                                                       #Basin with at least one outgoing process
    def __init__(self, ID, center, process_list, k_sum, cumulative_k):
        self.ID = ID                                                    #Basin ID
        self.center = center                                            #Coordinates of the basin center
        self.process_list = process_list                                #Processes starting in this basin
        self.k_sum = k_sum                                              #Sum of their rate constants
        self.cumulative_k = cumulative_k                                #Running sum of the rate constants (for picking a process)


def kMC(tunnel_system, process_list, grid, N_kMC_runs, N_kMC_steps, stop_event=None, step_progress=None):
    """kMC simulation of one tunnel system at one temperature (rate constants already in process_list).
    step_progress: optional callable(run, step) (run counted from 1), called every 65536 steps."""
    timer_total = time.process_time()
    msd_all_runs = []                                                   #MSD of every run (a b c space)
    msd_xyz_all_runs = []                                               #MSD of every run (x y z space)
    msd_3D_all_runs = []                                                #MSD of every run (isotropic)
    D = np.zeros((N_kMC_runs, 3))                                       #Diffusion coefficient in the a b c directions
    D_xyz = np.zeros((N_kMC_runs, 3))                                   #Diffusion coefficient in the x y z directions
    D_3D = np.zeros((N_kMC_runs))                                       #Isotropic diffusion coefficient

    msd_steps = []                                                      #Log-spaced lag times for computing the MSD
    for log_order in range(int(np.log10(N_kMC_steps / 10)) + 1):
        msd_steps.extend((10 ** log_order) * np.arange(1, 10))
    msd_steps = np.array(msd_steps, dtype=int)

    basis_sites = []
    for cluster_ID in tunnel_system["basin_list"]:
        site_processes = []
        k_sum = 0
        cumulative_k = []
        for process in process_list:
            if process["start"] == cluster_ID:
                site_processes.append(process)
                k_sum += process["k"]
                cumulative_k.append(k_sum)
        if len(site_processes):                                         #Exclude basins without transition processes
            basis_sites.append(basis_site(cluster_ID, site_processes[0]["start_point"], site_processes, k_sum, cumulative_k))
    site_of = {site.ID: site for site in basis_sites}

    #Transformation matrix a b c -> x y z
    voxel_size, shape = grid["voxel_size"], grid["shape"]
    a_vec, b_vec, c_vec = (v / np.linalg.norm(v) for v in grid["vectors"])
    cell_xyz = np.vstack([a_vec * shape[0] * voxel_size[0], b_vec * shape[1] * voxel_size[1], c_vec * shape[2] * voxel_size[2]])
    cell_size_xyz = np.linalg.norm(cell_xyz, axis=0)

    for run in range(N_kMC_runs):
        timer_run = time.process_time()

        # Random walk: the random numbers are drawn in the same order as in the original step loop
        current_site = basis_sites[0]                                   #Arbitrary starting point
        random_time = np.empty(N_kMC_steps - 1)
        rate_sum = np.empty(N_kMC_steps - 1)
        displacement = np.zeros((N_kMC_steps, 3))
        rnd = random.random
        for step in range(1, N_kMC_steps):
            pick_process = current_site.k_sum * rnd()
            process_event = current_site.process_list[bisect.bisect_left(current_site.cumulative_k, pick_process)]
            random_time[step - 1] = rnd()
            rate_sum[step - 1] = current_site.k_sum
            displacement[step] = process_event["distance"]
            current_site = site_of[process_event["end"]]
            if step % 65536 == 0:                                       #Checkpoint: stop request and progress
                if stop_event is not None and stop_event.is_set():
                    raise data.EnGOATCancelled()
                if step_progress is not None:
                    step_progress(run + 1, step)

        trajectory = np.zeros((N_kMC_steps, 4))                         #[time, position a, position b, position c] at every step
        trajectory[1:, 0] = np.cumsum(np.log(1 / random_time) / rate_sum)
        trajectory[:, 1:] = np.cumsum(displacement, axis=0)

        #Transform the trajectory to the cartesian space
        trajectory_xyz = np.zeros_like(trajectory)
        trajectory_xyz[:, 0] = trajectory[:, 0]
        trajectory_xyz[:, 1] = trajectory[:, 1] * a_vec[0] + trajectory[:, 2] * b_vec[0] + trajectory[:, 3] * c_vec[0]
        trajectory_xyz[:, 2] = trajectory[:, 1] * a_vec[1] + trajectory[:, 2] * b_vec[1] + trajectory[:, 3] * c_vec[1]
        trajectory_xyz[:, 3] = trajectory[:, 1] * a_vec[2] + trajectory[:, 2] * b_vec[2] + trajectory[:, 3] * c_vec[2]

        msd = np.zeros((len(msd_steps), 4))                             # columns: [Δt, ⟨Δa²⟩, ⟨Δb²⟩, ⟨Δc²⟩]
        msd_xyz = np.zeros((len(msd_steps), 4))                         # columns: [Δt, ⟨Δx²⟩, ⟨Δy²⟩, ⟨Δz²⟩]
        msd_3D = np.zeros((len(msd_steps), 2))                          # columns: [Δt, ⟨Δr²⟩]

        for k, j in enumerate(msd_steps):
            diff = trajectory[j:, :] - trajectory[:-j, :]
            msd[k, 0] = np.mean(diff[:, 0])
            msd[k, 1] = np.mean(diff[:, 1]**2)
            msd[k, 2] = np.mean(diff[:, 2]**2)
            msd[k, 3] = np.mean(diff[:, 3]**2)

            diff_xyz = trajectory_xyz[j:, :] - trajectory_xyz[:-j, :]
            msd_xyz[k, 0] = np.mean(diff_xyz[:, 0])
            msd_xyz[k, 1] = np.mean(diff_xyz[:, 1]**2)
            msd_xyz[k, 2] = np.mean(diff_xyz[:, 2]**2)
            msd_xyz[k, 3] = np.mean(diff_xyz[:, 3]**2)

            msd_3D[k, 0] = np.mean(diff_xyz[:, 0])
            msd_3D[k, 1] = np.mean(diff_xyz[:, 1]**2 + diff_xyz[:, 2]**2 + diff_xyz[:, 3]**2)

        msd_all_runs.append(msd)
        msd_xyz_all_runs.append(msd_xyz)
        msd_3D_all_runs.append(msd_3D)

        #Diffusion coefficients from the linear range of the MSD (between 1 and 4 unit cells)
        for direction in range(3):
            D[run, direction] = fit_D(msd[:, 0], msd[:, direction + 1], (voxel_size[direction] * shape[direction])**2, 0.5)
            D_xyz[run, direction] = fit_D(msd_xyz[:, 0], msd_xyz[:, direction + 1], (cell_size_xyz[direction])**2, 0.5)
        D_3D[run] = fit_D(msd_3D[:, 0], msd_3D[:, 1], cell_size_xyz[0]**2 + cell_size_xyz[1]**2 + cell_size_xyz[2]**2, 1.0 / 6.0)

        logger.info(
            f"{run+1:8d} "
            f"{D[run, 0]:>15.3e} "
            f"{D[run, 1]:>15.3e} "
            f"{D[run, 2]:>15.3e} "
            f"{time.process_time()-timer_run:>10.2f} "
            f"{time.process_time()-timer_total:>10.2f}")

    kMC_results = {}
    for D_runs, msd_runs, names in ((D, msd_all_runs, "abc"), (D_xyz, msd_xyz_all_runs, "xyz")):
        for i, direction in enumerate(names):
            kMC_results[direction] = {
                "D": float(np.mean(D_runs[:, i])),
                "sd": float(np.std(D_runs[:, i])),
                "MSD": {f"run_{run+1}": {"time": msd_runs[run][:, 0].tolist(), "MSD": msd_runs[run][:, i + 1].tolist()}
                        for run in range(N_kMC_runs)},
            }
    kMC_results["3D"] = {
        "D": float(np.mean(D_3D[:])),
        "sd": float(np.std(D_3D[:])),
        "MSD": {f"run_{run+1}": {"time": msd_3D_all_runs[run][:, 0].tolist(), "MSD": msd_3D_all_runs[run][:, 1].tolist()}
                for run in range(N_kMC_runs)},
    }
    return kMC_results


def fit_D(time_values, msd_values, cell_size_squared, factor):
    """Slope of the MSD between 1 and 4 unit cells; 0 if the walk did not reach 4 unit cells, or if fewer than
    two of the MSD points lie in that range (no line to fit)"""
    cond1 = msd_values > cell_size_squared
    cond2 = msd_values > 4 * cell_size_squared
    idx_start = np.where(cond1)[0][0] if np.any(cond1) else None
    idx_end = np.where(cond2)[0][0] if np.any(cond2) else None
    if idx_end is None or idx_end - idx_start < 2:
        return 0
    slope, intercept = np.polyfit(time_values[idx_start:idx_end], msd_values[idx_start:idx_end], 1)
    return factor * slope * 10**(-16)


def run_from_input(input_file="input.json", data_file=None, seed=None, **overrides):
    """kMC simulations on an earlier TuTraSt analysis (EnGOAT_data.json) with the "kmc" block of input.json (its
    "run" entry is not used here). data_file: EnGOAT_data.json or its folder (default: the folder of input.json).
    overrides: temperatures, steps, runs, particle_mass. Without an input file: the defaults (FES_analysis/defaults.py)
    and the overrides. The diffusion coefficients are added to EnGOAT_data.json (results at other temperatures are
    kept); log: kmc.log next to it. Returns EnGOAT_data."""
    from FES_analysis import defaults, input_file as input_format
    from FES_analysis.scripts import missing, read_input, start_logging, stop_logging

    if input_file and os.path.exists(input_file):
        params, folder, name = read_input(input_file)
        try:
            settings = input_format.kmc_settings(params)
        except (KeyError, ValueError) as error:
            raise SystemExit(f"{name}: {error}")
    else:
        folder, name = os.getcwd(), "-"
        settings = {**defaults.KMC, "particle_mass": defaults.KMC["particle_mass"] or defaults.DEFAULT_MASS}
    settings.update({key: value for key, value in overrides.items() if value is not None})

    data_file = os.path.abspath(data_file or folder)
    if os.path.isdir(data_file):
        data_file = os.path.join(data_file, data.DATA_FILE)
    if not os.path.exists(data_file):
        missing(data_file, "run_tutrast.py", "TuTraSt analysis")
    if seed is not None:
        random.seed(seed)

    handlers = start_logging(os.path.dirname(data_file), LOG_FILE)
    try:
        return run_on_results(data_file, settings["temperatures"], int(settings["steps"]), int(settings["runs"]),
                              float(settings["particle_mass"]), input_name=name, folder=folder)
    finally:
        stop_logging(handlers)


def run_on_results(data_file, temperatures, steps, runs, particle_mass, input_name="-", folder=None, stop_event=None,
                   progress=None, step_progress=None):
    """kMC simulations on the TuTraSt analysis in data_file (EnGOAT_data.json); the results are added to it (results
    at other temperatures are kept). Logs to the "EnGOAT" logger (run_from_input: terminal and kmc.log; the application:
    its output panel and kmc.log). progress, step_progress, stop_event: as in run_kMC. If it is stopped, the
    temperatures that were finished are saved before EnGOATCancelled is raised. Returns EnGOAT_data."""
    data_folder = os.path.dirname(os.path.abspath(data_file))
    folder = os.path.abspath(folder or data_folder)
    shown = os.path.relpath(data_file, folder) if data_folder != folder else data.DATA_FILE

    EnGOAT_data, matrices = data.load(data_file)
    T_list = [int(T) if float(T).is_integer() else float(T) for T in temperatures]
    start = time.time()

    header(logger, "kMC INPUT")
    kv(logger, "Input file:", input_name)
    kv(logger, "TuTraSt analysis:", shown)
    kv(logger, "Tunnel systems:", len(EnGOAT_data["tunnel_systems"]))
    kv(logger, "Temperatures:", ", ".join(f"{T:g}" for T in T_list), "K")
    kv(logger, "Steps, runs:", f"{steps:,}, {runs}")
    kv(logger, "Particle mass:", f"{particle_mass:g}", "kg/mol")
    logger.info(LINE)
    if not EnGOAT_data["tunnel_systems"]:
        logger.info("No tunnel systems: no diffusion, nothing to simulate.")
        return EnGOAT_data

    finished = []                                                       #temperatures done (saved if stopped later)

    def T_done(T, T_data):
        finished.append(T)
        if progress is not None:
            progress(T, T_data)

    try:
        Diffusion = run_kMC(EnGOAT_data, matrices, T_list, steps, runs, particle_mass, stop_event, T_done, step_progress)
    except data.EnGOATCancelled:
        if finished:
            data.save(EnGOAT_data, folder=data_folder)
            logger.info(f"Stopped. Saved in {shown}: T = {', '.join(f'{T:g}' for T in finished)} K")
        raise
    data.save(EnGOAT_data, folder=data_folder)

    header(logger, "DIFFUSION COEFFICIENTS (cm^2/s)")
    logger.info(f"{'T (K)':>8}  " + "  ".join(f"{'D_' + d:>23}" for d in "abc"))
    for T in Diffusion:
        D_tot = Diffusion[T]["D_tot"]
        logger.info(f"{T:8.1f}  " + "  ".join(f"{D_tot[d]['D']:>11.3e} +- {D_tot[d]['sd']:.2e}" for d in "abc"))
    logger.info(LINE)
    kv(logger, "Written:", shown)
    kv(logger, "Total time:", f"{time.time() - start:.1f}", "s (wall)")
    logger.info(LINE)
    return EnGOAT_data


def main(argv=None):
    """python -m FES_analysis.kMC [input.json] (RunFromClient/run_kmc.py)"""
    parser = argparse.ArgumentParser(prog="run_kmc.py", description="kMC simulations on an earlier TuTraSt analysis, "
                                     'with the "kmc" block of input.json (the options below override it)')
    parser.add_argument("input", nargs="?", default="input.json", help="input.json (default: ./input.json; "
                        "without it, the defaults and the options are used)")
    parser.add_argument("--data", help="EnGOAT_data.json or its folder (default: the folder of input.json)")
    parser.add_argument("--temperatures", type=float, nargs="+", help="temperatures (K)")
    parser.add_argument("--steps", type=int, help="kMC steps per run")
    parser.add_argument("--runs", type=int, help="runs per tunnel system and temperature")
    parser.add_argument("--mass", dest="particle_mass", type=float, help="particle mass (kg/mol)")
    parser.add_argument("--seed", type=int, help="random seed (reproducible runs)")
    args = parser.parse_args(argv)
    if os.path.basename(args.input) == data.DATA_FILE:                 #the form of earlier versions: the data file
        args.data, args.input = args.data or args.input, None
    elif not os.path.exists(args.input):
        if args.input != "input.json":
            parser.error(f"{args.input} not found")
        print("No input.json here: the defaults and the options are used.")
    run_from_input(args.input, data_file=args.data, seed=args.seed, temperatures=args.temperatures, steps=args.steps,
                   runs=args.runs, particle_mass=args.particle_mass)
    return 0


if __name__ == "__main__":
    main()
