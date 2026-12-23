"""
EnGOAT - The TuTraSt Algorithm Based Energy GeOmetry Analysis Toolkit

Run from Python (e.g. a script or the GUI):

    import FES_analysis                 # the EnGOAT engine package (from the folder of the EnGOAT application)
    EnGOAT_data, matrices = FES_analysis.run("structure.cube")      # defaults: dynamic E_step (from 1 kJ/mol) and cutoff
    EnGOAT_data, matrices = FES_analysis.run("structure.cube", E_step=0.5, E_cutoff=40.0,
                                       Dynamic_E_step="off", Dynamic_E_cutoff="off")
    EnGOAT_data, matrices = FES_analysis.run_from_input("input.json")

Run from the terminal (from the application folder, or with it on PYTHONPATH):

    python -m FES_analysis                          # reads ./input.json
    python -m FES_analysis path/to/input.json
    python -m FES_analysis --cube structure.cube --E_step 0.5 --E_cutoff 40 --dynamic off --dynamic-cutoff off \
                     --kmc --temperatures 300 400
    python path/to/FES_analysis/EnGOAT_engine.py   # same as python -m FES_analysis
    python RunFromClient/run_engoat.py    # same, from any folder

One step of the workflow at a time (scripts in RunFromClient/, the same input.json; FES_analysis/scripts.py):

    python RunFromClient/run_sampling.py input.json        CIF -> single-particle grid       (Grid_preparation/Grid_sampling/pipeline.py)
    python RunFromClient/run_trajectory.py input.json      MD trajectory -> free energy grid (Grid_preparation/Trajectory_histogram/trajectory.py)
    python RunFromClient/run_multiparticle.py input.json   grid -> corrected grid            (Grid_preparation/Multiparticle_correction/multiparticle.py)
    python RunFromClient/run_tutrast.py input.json         final grid -> TuTraSt analysis    (this module, no kMC)
    python RunFromClient/run_kmc.py input.json             TuTraSt analysis -> kMC           (FES_analysis/kMC.py)

Pipeline (each step reads and writes the EnGOAT_data dictionary, see data.py):

    Read_cube_data          .cube file -> energies, grid, atoms
    TuTraSt_analysis        level-by-level exploration, each level in the order of the energies (flood_level)
    Organize_TuTraSt        transition states, tunnel systems, processes, basin relabelling
    get_topological_descriptors
    PBC_minimax             minimum energy pathways
    levels                  records for the energy level views (the result at lower levels, FES_analysis/levels.py)
    kMC                     diffusion coefficients (optional)

Streaming the results while the analysis runs (used by the EnGOAT application):
run(..., progress=callback) calls callback(stage, payload) as soon as each part is available:

    "sampling"  {"done", "total", "what"}             grid sampling of a CIF file (run(..., sampling=...)): "points"
                                                      calculated, or "MC cycles" of the multi-particle correction
    "cube"      {"atoms", "metadata"}                 atoms and grid, right after reading the cube file
    "levels"    {"level_matrix", "energy_matrix", "metadata"}   level and (clipped) energy matrix, once the energy step is final
    "level"     {"level", "level_min", "level_max"}   after every explored energy level (progress)
    "TuTraSt"   {"EnGOAT_data", "matrices"}           basins, transition states, tunnel systems, MEPs
    "kMC"       {"temperature", "kMC_data"}           after the kMC simulations at each temperature
    "kMC_step"  {"temperature", "tunnel_system", "run", "N_runs", "step", "N_steps"}
                                                      during the kMC random walks (every 65536 steps)
The callback runs in the process/thread of the analysis; it must not modify the payload.
"""
import os
import sys

if __name__ == "__main__" and not __package__:                          #Started as a script: import the engine package instead
    _here = os.path.dirname(os.path.abspath(__file__))
    sys.path = [p for p in sys.path if os.path.abspath(p or ".") != _here]
    sys.path.insert(0, os.path.dirname(_here))
    from FES_analysis.EnGOAT_engine import main
    sys.exit(main())

import argparse
import json
import logging
import random
import time
from datetime import datetime
from enum import IntEnum

import numpy as np

from FES_analysis import data
from FES_analysis import defaults
from FES_analysis.defaults import is_on, on_off, symmetry_mode
from FES_analysis import Read_cube_data
from FES_analysis import flood_level
from FES_analysis import grow_clusters
from FES_analysis import Organize_TuTraSt
from FES_analysis import get_topological_descriptors
from FES_analysis import PBC_minimax
from FES_analysis import small_basins as small_basins_tools
from FES_analysis import kMC
from FES_analysis import smooth_surfaces
from FES_analysis import levels as level_analysis
from FES_analysis.logformat import LINE, header, kv, xyz, done
from FES_analysis.cube_files import write_derived_cube
from FES_analysis import energy_units
from FES_analysis.energy_units import g as E_g, text as E_text, unit as unit_name      #energies in output.log

logger = logging.getLogger("EnGOAT")


class AutoCorrect(IntEnum):
    OFF = 0
    ADJUST = 1
    STOP_AT_BREAKTHROUGH = 2


AUTOCORRECT = {
    "off": AutoCorrect.OFF,
    "on": AutoCorrect.ADJUST,
    "stop_at_breakthrough": AutoCorrect.STOP_AT_BREAKTHROUGH,
}

SMALL_BASINS = defaults.TUTRAST["Small_basins"]    #basins of at most this many grid points are noise (small_basins.py)


def run(cube_file, E_step=None, E_cutoff=None, E_unit="kJ/mol", Analysis_unit=defaults.TUTRAST["Analysis_unit"],
        E_threshold=defaults.TUTRAST["E_threshold"],
        Dynamic_E_step=on_off(defaults.TUTRAST["Dynamic_E_step"]),
        Dynamic_E_cutoff=on_off(defaults.TUTRAST["Dynamic_E_cutoff"]),
        run_kMC=defaults.KMC["run"], temperatures=tuple(defaults.KMC["temperatures"]), kMC_steps=defaults.KMC["steps"],
        kMC_runs=defaults.KMC["runs"], particle_mass=None,
        output_dir=None, log_file="output.log", console=True, log_handler=None, stop_event=None,
        seed=None, save=True, input_name="-", progress=None, sampling=None,
        Apply_symmetry=on_off(defaults.TUTRAST["Apply_symmetry"]), Multiparticle=None,
        Small_basins=SMALL_BASINS, reused_grid=None, input_warnings=None):
    """Run the complete EnGOAT analysis of a .cube file.

    Parameters
    ----------
    cube_file       path to the .cube file
    E_step          energy step between levels (in Analysis_unit); with Dynamic_E_step "on" (default) the starting
                    step. None: the default of FES_analysis/defaults.py (1 kJ/mol, converted to Analysis_unit)
    E_cutoff        energy cutoff (in Analysis_unit), or "zero": one level below absolute zero energy ("auto": the old
                    name) (e.g. cube minimum -6.7 kJ/mol, E_step 0.5 -> cutoff 6.5 kJ/mol). None: the default
    E_unit          energy unit of the cube file: "kJ/mol", "kcal/mol", "Ry", "eV" or "Hartree"
    E_threshold     "E_step" (default): the energy step, or an energy (in Analysis_unit): two basins that meet with a
                    barrier below it are combined into one, a breakthrough within one basin gets a transition state if its
                    barrier exceeds it, and the minimum energy pathway is the shortest of the paths whose barriers are
                    within it of the lowest one (FES_analysis/flood_level.py, PBC_minimax.py)
    Analysis_unit   unit of E_step and E_cutoff and of the energies in output.log (FES_analysis/energy_units.py);
                    the results (EnGOAT_data.json) stay in kJ/mol, with the unit in metadata["analysis_unit"]
    Dynamic_E_step  "off", "on" (adjust E_step so that the first breakthrough lies between levels
                    DYNAMIC_STEP_LEVELS, 5 and 10)
                    or "stop_at_breakthrough"
    Dynamic_E_cutoff "off" or "on": the cutoff becomes DYNAMIC_CUTOFF_FACTOR (5) x the energy of the first
                    breakthrough (measured from the grid minimum, i.e. 25-50 levels with the dynamic energy step);
                    E_cutoff is then only used if no breakthrough is found below DYNAMIC_CUTOFF_SEARCH kJ/mol.
                    The dynamic cutoff is capped at the highest energy below the walls (WALL_THRESHOLD): for MD and
                    multi-particle grids the sampling limit RT ln(N_max / N_min), above which there are only walls
    run_kMC, temperatures, kMC_steps, kMC_runs, particle_mass (kg/mol; None: Li+, defaults.DEFAULT_MASS)
                    kinetic Monte Carlo settings (the defaults of all parameters: FES_analysis/defaults.py)
    output_dir      where output.log, EnGOAT_data.json and NumPy_matrices/ are written
                    (default: the folder of the cube file)
    log_file        name of the log file (None: no log file)
    console         print the log to the terminal
    log_handler     extra logging.Handler (e.g. to show the log in the GUI)
    stop_event      threading.Event; when set, the run stops with data.EnGOATCancelled
    seed            random seed for the kMC simulations (reproducible runs)
    save            write the output files
    progress        callable(stage, payload), streams intermediate results (see the module docstring)
    Apply_symmetry  "off", "on" or "force": average the energies of symmetry-equivalent grid points (space group from the
                    atoms of the cube file; Boltzmann average at the first temperature, see FES_analysis/symmetry.py)
    sampling        dict (Grid_preparation.Grid_sampling.pipeline.default_sampling): compute the energy grid of a probe from a CIF file
                    first and write it to cube_file (section GRID SAMPLING of the log)
    Multiparticle   dict {"loading", "charge", "sigma", "epsilon_K", "temperature", "cycles"} or None: multi-particle
                    correction of the energies of a cube file (Grid_preparation/Multiparticle_correction/multiparticle.py) before the analysis
                    (for a CIF file: sampling["multiparticle"], the correction of the sampled grid)
    Small_basins    basins of at most this many grid points are noise: combined with a lower neighbouring basin, or
                    removed if isolated (FES_analysis/small_basins.py); 0: off

    Returns
    -------
    (EnGOAT_data, matrices)  see data.py
    """
    cube_file = os.path.abspath(cube_file)
    if output_dir is None:
        output_dir = os.path.dirname(cube_file)
    os.makedirs(output_dir, exist_ok=True)
    T_list = list(temperatures)
    mode = str(Dynamic_E_step).strip().lower()
    autocorrect = AUTOCORRECT[mode] if mode in AUTOCORRECT else AUTOCORRECT[on_off(Dynamic_E_step)]
    dynamic_cutoff = is_on(Dynamic_E_cutoff)
    symmetrize = {"off": False, "on": True, "force": "force"}[symmetry_mode(Apply_symmetry)]     #"force": all operations
    if particle_mass is None:
        particle_mass = defaults.DEFAULT_MASS
    if seed is not None:
        random.seed(seed)

    analysis_unit = energy_units.canonical(Analysis_unit)
    E_step = defaults.TUTRAST["E_step"] if E_step is None else energy_units.to_kJ(E_step, analysis_unit)
    if E_cutoff is None:
        E_cutoff = defaults.TUTRAST["E_cutoff"]
    elif not is_zero(E_cutoff):
        E_cutoff = energy_units.to_kJ(E_cutoff, analysis_unit)
    E_threshold = None if follows_step(E_threshold) else energy_units.to_kJ(E_threshold, analysis_unit)   #None: E_step

    handlers = _start_logging(output_dir, log_file, console, log_handler)
    energy_units.set_unit(analysis_unit)                                #the energies of the log
    try:
        return _run(cube_file, E_step, E_cutoff, E_unit, autocorrect, run_kMC, T_list, kMC_steps, kMC_runs,
                    particle_mass, output_dir, log_file, stop_event, save, input_name, progress, dynamic_cutoff,
                    sampling, symmetrize, Multiparticle, int(Small_basins or 0), reused_grid, input_warnings,
                    E_threshold)
    finally:
        energy_units.set_unit(energy_units.DEFAULT)
        _stop_logging(handlers)


def write_symmetrized_cube(cube_file, energies_kJ, E_unit, output_dir):
    """<cube name>_symmetrized.cube: the header (title, grid, atoms) of the input cube file and the symmetry-averaged
    energies, in the energy unit of the input file"""
    return write_derived_cube(cube_file, energies_kJ, E_unit, output_dir, "symmetrized", "symmetry-averaged by EnGOAT")


def multiparticle_correction(cube_file, atoms, grid, raw_Energy_matrix, parameters, E_unit, output_dir, save,
                             symmetrize, stop_event, emit, orbit=None, probe=None, probe_parameters=None):
    """Multi-particle correction of the energies of a cube file (Grid_preparation/Multiparticle_correction/multiparticle.py, correct_cube). The orbits
    of a CIF grid (orbit), else with Apply symmetry those of the atoms of the cube file. Writes
    <cube>_multiparticle.cube and <cube>_correction.cube; returns the corrected energies (minimum 0; grid is updated)."""
    from Grid_preparation.Multiparticle_correction import multiparticle

    try:
        parameters = multiparticle.parameters_with_defaults(parameters, probe, probe_parameters)
        _, _, corrected, _ = multiparticle.correct_cube(
            cube_file, parameters, E_unit, output_dir, orbit=orbit, symmetry=symmetrize and orbit is None,
            cube_data=(atoms, grid, raw_Energy_matrix), save=save,
            progress=lambda done, total: emit("sampling", done=done, total=total, what="MC cycles"),
            should_stop=None if stop_event is None else stop_event.is_set)
    except InterruptedError:
        raise data.EnGOATCancelled()
    return corrected


def _run(cube_file, E_step, E_cutoff, E_unit, autocorrect, run_kMC, T_list, N_kMC_steps, N_kMC_runs,
         particle_mass, output_dir, log_file, stop_event, save, input_name, progress=None, dynamic_cutoff=False,
         sampling=None, symmetrize=False, multiparticle=None, small_basins=0, reused_grid=None, input_warnings=None,
         E_threshold=None):

    def emit(stage, **payload):                                         #Stream intermediate results (see the module docstring)
        if progress is not None:
            progress(stage, payload)

    logger.info("*" * 80)                                               #Header
    logger.info("")
    logger.info(f"{'E  n  G  O  A  T':^80}")
    logger.info("")
    logger.info("*" * 80)
    logger.info(f"{'The TuTraSt Algorithm Based Energy GeOmetry Analysis Toolkit':^80}")
    logger.info("")
    logger.info(f"{datetime.now().strftime('%Y-%m-%d'):^80}")
    logger.info("*" * 80)
    logger.info("")

    header(logger, "INITIALIZATION")
    if input_name and input_name != "-":
        kv(logger, "Input file:", input_name)
    if sampling and sampling.get("trajectory_file"):
        kv(logger, "Trajectory file:", os.path.basename(sampling["trajectory_file"]))
    if sampling:
        kv(logger, "CIF file:", os.path.basename(sampling["CIF_file"]))
    kv(logger, "Cube file:", os.path.basename(cube_file))
    if reused_grid:
        logger.info(f"The energy grid of an earlier run in this folder is analysed again ({os.path.basename(reused_grid)});")
        logger.info('set "recompute": true in the File block of input.json to compute it again.')
    for warning in input_warnings or ():                               #misspelled names in input.json (input_file.py)
        logger.warning(f"Warning ({input_name}): {warning}")
    logger.info(LINE)
    logger.info("")

    timer = time.process_time()                                         #Timer for total time

    if sampling:                                                        #Energy grid from a CIF file (or an MD trajectory)
        from Grid_preparation.Grid_sampling import pipeline
        sampling = dict(sampling)
        reuse_single_particle = sampling.pop("reuse_single_particle", False)
        corrected = sampling.get("multiparticle") and not sampling.get("trajectory_file")
        single_particle = sampling.get("single_particle_cube") or cube_file
        if reuse_single_particle and os.path.exists(single_particle):  #sampled earlier (e.g. run_sampling.py)
            logger.info(f"The single-particle grid of an earlier run in this folder is used ({os.path.basename(single_particle)}).")
            logger.info("")
        else:
            try:
                pipeline.run_sampling(dict(sampling, cube_file=cube_file),
                                      progress=lambda done, total, what="points": emit("sampling", done=done, total=total, what=what),
                                      should_stop=None if stop_event is None else stop_event.is_set)
            except InterruptedError:
                raise data.EnGOATCancelled()
        if corrected:                                                   #-> <single particle>_multiparticle.cube = cube_file
            atoms, grid, energies = Read_cube_data.Read_cube_data(single_particle, "kJ/mol")
            emit("cube", atoms=atoms, metadata=grid_metadata(grid))
            orbit = pipeline.grid_orbits(sampling, tuple(int(n) for n in grid["shape"]))
            multiparticle_correction(single_particle, atoms, grid, energies, sampling["multiparticle"], "kJ/mol",
                                     os.path.dirname(cube_file), True, False, stop_event, emit, orbit=orbit,
                                     probe=sampling["probe"], probe_parameters=sampling.get("probe_parameters"))

    header(logger, "READING THE CUBE FILE")
    timer_writing = time.process_time()
    atoms, grid, raw_Energy_matrix = Read_cube_data.Read_cube_data(cube_file, E_unit)
    E_cutoff_input = E_cutoff                                           #Number, or "zero" (one level below absolute zero)
    E_cutoff = get_cutoff(E_cutoff_input, grid["E_min"], E_step)
    cutoff_mode = "dynamic" if dynamic_cutoff else ("zero" if is_zero(E_cutoff_input) else "fixed")

    kv(logger, "Atoms:", len(atoms))
    kv(logger, "Energy unit (cube):", E_unit)
    kv(logger, "Energy unit (analysis):", unit_name())
    xyz(logger, "Origin (x,y,z):", grid["origin"])
    xyz(logger, "Grid points (Na,Nb,Nc):", grid["shape"], "")
    xyz(logger, "a-axis voxel vector:", grid["vectors"][0])
    xyz(logger, "b-axis voxel vector:", grid["vectors"][1])
    xyz(logger, "c-axis voxel vector:", grid["vectors"][2])
    kv(logger, "Minimum energy:", E_text(grid["E_min"], 4), unit_name())
    if is_zero(E_cutoff_input):
        kv(logger, "E cutoff (zero):", E_g(E_cutoff), f"{unit_name()} (one level below 0)")
    done(logger, "Cube file read", time.process_time() - timer_writing)
    if symmetrize or multiparticle:                                     #the atoms are shown before these (slower) steps
        emit("cube", atoms=atoms, metadata=grid_metadata(grid))

    if symmetrize:                                                      #Equivalent points get the same energy
        from FES_analysis import symmetry
        averaged = symmetry.apply_symmetry(atoms, grid, raw_Energy_matrix, T=T_list[0] if T_list else 300.0,
                                           force=(symmetrize == "force"))
        shift = float(averaged.min())                                   #keep the grid minimum at 0
        raw_Energy_matrix = averaged - shift
        grid["E_min"] = grid["E_min"] + shift
        E_cutoff = get_cutoff(E_cutoff_input, grid["E_min"], E_step)
        if save:                                                        #the averaged grid, next to the results
            path = write_symmetrized_cube(cube_file, raw_Energy_matrix + grid["E_min"], E_unit, output_dir)
            kv(logger, "Symmetrized cube file:", os.path.basename(path))

    if multiparticle:                                                   #Multi-particle correction of the cube energies
        raw_Energy_matrix = multiparticle_correction(cube_file, atoms, grid, raw_Energy_matrix, multiparticle, E_unit,
                                                     output_dir, save, symmetrize, stop_event, emit)
        E_cutoff = get_cutoff(E_cutoff_input, grid["E_min"], E_step)

    emit("cube", atoms=atoms, metadata=grid_metadata(grid))             #(again with symmetry / correction: the new minimum)

    header(logger, "POTENTIAL ENERGY GRID ANALYSIS")
    timer_analysis = time.process_time()

    if dynamic_cutoff:                                                  #Cutoff = 5 x the first breakthrough energy
        E_cutoff, E_step, search_stopped = find_dynamic_cutoff(raw_Energy_matrix, grid, autocorrect, E_step, E_cutoff,
                                                               timer_analysis, stop_event, emit, E_threshold)
        if search_stopped:
            cutoff_mode = "stopped"
    else:                                                               #fixed cutoff: only a note if levels are empty
        _, top = cap_cutoff(E_cutoff, E_step, raw_Energy_matrix)
        if top is not None:
            logger.info(f"Note: the highest energy below the walls is {E_text(top)} {unit_name()}; the levels above it add no "
                        f"grid points (the dynamic cutoff stops there).")
            logger.info(LINE)

    Energy_matrix, level_matrix = Read_cube_data.make_level_matrix(raw_Energy_matrix, E_step, E_cutoff)

    if autocorrect != AutoCorrect.ADJUST:                               #The energy step is final: stream the levels now
        emit("levels", level_matrix=level_matrix, energy_matrix=Energy_matrix, metadata=level_metadata(E_step, E_cutoff, cutoff_mode, E_threshold))

    while True:                                                         #E_step adjustment routine
        E_step_old = E_step
        state = data.TuTraSt_state(Energy_matrix, level_matrix)
        history = []                                                    #(level, flooded points, breakthrough) of every level
        restart, E_step, N_levels, level_max, level_min, breakthrough_level, last_level, stopped = TuTraSt_analysis(
            state, grid, autocorrect, E_step, E_cutoff, timer_analysis, stop_event, emit, history=history,
            E_threshold=E_threshold)
        if not restart:
            break

        logger.info(LINE)
        kv(logger, "E step (dynamic):", E_g(E_step), f"{unit_name()} (was {E_g(E_step_old)}), restarting")
        if not dynamic_cutoff:                                          #A dynamic cutoff is an energy: it stays
            E_cutoff = get_cutoff(E_cutoff_input, grid["E_min"], E_step)    #"zero" cutoff depends on E_step
            if is_zero(E_cutoff_input):
                kv(logger, "E cutoff (zero):", E_g(E_cutoff), unit_name())
        Energy_matrix, level_matrix = Read_cube_data.make_level_matrix(raw_Energy_matrix, E_step, E_cutoff)
        logger.info(LINE)

    if stopped:                                                         #Dynamic step, no breakthrough: the cutoff becomes
        level_max = last_level + 1                                      #the top of the flooded levels (as for a normal cutoff,
        E_cutoff = round(last_level * E_step, 10)                       #the level above it is not explored)
        N_levels = number_of_levels(E_cutoff, E_step)
        cutoff_mode = "stopped"
        breakthrough_level = np.minimum(breakthrough_level, level_max)
        Energy_matrix, level_matrix = Read_cube_data.make_level_matrix(raw_Energy_matrix, E_step, E_cutoff)
        state.level = level_matrix.ravel(order="C").tolist()
        logger.info(LINE)
        logger.info(f"No breakthrough within {DYNAMIC_STEP_MAX_LEVELS} levels: flooding stopped.")
        kv(logger, "E cutoff (stopped):", E_g(E_cutoff), unit_name())

    if autocorrect == AutoCorrect.ADJUST:                               #The energy step has settled: stream the levels
        emit("levels", level_matrix=level_matrix, energy_matrix=Energy_matrix, metadata=level_metadata(E_step, E_cutoff, cutoff_mode, E_threshold))

    assigned = grow_clusters.assign_remaining_points(state, last_level)  #Points the level-by-level exploration never reached
    if assigned:
        logger.info(LINE)
        kv(logger, "Unreached points:", assigned, "(assigned to their lowest energy neighbour)")
    if small_basins:                                                    #Noise: basins of a few points (FES_analysis/small_basins.py)
        combined, removed = small_basins_tools.remove_small_basins(state, small_basins)
        logger.info(LINE)
        kv(logger, "Small basins:", f"{combined} combined, {removed} removed", f"(at most {small_basins} points)")
    done(logger, "Potential energy grid analyzed", time.process_time() - timer_analysis)

    header(logger, "TUTRAST ANALYSIS")
    timer_organization = time.process_time()

    """Organize transition state points into transition states, identify tunnel systems, relabel the basins 1..N
    and convert everything into the EnGOAT_data dictionaries and ID matrices"""
    level_graph = level_analysis.level_graph(state)                     #merges and breakthroughs with the final basin IDs
    TuTraSt_data, matrices = Organize_TuTraSt.Organize_TuTraSt(state, level_max)
    matrices["Energy"] = Energy_matrix
    matrices["Level"] = level_matrix

    levels, grid_data = level_metadata(E_step, E_cutoff, cutoff_mode, E_threshold), grid_metadata(grid)
    metadata = {key: {**levels, **grid_data}[key] for key in METADATA_ORDER}                   #Same key order as before
    metadata["temperature_list"] = T_list
    EnGOAT_data = {"metadata": metadata, "unit_cell": {}, "atoms": atoms, **TuTraSt_data,
                   "kMC_data": None}
    V_voxel = metadata["V_voxel"]
    EnGOAT_data["level_history"] = level_analysis.flooding_record(history, E_step, V_voxel, V_voxel * np.prod(grid["shape"]))
    EnGOAT_data["level_graph"] = level_graph                            #merges and breakthroughs (energy level views)

    get_topological_descriptors.get_topological_descriptors(EnGOAT_data, matrices)
    smooth_surfaces.add_smooth_descriptors(EnGOAT_data, matrices)      #V_smooth, A_smooth (smoothed surfaces)
    kv(logger, "Basins:", len(EnGOAT_data["basin_data"]))
    kv(logger, "Transition states:", len(EnGOAT_data["TS_data"]))
    kv(logger, "Tunnel systems:", len(EnGOAT_data["tunnel_systems"]))
    kv(logger, "Isolated groups:", len(EnGOAT_data["isolated_groups"]))

    barriers = PBC_minimax.get_MEPs(EnGOAT_data)                        #Minimum energy pathways of each tunnel system
    EnGOAT_data["barriers"] = {axis: min([E_cutoff] + [b[axis] for b in barriers.values()])    #Lowest barrier per axis
                               for axis in PBC_minimax.AXES}                                   #(E_cutoff: no path)

    done(logger, "TuTraSt analysis performed", time.process_time() - timer_organization)
    emit("TuTraSt", EnGOAT_data=EnGOAT_data, matrices=matrices)

    """Run the kMC simulations"""
    if len(EnGOAT_data["tunnel_systems"]) != 0 and run_kMC:
        kMC.run_kMC(EnGOAT_data, matrices, T_list, N_kMC_steps, N_kMC_runs, particle_mass, stop_event,
                    progress=lambda T, T_data: emit("kMC", temperature=T, kMC_data={T: T_data}),
                    step_progress=None if progress is None else
                    lambda T, tunnel_ID, run, N_runs, step, N_steps: emit("kMC_step", temperature=T, tunnel_system=tunnel_ID,
                                                                         run=run, N_runs=N_runs, step=step, N_steps=N_steps))

    summary(EnGOAT_data, breakthrough_level, level_max, barriers, run_kMC, T_list)

    kv(logger, "Total runtime:", f"{time.process_time() - timer:.2f}", "s")
    if log_file:
        kv(logger, "Log file:", log_file)
    logger.info(LINE)
    logger.info("")
    logger.info("Normal termination of EnGOAT.")
    logger.info("*" * 80)

    if save:
        data.save(EnGOAT_data, matrices, output_dir)
    return EnGOAT_data, matrices


METADATA_ORDER = ("E_step", "E_cutoff", "E_threshold", "N_levels", "origin", "grid_shape", "grid_vectors", "grid_spacing", "V_voxel",
                  "energy_unit", "E_min_cube", "E_cutoff_mode", "analysis_unit")


def number_of_levels(E_cutoff, E_step):
    """Full energy levels below the cutoff. The same 10**(-8) as in Read_cube_data.make_level_matrix, so that float
    noise in the division (0.3 / 0.1 = 2.9999999999999996) does not lose a level."""
    return int(np.floor(E_cutoff / E_step + 10**(-8)))


def grid_metadata(grid):
    """Grid part of the metadata (available right after reading the cube file)"""
    return {
        "origin": grid["origin"],
        "grid_shape": grid["shape"].tolist(),
        "grid_vectors": grid["vectors"].tolist(),
        "grid_spacing": np.linalg.norm(grid["vectors"], axis=1).tolist(),
        "V_voxel": abs(np.linalg.det(grid["vectors"])),
        "energy_unit": "kJ/mol",
        "E_min_cube": grid["E_min"],
    }


def level_metadata(E_step, E_cutoff, cutoff_mode, E_threshold=None):
    """Energy level part of the metadata (final once the energy step has settled).
    cutoff_mode: "fixed", "zero", "dynamic" or "stopped" (dynamic step, no breakthrough within 100 levels).
    E_threshold: None (the energy step) or kJ/mol; the value used is stored."""
    return {
        "E_step": E_step,
        "E_cutoff": E_cutoff,
        "E_threshold": E_step if E_threshold is None else E_threshold,
        "N_levels": number_of_levels(E_cutoff, E_step),
        "E_cutoff_mode": cutoff_mode,
        "analysis_unit": energy_units.unit(),                           #the default display unit of the results
    }


DYNAMIC_CUTOFF_FACTOR = 5           #Dynamic cutoff = factor x energy of the first breakthrough
DYNAMIC_STEP_LEVELS = (5, 10)       #Dynamic energy step: the first breakthrough lies between these levels
DYNAMIC_CUTOFF_SEARCH = 1000.0      #kJ/mol: highest energy searched for the first breakthrough
DYNAMIC_STEP_MAX_LEVELS = 100       #Dynamic energy step: without a breakthrough after this many levels the flooding stops
WALL_THRESHOLD = 1.0e4              #kJ/mol above the minimum: walls from here on (Grid_preparation/grid.py writes them at
                                    #WALL_ENERGY = 1e5; unvisited points of MD and multi-particle grids,
                                    #points inside atoms: 1e5 kJ/mol), not energies of the landscape


def highest_energy(raw_Energy_matrix):
    """The highest energy of the grid below the walls (kJ/mol above the minimum), or None if there is none.
    For a free energy grid from a histogram (MD trajectory, multi-particle correction) this is the sampling limit
    RT ln(N_max / N_min): the energy of the points visited least; everything above it is a wall."""
    energies = np.asarray(raw_Energy_matrix, dtype=float)
    below = energies[np.isfinite(energies) & (energies < WALL_THRESHOLD)]
    return float(below.max()) if below.size else None


def cap_cutoff(E_cutoff, E_step, raw_Energy_matrix):
    """Dynamic cutoff: no higher than the level that contains the highest energy below the walls (above it, the
    levels only repeat the same grid points). Returns the cutoff and the cap (None: not capped)."""
    top = highest_energy(raw_Energy_matrix)
    if top is None:
        return E_cutoff, None
    cap = round((np.floor(top / E_step + 1e-8) + 1) * E_step, 10)     #the first level boundary above the highest energy
    return (cap, top) if cap < E_cutoff else (E_cutoff, None)


def find_dynamic_cutoff(raw_Energy_matrix, grid, autocorrect, E_step, E_cutoff, timer_analysis, stop_event, emit,
                        E_threshold=None):
    """Dynamic energy cutoff: explore the grid level by level only up to the first breakthrough, then set
    the cutoff to DYNAMIC_CUTOFF_FACTOR x the breakthrough energy (measured from the grid minimum = 0).
    With the dynamic energy step, the step is adjusted from the same exploration (breakthrough level
    within DYNAMIC_STEP_LEVELS), so that the main analysis usually needs no restart.
    Returns (E_cutoff, E_step, stopped); stopped: dynamic step and no breakthrough within DYNAMIC_STEP_MAX_LEVELS levels.
    If no breakthrough is found below DYNAMIC_CUTOFF_SEARCH kJ/mol, the given cutoff is kept."""

    search = max(DYNAMIC_CUTOFF_SEARCH, 2 * E_step)
    logger.info("Dynamic energy cutoff: search for the first breakthrough")
    kv(logger, "E step:", E_g(E_step), unit_name())
    kv(logger, "Search up to:", E_g(search), unit_name() + (f" or {DYNAMIC_STEP_MAX_LEVELS} levels" if autocorrect == AutoCorrect.ADJUST else ""))
    Energy_matrix, level_matrix = Read_cube_data.make_level_matrix(raw_Energy_matrix, E_step, search)
    state = data.TuTraSt_state(Energy_matrix, level_matrix)
    max_levels = DYNAMIC_STEP_MAX_LEVELS if autocorrect == AutoCorrect.ADJUST else None
    _, _, _, level_max, _, breakthrough_level, last_level, stopped = TuTraSt_analysis(
        state, grid, AutoCorrect.STOP_AT_BREAKTHROUGH, E_step, search, timer_analysis, stop_event, emit,
        max_levels=max_levels, show_settings=False, E_threshold=E_threshold)

    first = int(min(breakthrough_level))
    if stopped:                                                         #Dynamic step: the flooded levels become the cutoff
        E_cutoff = round(last_level * E_step, 10)
        logger.info(LINE)
        logger.info(f"No breakthrough within {DYNAMIC_STEP_MAX_LEVELS} levels: flooding stopped.")
        kv(logger, "E cutoff (stopped):", E_g(E_cutoff), unit_name())
        logger.info(LINE)
        return E_cutoff, E_step, True
    if first >= level_max:
        logger.info(LINE)
        logger.info(f"No breakthrough below {E_g(search)} {unit_name()}: the energy cutoff stays {E_g(E_cutoff)} {unit_name()}")
        E_cutoff = log_cap(E_cutoff, E_step, raw_Energy_matrix)
        logger.info(LINE)
        return E_cutoff, E_step, False

    E_breakthrough = first * E_step
    E_cutoff = round(DYNAMIC_CUTOFF_FACTOR * E_breakthrough, 10)
    logger.info(LINE)
    kv(logger, "First breakthrough:", E_g(E_breakthrough), f"{unit_name()} (level {first})")
    kv(logger, "E cutoff (dynamic):", E_g(E_cutoff), f"{unit_name()} ({DYNAMIC_CUTOFF_FACTOR} x the breakthrough energy)")

    if autocorrect == AutoCorrect.ADJUST:
        new_step = adjusted_E_step(E_step, first)
        if new_step != E_step:
            kv(logger, "E step (dynamic):", E_g(new_step), f"{unit_name()} (was {E_g(E_step)})")
            E_step = new_step
    E_cutoff = log_cap(E_cutoff, E_step, raw_Energy_matrix)
    logger.info(LINE)
    return E_cutoff, E_step, False


def log_cap(E_cutoff, E_step, raw_Energy_matrix):
    """The dynamic cutoff, capped at the highest energy below the walls (cap_cutoff), with a log line if capped"""
    capped, top = cap_cutoff(E_cutoff, E_step, raw_Energy_matrix)
    if top is not None:
        kv(logger, "E cutoff (capped):", E_g(capped), f"{unit_name()} (highest energy below the walls: {E_text(top)} {unit_name()})")
    return capped


def adjusted_E_step(E_step, first_breakthrough_level):
    """Dynamic energy step: new step so that the first breakthrough lies between the levels DYNAMIC_STEP_LEVELS
    (low, high): below low, the step is divided by high // level; above high, multiplied by level // low"""
    low, high = DYNAMIC_STEP_LEVELS
    if first_breakthrough_level < low:
        return E_step / (high // first_breakthrough_level)
    if first_breakthrough_level > high:
        return E_step * (first_breakthrough_level // low)
    return E_step


ZERO_CUTOFF = ("zero", "auto")      #E_cutoff one level below absolute zero ("auto": its old name, still read)


def is_zero(E_cutoff):
    return isinstance(E_cutoff, str) and E_cutoff.strip().lower() in ZERO_CUTOFF


def follows_step(E_threshold):
    """E_threshold "E_step" (any case) or None: the threshold is the energy step"""
    return E_threshold is None or (isinstance(E_threshold, str) and E_threshold.strip().lower() in ("e_step", "step"))


def get_cutoff(E_cutoff, E_min, E_step):
    """Numeric cutoff: the given value, or for "zero" one level below absolute zero (see Read_cube_data.zero_cutoff)"""
    if is_zero(E_cutoff):
        return Read_cube_data.zero_cutoff(E_min, E_step)
    return float(E_cutoff)


def TuTraSt_analysis(state, grid, autocorrect, E_step, E_cutoff, timer_analysis, stop_event=None, emit=None,
                     max_levels=None, show_settings=True, history=None, E_threshold=None):
    """Explore the potential energy grid one energy level at a time.
    The points of each level are explored in the order of their energy (flood_level): new clusters at local minima,
    cluster combinings and merges, transition states (at the saddles), and breakthroughs (tunnels).

    With the dynamic energy step (ADJUST), or with max_levels, the flooding stops when no breakthrough has
    occurred after DYNAMIC_STEP_MAX_LEVELS (max_levels) levels; `stopped` is then True.
    history: list, (level, flooded points, breakthrough directions) is appended after every level
    (EnGOAT_data["level_history"], FES_analysis/levels.py).
    """
    if max_levels is None and autocorrect == AutoCorrect.ADJUST:
        max_levels = DYNAMIC_STEP_MAX_LEVELS
    stopped = False
    N_levels = number_of_levels(E_cutoff, E_step)                       #Number of levels in the level matrix
    level_flat = np.array(state.level, dtype=np.int64)
    level_max = int(level_flat.max())                                   #Maximum level in the level matrix
    level_min = int(level_flat.min())                                   #Minimum level in the level matrix
    counts = np.bincount(level_flat, minlength=level_max + 1)
    E_volume = np.cumsum(counts)                                        #Number of grid points at or below each energy level

    order = np.argsort(level_flat, kind="stable")                      #Points of each level, in ascending (C) order
    level_starts = np.concatenate(([0], np.cumsum(counts)))

    if show_settings:
        kv(logger, "E step:", E_g(E_step), unit_name())
        kv(logger, "E cutoff:", E_g(E_cutoff), unit_name())
        if E_threshold is None:
            kv(logger, "E threshold:", E_g(E_step), f"{unit_name()} (= E step)")
        else:
            kv(logger, "E threshold:", E_g(E_threshold), unit_name())
        kv(logger, "Number of levels:", N_levels)
    logger.info(LINE)
    level_decimals = energy_units.decimals(E_step)
    logger.info(f"{'Level':>6} {f'Energy ({unit_name()})':>17} {'Volume (pts)':>15} {'Breakthrough':>15} {'dt(s)':>10} {'Total(s)':>10}")
    logger.info("-" * 80)

    breakthrough_level = np.full(3, level_max, dtype=int)               #Levels at which the breakthrough in a, b, and c direction first occurred
    breakthrough = "/"                                                  #Unit cell directions in which the breakthrough occurs, just for display
    first_breakthrough_level = None
    last_level = level_min - 1                                          #Last level that was explored

    for level in range(level_min, level_max):                           #Loop over all levels except the highest one
        if stop_event is not None and stop_event.is_set():
            raise data.EnGOATCancelled()
        timer_level = time.process_time()

        candidates = order[level_starts[level]:level_starts[level + 1]].tolist()
        flood_level.flood_level(state, level, E_step if E_threshold is None else E_threshold, candidates)   #In energy order

        last_level = level
        had_breakthrough = breakthrough != "/"

        if any(state.total_breakthrough_dimension):
            breakthrough = str(np.array(state.total_breakthrough_dimension))
            for dim in range(3):
                if state.total_breakthrough_dimension[dim] and level < breakthrough_level[dim]:
                    breakthrough_level[dim] = level

        logger.info(
            f"{level:6d} "
            f"{energy_units.value(E_step * level):17.{level_decimals}f} "
            f"{int(E_volume[level]):15d} "
            f"{breakthrough:>15} "
            f"{time.process_time()-timer_level:10.2f} "
            f"{time.process_time()-timer_analysis:10.2f}"
        )
        if history is not None:
            history.append((level, int(E_volume[level]), tuple(int(x) for x in state.total_breakthrough_dimension)))

        if emit is not None:
            emit("level", level=level, level_min=level_min, level_max=level_max)

        if not had_breakthrough and breakthrough != "/":                #Record the first breakthrough level
            first_breakthrough_level = level
            if autocorrect == AutoCorrect.STOP_AT_BREAKTHROUGH:
                break

        if (max_levels is not None and first_breakthrough_level is None and breakthrough == "/"
                and level - level_min + 1 >= max_levels and level < level_max - 1):
            stopped = True                                              #No breakthrough after max_levels levels
            break

    restart = False
    if autocorrect == AutoCorrect.ADJUST and first_breakthrough_level is not None:
        if not (DYNAMIC_STEP_LEVELS[0] <= first_breakthrough_level <= DYNAMIC_STEP_LEVELS[1]):                  #Adjust E_step if the first breakthrough is outside the desired range
            restart = True
            E_step = adjusted_E_step(E_step, first_breakthrough_level)

    return restart, E_step, N_levels, level_max, level_min, breakthrough_level, last_level, stopped


def summary(EnGOAT_data, breakthrough_level, level_max, barriers, run_kMC, T_list):
    unit_cell = EnGOAT_data["unit_cell"]
    E_step = EnGOAT_data["metadata"]["E_step"]
    E_cutoff = float(EnGOAT_data["metadata"]["E_cutoff"])
    V_UC = unit_cell["V_UC"]

    header(logger, "SUMMARY")
    kv(logger, "Total volume:", f"{unit_cell['V_tot']:.4f}", f"A^3 ({100 * unit_cell['V_tot'] / V_UC:.2f} %)")
    kv(logger, "Accessible volume:", f"{unit_cell['V_acc']:.4f}", f"A^3 ({100 * unit_cell['V_acc'] / V_UC:.2f} %)")
    kv(logger, "Total surface area:", f"{unit_cell['A_tot']:.4f}", f"A^2 ({unit_cell['A_tot'] / V_UC:.4f} A^2/A^3)")
    kv(logger, "Accessible surface area:", f"{unit_cell['A_acc']:.4f}", f"A^2 ({unit_cell['A_acc'] / V_UC:.4f} A^2/A^3)")
    if "V_tot_smooth" in unit_cell:                                     #Smoothed surfaces (FES_analysis/smooth_surfaces.py)
        logger.info("Smoothed surfaces")
        kv(logger, "Total volume:", f"{unit_cell['V_tot_smooth']:.4f}", f"A^3 ({100 * unit_cell['V_tot_smooth'] / V_UC:.2f} %)")
        kv(logger, "Accessible volume:", f"{unit_cell['V_acc_smooth']:.4f}", f"A^3 ({100 * unit_cell['V_acc_smooth'] / V_UC:.2f} %)")
        kv(logger, "Total surface area:", f"{unit_cell['A_tot_smooth']:.4f}", f"A^2 ({unit_cell['A_tot_smooth'] / V_UC:.4f} A^2/A^3)")
        kv(logger, "Accessible surface area:", f"{unit_cell['A_acc_smooth']:.4f}", f"A^2 ({unit_cell['A_acc_smooth'] / V_UC:.4f} A^2/A^3)")
    logger.info(LINE)
    logger.info(f"{'Breakthrough':<12} {'Level':>8} {f'E ({unit_name()})':>14} {f'Barrier dE ({unit_name()})':>22}")
    logger.info(LINE)
    for axis, name in enumerate(PBC_minimax.AXES):
        Ea = min([E_cutoff] + [b[name] for b in barriers.values()])     #Lowest barrier over all tunnel systems
        if breakthrough_level[axis] != level_max and Ea < E_cutoff:
            logger.info(f"{name:<12} {breakthrough_level[axis]:>8} {E_text(breakthrough_level[axis] * E_step, 3):>14} {E_text(Ea, 3):>22}")
        else:
            logger.info(f"{name:<12} {'/':>8} {'/':>14} {'/':>22}")
    logger.info(LINE)

    kMC_data = EnGOAT_data["kMC_data"]
    if run_kMC and kMC_data:
        logger.info(f"{'T (K)':>8}  {'D_a (cm^2/s) +- s':>22}  {'D_b (cm^2/s) +- s':>22}  {'D_c (cm^2/s) +- s':>22}")
        logger.info(LINE)
        for T in T_list:
            if T in kMC_data:
                D_tot = kMC_data[T]["D_tot"]
                logger.info(f"{T:8.1f}  " + "  ".join(f"{D_tot[d]['D']:>11.3e} +- {D_tot[d]['sd']:.2e}" for d in "abc"))
        logger.info(LINE)


def run_from_input(input_file="input.json", **overrides):
    """Run EnGOAT with the parameters of an input.json file (or an equivalent dictionary; FES_analysis/input_file.py).
    The paths are relative to the folder of the input file, which is also the output folder; keyword arguments
    override the run() parameters (e.g. output_dir=..., log_handler=..., stop_event=...).
    A cube_file override analyses that cube file (no grid sampling or multi-particle correction)."""
    from FES_analysis import input_file as input_format
    if isinstance(input_file, dict):
        params, folder, name = input_file, os.getcwd(), "-"
    else:
        with open(input_file, "r", encoding="utf-8") as f:
            params = json.load(f)
        folder, name = os.path.dirname(os.path.abspath(input_file)), os.path.basename(input_file)

    kwargs = input_format.run_arguments(params, folder, output_dir=overrides.get("output_dir"))
    kwargs["input_name"] = name
    kwargs["reused_grid"] = kwargs.pop("reused")
    if "cube_file" in overrides:                                        #--cube: that grid as it is
        kwargs.pop("sampling", None)
        kwargs["Multiparticle"] = None
        kwargs["reused_grid"] = None
    kwargs.update(overrides)
    return run(**kwargs)


def _start_logging(output_dir, log_file, console, log_handler):
    formatter = logging.Formatter("%(message)s")
    handlers = []
    if log_file:
        handlers.append(logging.FileHandler(os.path.join(output_dir, log_file), mode="w", encoding="utf-8"))
    if console:
        handlers.append(logging.StreamHandler(sys.stdout))
    if log_handler is not None:
        handlers.append(log_handler)
    for handler in handlers:
        handler.setFormatter(formatter)
        handler.setLevel(logging.INFO)
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False                                            #All EnGOAT modules log through the "EnGOAT" logger
    return handlers


def _stop_logging(handlers):
    for handler in handlers:
        logger.removeHandler(handler)
        if isinstance(handler, logging.FileHandler):
            handler.close()


def _cutoff_argument(text):
    return "zero" if is_zero(text) else float(text)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m FES_analysis", description="EnGOAT: Energy GeOmetry Analysis Toolkit")
    parser.add_argument("input", nargs="?", default="input.json", help="input.json file (default: ./input.json)")
    parser.add_argument("--cube", help="cube file (overrides the input file)")
    parser.add_argument("--E_unit", choices=list(Read_cube_data.ENERGY_CONVERSION))
    parser.add_argument("--analysis-unit", dest="Analysis_unit", choices=list(Read_cube_data.ENERGY_CONVERSION),
                        help="unit of E_step, E_cutoff and the energies in output.log (default: kJ/mol)")
    parser.add_argument("--E_step", type=float, help="in the analysis unit")
    parser.add_argument("--E_threshold", help='"E_step" (the energy step) or an energy in the analysis unit: barrier below '
                                             'which basins are combined, and the tolerance of the minimum energy pathways')
    parser.add_argument("--E_cutoff", type=_cutoff_argument, help='number (in the analysis unit) or "zero" (one level below 0)')
    parser.add_argument("--dynamic", dest="Dynamic_E_step", choices=list(AUTOCORRECT))
    parser.add_argument("--symmetry", dest="Apply_symmetry", choices=["off", "on", "force"],
                        help='average the energies of symmetry-equivalent grid points ("force": also the operations '
                             'that the energies do not follow, for noisy grids)')
    parser.add_argument("--small-basins", dest="Small_basins", type=int,
                        help=f"basins of at most this many points are noise (default {SMALL_BASINS}, 0: off)")
    parser.add_argument("--dynamic-cutoff", dest="Dynamic_E_cutoff", choices=["off", "on"],
                        help="cutoff = 5 x the first breakthrough energy")
    parser.add_argument("--kmc", dest="run_kMC", action="store_true", default=None, help="run kMC simulations")
    parser.add_argument("--no-kmc", dest="run_kMC", action="store_false")
    parser.add_argument("--temperatures", type=float, nargs="+")
    parser.add_argument("--steps", dest="kMC_steps", type=int)
    parser.add_argument("--runs", dest="kMC_runs", type=int)
    parser.add_argument("--mass", dest="particle_mass", type=float, help="particle mass (kg/mol)")
    parser.add_argument("--output", dest="output_dir", help="output folder")
    parser.add_argument("--seed", type=int, help="random seed for kMC")
    args = parser.parse_args(argv)

    overrides = {key: value for key, value in vars(args).items() if key not in ("input", "cube") and value is not None}
    if "temperatures" in overrides:
        overrides["temperatures"] = [int(T) if float(T).is_integer() else T for T in overrides["temperatures"]]

    if os.path.exists(args.input):
        if args.cube:
            overrides["cube_file"] = os.path.abspath(args.cube)
        run_from_input(args.input, **overrides)
    elif args.cube:
        run(args.cube, **overrides)
    else:
        parser.error(f"{args.input} not found (give an input file or --cube)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
