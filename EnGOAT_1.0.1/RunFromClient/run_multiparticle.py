"""
Multi-particle correction of a single-particle energy grid (only this step of the EnGOAT workflow;
Grid_preparation/Multiparticle_correction/multiparticle.py, correct_cube). Two ways to call it:

1. With an input.json (the multiparticle block; File type "cube" or "cif"):

    python run_multiparticle.py input.json
    python run_multiparticle.py input.json --output other/folder

    File type cube   the cube file of the File block (energy_unit), the probe of the multiparticle block (default Li)
                     sets the defaults of charge and LJ; with TuTraSt Apply_symmetry, the energies are symmetry-
                     averaged first and the counts averaged over the orbits (as in python -m FES_analysis)
    File type cif    the single-particle grid of run_sampling.py (<CIF>_<probe>_<method>.cube in the output folder);
                     the probe of the sampling block; the counts are averaged over the orbits of the CIF symmetry
    Log: multiparticle.log in the output folder.

2. With a cube file and options (testing the Monte Carlo on its own):

    python run_multiparticle.py LGPS_Li.cube --loading 20
    python run_multiparticle.py LGPS_Li.cube --unit eV --loading 20 --temperature 1000 --cycles 100000 --chains 4 --seed 1
    python run_multiparticle.py x.cube --probe CH4 --loading 8 --charge 0 --interpolation 1 --symmetry
    python run_multiparticle.py --help

    Log: <cube name>_multiparticle.log in the output folder (default: the folder of the cube file).

Both write <single-particle cube>_multiparticle.cube (single particle + dF) and <single-particle cube>_correction.cube
(dF), in the energy unit of the single-particle cube; the analysis of the corrected grid is run_tutrast.py.

The script finds FES_analysis/ and Grid_preparation/ in the EnGOAT folder above RunFromClient/; run it from any folder.
"""
import argparse
import logging
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   #the EnGOAT folder (FES_analysis/, Grid_preparation/)

logger = logging.getLogger("EnGOAT")


def parse_arguments(argv=None):
    from FES_analysis.Read_cube_data import ENERGY_CONVERSION
    from Grid_preparation.Multiparticle_correction import multiparticle
    from Grid_preparation.probes import PROBES

    parser = argparse.ArgumentParser(description="Multi-particle correction (grid Monte Carlo) of a single-particle cube file")
    parser.add_argument("cube", help="single-particle cube file (or input.json: see the module docstring)")
    parser.add_argument("--unit", default="kJ/mol", choices=list(ENERGY_CONVERSION), help="energy unit of the cube file (default kJ/mol)")
    parser.add_argument("--loading", type=int, required=True, help="ions per unit cell")
    parser.add_argument("--probe", default="Li", choices=list(PROBES), help="defaults of charge and LJ parameters (default Li)")
    parser.add_argument("--charge", type=float, help="effective ion charge (e); 0: Lennard-Jones only (default: from the probe)")
    parser.add_argument("--sigma", type=float, help="probe-probe LJ sigma (A) (default: from the probe)")
    parser.add_argument("--epsilon", type=float, help="probe-probe LJ epsilon/k_B (K) (default: from the probe)")
    parser.add_argument("--temperature", type=float, default=multiparticle.DEFAULTS["temperature"], help="MC temperature (K)")
    parser.add_argument("--cycles", type=int, default=multiparticle.DEFAULTS["cycles"], help="sampling cycles in total")
    parser.add_argument("--min-width", type=float, default=multiparticle.DEFAULTS["supercell"],
                        help="min cell length: smallest lattice plane distance of the supercell (A)")
    parser.add_argument("--chains", type=int, help="parallel Markov chains (default: one per core minus one, at most 8)")
    parser.add_argument("--seed", type=int, help="random seed (reproducible runs)")
    parser.add_argument("--interpolation", type=int, default=0, help="points inserted between the grid points (default 0)")
    parser.add_argument("--symmetry", action="store_true", help="average the counts over the symmetry orbits of the grid")
    parser.add_argument("--output", help="output folder (default: the folder of the cube file)")
    return parser.parse_args(argv)


def parse_input_arguments(argv):
    parser = argparse.ArgumentParser(description="Multi-particle correction with the parameters of an input.json file")
    parser.add_argument("input", help="input.json (File type cube or cif, multiparticle block)")
    parser.add_argument("--output", help="output folder (default: the folder of input.json)")
    return parser.parse_args(argv)


def log_cube(path, unit, grid):
    from FES_analysis.logformat import LINE, header, kv, xyz

    header(logger, "SINGLE-PARTICLE CUBE FILE")
    kv(logger, "Cube file:", os.path.basename(path))
    kv(logger, "Energy unit:", unit)
    xyz(logger, "Grid points (Na,Nb,Nc):", grid["shape"], "")
    xyz(logger, "Grid spacing (A):", grid["voxel_size"])
    kv(logger, "Minimum energy:", f"{grid['E_min']:.4f}", "kJ/mol")
    logger.info(LINE)


def from_input(argv):
    """python run_multiparticle.py input.json"""
    from FES_analysis import Read_cube_data, input_file
    from FES_analysis.logformat import LINE, kv
    from FES_analysis.scripts import missing, progress_printer, read_input, require_type, start_logging, stop_logging
    from Grid_preparation.Multiparticle_correction import multiparticle

    args = parse_input_arguments(argv)
    data, folder, name = read_input(args.input)
    kind = require_type(data, name, "run_multiparticle.py", "cube", "cif")
    block = data.get("multiparticle") or {}
    if not block or not input_file.is_on(block.get("run", True)):
        sys.exit(f"{name} has no multiparticle block (or its run is false).")
    output_dir = os.path.abspath(args.output) if args.output else folder
    kwargs = input_file.run_arguments(data, folder, reuse=False, output_dir=output_dir)
    parameters = {key: value for key, value in block.items() if key != "run"}

    try:
        if kind == "cube":
            cube_file, unit = kwargs["cube_file"], kwargs["E_unit"]
            if not os.path.exists(cube_file):
                sys.exit(f"Cube file not found: {cube_file}")
            parameters = multiparticle.parameters_with_defaults(parameters)
            symmetrize = {"off": False, "on": True, "force": "force"}[input_file.defaults.symmetry_mode(kwargs["Apply_symmetry"])]
        else:                                                           #cif: the grid of run_sampling.py
            sampling = kwargs["sampling"]
            cube_file, unit = sampling["single_particle_cube"], "kJ/mol"
            if not os.path.exists(cube_file):
                missing(cube_file, "run_sampling.py", "Single-particle grid")
            parameters = multiparticle.parameters_with_defaults(parameters, sampling["probe"],
                                                                sampling.get("probe_parameters"))
            symmetrize = False
    except ValueError as error:
        sys.exit(f"{name}: {error}")

    handlers = start_logging(output_dir, "multiparticle.log")
    start = time.time()
    try:
        kv(logger, "Input file:", name)
        atoms, grid, energies = Read_cube_data.Read_cube_data(cube_file, unit)
        log_cube(cube_file, unit, grid)
        orbit = None
        if kind == "cif":
            from Grid_preparation.Grid_sampling.pipeline import grid_orbits
            orbit = grid_orbits(sampling, tuple(int(n) for n in grid["shape"]))
        elif symmetrize:                                                #as FES_analysis.run: averaged energies, then the MC
            from FES_analysis import symmetry
            T = (kwargs.get("temperatures") or [300.0])[0]
            averaged = symmetry.apply_symmetry(atoms, grid, energies, T=T, force=(symmetrize == "force"))
            shift = float(averaged.min())
            energies, grid["E_min"] = averaged - shift, grid["E_min"] + shift
        _, _, _, written = multiparticle.correct_cube(cube_file, parameters, unit, output_dir, orbit=orbit,
                                                      symmetry=symmetrize, cube_data=(atoms, grid, energies),
                                                      progress=progress_printer("MC cycles"))
        kv(logger, "Output folder:", output_dir)
        kv(logger, "Total time:", f"{time.time() - start:.1f}", "s (wall)")
        logger.info(LINE)
    finally:
        stop_logging(handlers)
    return written


def main(argv=None):
    from FES_analysis import Read_cube_data
    from FES_analysis.logformat import LINE, kv
    from FES_analysis.scripts import progress_printer, start_logging, stop_logging
    from Grid_preparation.Multiparticle_correction import multiparticle

    argv = sys.argv[1:] if argv is None else list(argv)
    if argv and argv[0].lower().endswith(".json"):
        return from_input(argv)

    args = parse_arguments(argv)
    parameters = {"loading": args.loading, "charge": args.charge, "sigma": args.sigma, "epsilon_K": args.epsilon,
                  "temperature": args.temperature, "cycles": args.cycles, "supercell": args.min_width,
                  "chains": args.chains, "seed": args.seed, "interpolation": args.interpolation}
    try:
        parameters = multiparticle.parameters_with_defaults(parameters, args.probe)
    except ValueError as error:
        sys.exit(str(error))

    output_dir = os.path.abspath(args.output or os.path.dirname(os.path.abspath(args.cube)))
    stem = os.path.splitext(os.path.basename(args.cube))[0]
    handlers = start_logging(output_dir, f"{stem}_multiparticle.log")
    start = time.time()
    try:
        atoms, grid, energies = Read_cube_data.Read_cube_data(args.cube, args.unit)
        log_cube(args.cube, args.unit, grid)
        _, _, _, written = multiparticle.correct_cube(args.cube, parameters, args.unit, output_dir,
                                                      symmetry=args.symmetry, cube_data=(atoms, grid, energies),
                                                      progress=progress_printer("MC cycles"))
        kv(logger, "Output folder:", output_dir)
        kv(logger, "Total time:", f"{time.time() - start:.1f}", "s (wall)")
        logger.info(LINE)
    finally:
        stop_logging(handlers)
    return written


if __name__ == "__main__":                                              #needed: the MC chains start new processes
    main()
