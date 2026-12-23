"""
Free energy grid of an MD trajectory (extended XYZ, NVT), as a cube file (only this step of the EnGOAT workflow;
Grid_preparation/Trajectory_histogram/trajectory.py). With the time between frames, also the diffusion coefficients of the MD (MD_diffusion.json).

    python run_trajectory.py                     reads ./input.json
    python run_trajectory.py path/to/input.json
    python run_trajectory.py input.json --output other/folder

input.json: the File block (type "xyz", path) and the MD_data block (CIF_file, element, temperature, frames,
time_between_frames_fs, grid_shape, symmetry; see FES_analysis/input_file.py). The analysis of the grid is run_tutrast.py.

Written to the folder of input.json (or --output):
    <CIF>_<element>_MD_<T>K.cube    F = -RT ln(P / P_max) of the element (kJ/mol)
    <CIF>_P1.cif, <CIF>_trajectory.npz, trajectory.json, MD_diffusion.json (optional), trajectory.log
The grid is always computed (File.recompute applies to python -m FES_analysis).

The script finds FES_analysis/ and Grid_preparation/ in the EnGOAT folder above RunFromClient/; run it from any folder.
"""
import argparse
import logging
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   #the EnGOAT folder (FES_analysis/, Grid_preparation/)

logger = logging.getLogger("EnGOAT")


def main(argv=None):
    from FES_analysis import input_file
    from FES_analysis.logformat import LINE, kv
    from FES_analysis.scripts import progress_printer, read_input, require_type, start_logging, stop_logging
    from Grid_preparation.Trajectory_histogram.trajectory import run_trajectory

    parser = argparse.ArgumentParser(description="MD trajectory (.xyz) -> free energy cube file")
    parser.add_argument("input", nargs="?", default="input.json", help="input.json (default: ./input.json)")
    parser.add_argument("--output", help="output folder (default: the folder of input.json)")
    args = parser.parse_args(argv)

    data, folder, name = read_input(args.input)
    require_type(data, name, "run_trajectory.py", "xyz")
    try:
        kwargs = input_file.run_arguments(data, folder, reuse=False, output_dir=args.output and os.path.abspath(args.output))
    except ValueError as error:
        sys.exit(f"{name}: {error}")
    sampling = kwargs["sampling"]
    output_dir = kwargs["output_dir"]

    handlers = start_logging(output_dir, "trajectory.log")
    start = time.time()
    try:
        kv(logger, "Input file:", name)
        cube_file = run_trajectory(sampling, progress=progress_printer("MB"))
        kv(logger, "Free energy grid:", os.path.basename(cube_file))
        kv(logger, "Output folder:", output_dir)
        kv(logger, "Total time:", f"{time.time() - start:.1f}", "s (wall)")
        logger.info(LINE)
    finally:
        stop_logging(handlers)
    return str(cube_file)


if __name__ == "__main__":
    main()
