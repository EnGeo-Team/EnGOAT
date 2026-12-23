"""
Grid sampling of a CIF file: the single-particle energy grid of the probe, as a cube file (only this step of the
EnGOAT workflow; Grid_preparation/Grid_sampling/pipeline.py).

    python run_sampling.py                       reads ./input.json
    python run_sampling.py path/to/input.json
    python run_sampling.py input.json --output other/folder

input.json: the File block (type "cif", path) and the sampling block (probe, method, grid_shape, interpolation, ...;
see FES_analysis/input_file.py). The other blocks are not used here: the multi-particle correction is run_multiparticle.py,
the analysis run_tutrast.py.

Written to the folder of input.json (or --output):
    <CIF>_<probe>_<method>.cube     the single-particle energies (kJ/mol)
    <CIF>_P1.cif, <CIF>_grid.npz, sampling.json, sampling.log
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
    from Grid_preparation.Grid_sampling.pipeline import run_sampling

    parser = argparse.ArgumentParser(description="Grid sampling of a CIF file -> single-particle cube file")
    parser.add_argument("input", nargs="?", default="input.json", help="input.json (default: ./input.json)")
    parser.add_argument("--output", help="output folder (default: the folder of input.json)")
    args = parser.parse_args(argv)

    data, folder, name = read_input(args.input)
    require_type(data, name, "run_sampling.py", "cif")
    kwargs = input_file.run_arguments(data, folder, reuse=False, output_dir=args.output and os.path.abspath(args.output))
    sampling = kwargs["sampling"]
    output_dir = kwargs["output_dir"]

    handlers = start_logging(output_dir, "sampling.log")
    start = time.time()
    try:
        kv(logger, "Input file:", name)
        cube_file = run_sampling(sampling, progress=progress_printer("points"))
        kv(logger, "Single-particle grid:", os.path.basename(cube_file))
        kv(logger, "Output folder:", output_dir)
        kv(logger, "Total time:", f"{time.time() - start:.1f}", "s (wall)")
        logger.info(LINE)
    finally:
        stop_logging(handlers)
    return str(cube_file)


if __name__ == "__main__":                                              #needed: MACE / UFF workers start new processes
    main()
