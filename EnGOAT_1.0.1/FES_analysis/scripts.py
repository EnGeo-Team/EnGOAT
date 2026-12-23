"""
Shared parts of the scripts that run one step of the EnGOAT workflow from the terminal (run_sampling.py,
run_trajectory.py, run_multiparticle.py, run_tutrast.py, run_kmc.py in RunFromClient/):

    input.json  ->  the blocks of the step (FES_analysis/input_file.py)  ->  the module of the step  ->  its files

The steps and the files that connect them (all in the folder of input.json, or --output):

    run_sampling.py       File cif + sampling        -> <CIF>_<probe>_<method>.cube         (single-particle grid)
    run_trajectory.py     File xyz + MD_data         -> <CIF>_<element>_MD_<T>K.cube         (free energy grid)
    run_multiparticle.py  File cube / cif + multiparticle
                                                     -> <single-particle cube>_multiparticle.cube
    run_tutrast.py        the final grid + TuTraSt   -> EnGOAT_data.json, NumPy_matrices/, output.log
    run_kmc.py            EnGOAT_data.json + kmc     -> kMC_data in EnGOAT_data.json, kmc.log
    run_engoat.py         all of them in one run (only the steps whose files are missing; File.recompute);
                          the same as python -m FES_analysis
"""
import json
import logging
import os
import sys

logger = logging.getLogger("EnGOAT")
_warnings = []                      #of read_input: logged by start_logging (terminal and log file)


def read_input(path):
    """(data, folder, name) of an input.json file: its parameters (any version: FES_analysis/input_file.py reads them),
    its folder (paths are relative to it; default output folder) and its file name"""
    from FES_analysis import input_file

    path = os.path.abspath(path)
    if not os.path.isfile(path):
        sys.exit(f"Input file not found: {path}")
    with open(path, encoding="utf-8") as f:
        try:
            data = json.load(f)
        except json.JSONDecodeError as error:
            sys.exit(f"{os.path.basename(path)} is not valid JSON: {error}")
    name = os.path.basename(path)
    try:
        warnings = []
        data = input_file.canonical(data, warnings)
        input_file.file_type(data)
    except (KeyError, ValueError) as error:
        sys.exit(f"{name}: {error}")
    _warnings[:] = [f"Warning ({name}): {warning}" for warning in warnings]
    return data, os.path.dirname(path), name


def require_type(data, name, script, *kinds):
    """Stop with a message if the File type of input.json is not one of kinds"""
    from FES_analysis import input_file

    kind = input_file.file_type(data)
    if kind not in kinds:
        sys.exit(f"{script} needs an input.json with File type {' or '.join(kinds)} ({name} has {kind!r}).")
    return kind


def start_logging(output_dir, log_file):
    """The EnGOAT log (all modules) to the terminal and to output_dir/log_file; returns the handlers"""
    os.makedirs(output_dir, exist_ok=True)
    handlers = [logging.StreamHandler(sys.stdout),
                logging.FileHandler(os.path.join(output_dir, log_file), mode="w", encoding="utf-8")]
    for handler in handlers:
        handler.setFormatter(logging.Formatter("%(message)s"))
        handler.setLevel(logging.INFO)
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    for warning in _warnings:                                          #misspelled names in input.json (read_input)
        logger.warning(warning)
    _warnings.clear()
    return handlers


def stop_logging(handlers):
    for handler in handlers:
        logger.removeHandler(handler)
        handler.close()


def progress_printer(label):
    """progress(done, total[, what]) that prints every 10 % to the terminal (not to the log file)"""
    reported = {}

    def progress(done, total, what=label):
        step = int(10 * done / max(total, 1))
        if step > reported.get(what, -1):
            reported[what] = step
            print(f"  {what}: {done}/{total} ({10 * step} %)", flush=True)

    return progress


def missing(path, script, what):
    """Stop: a file of an earlier step is missing"""
    sys.exit(f"{what} not found: {path}\nRun {script} first (or run_engoat.py for the whole workflow).")
