"""
TuTraSt analysis of the final energy grid of an input.json (only this step of the EnGOAT workflow; no grid sampling,
no multi-particle correction, no kMC: FES_analysis/EnGOAT_engine.py with run_kMC=False).

    python run_tutrast.py                        reads ./input.json
    python run_tutrast.py path/to/input.json
    python run_tutrast.py input.json --output other/folder

The grid analysed (in the folder of input.json, or --output), written by the earlier steps:
    File type cube                      the cube file of the File block
    File type cube + multiparticle      <cube>_multiparticle.cube               (run_multiparticle.py)
    File type cif                       <CIF>_<probe>_<method>.cube             (run_sampling.py)
    File type cif + multiparticle       <CIF>_<probe>_<method>_multiparticle.cube (run_sampling.py, run_multiparticle.py)
    File type xyz                       <CIF>_<element>_MD_<T>K.cube            (run_trajectory.py)
The TuTraSt block sets the analysis. Written: output.log, EnGOAT_data.json, NumPy_matrices/ (as python -m FES_analysis);
the kMC simulations are run_kmc.py.

The script finds FES_analysis/ and Grid_preparation/ in the EnGOAT folder above RunFromClient/; run it from any folder.
"""
import argparse
import copy
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   #the EnGOAT folder (FES_analysis/, Grid_preparation/)


def final_grid(data, folder, output_dir):
    """Keyword arguments of FES_analysis.run() for the final grid of input.json, or exit naming the step that is missing"""
    from FES_analysis import input_file
    from FES_analysis.scripts import missing

    data = copy.deepcopy(data)
    data["File"]["recompute"] = False                                   #the grids of the earlier steps, as they are
    kind = input_file.file_type(data)
    kwargs = input_file.run_arguments(data, folder, reuse=True, output_dir=output_dir)
    sampling = kwargs.pop("sampling", None)
    if kind == "cube" and not os.path.exists(input_file.resolve(data["File"]["path"], folder)):
        sys.exit(f"Cube file not found: {data['File']['path']}")
    if kwargs.get("Multiparticle"):                                     #cube: the corrected grid is missing
        missing(os.path.join(kwargs["output_dir"], f"{os.path.splitext(os.path.basename(kwargs['cube_file']))[0]}_multiparticle.cube"),
                "run_multiparticle.py", "Corrected grid")
    if sampling is not None:
        if kind == "xyz":
            missing(kwargs["cube_file"], "run_trajectory.py", "Free energy grid")
        if sampling.get("reuse_single_particle"):                       #sampled, not corrected
            missing(kwargs["cube_file"], "run_multiparticle.py", "Corrected grid")
        missing(sampling["single_particle_cube"], "run_sampling.py", "Single-particle grid")
    kwargs.pop("reused", None)
    return kwargs


def main(argv=None):
    from FES_analysis.EnGOAT_engine import run
    from FES_analysis.scripts import read_input

    parser = argparse.ArgumentParser(description="TuTraSt analysis of the final energy grid of an input.json")
    parser.add_argument("input", nargs="?", default="input.json", help="input.json (default: ./input.json)")
    parser.add_argument("--output", help="output folder (default: the folder of input.json)")
    args = parser.parse_args(argv)

    data, folder, name = read_input(args.input)
    try:
        kwargs = final_grid(data, folder, args.output and os.path.abspath(args.output))
    except ValueError as error:
        sys.exit(f"{name}: {error}")
    kwargs.update(run_kMC=False, Multiparticle=None, input_name=name)
    return run(**kwargs)


if __name__ == "__main__":
    main()
