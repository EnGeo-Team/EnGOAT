"""
input.json: the parameters of one EnGOAT calculation, the same structure for all three kinds of input.

    {
        "File":          {"type": "cube" | "cif" | "xyz", "path": "...", ...}    what is read
        "sampling":      {...}       type "cif": energy grid of a probe (Grid_preparation/Grid_sampling/pipeline.py)
        "MD_data":       {...}       type "xyz": free energy grid of an MD trajectory (Grid_preparation/Trajectory_histogram/trajectory.py)
        "multiparticle": {...}       types "cube" and "cif": multi-particle correction (Grid_preparation/Multiparticle_correction/multiparticle.py)
        "TuTraSt":       {...}       all types: the analysis
        "kmc":           {...}       all types: kMC simulations
    }

Only the blocks of the file type are read; a block that does not apply is ignored (and not written). Paths are
relative to the folder of input.json, or absolute. The results are written to the folder of input.json.

File
    type            "cube", "cif" or "xyz"
    path            the cube file, the CIF file or the trajectory
    energy_unit     cube only: unit of the cube energies ("kJ/mol", "kcal/mol", "Ry", "eV", "Hartree"; default kJ/mol)
    recompute       cif, xyz and a cube with the multi-particle correction: the energy grid of the workflow is
                    reused if it is already in the folder (false, default), or always computed again (true)
sampling (cif)
    probe, method, grid_shape (null: default), interpolation, vdW_scale, remove_probe_atoms, FF_cutoff, symprec,
    probe_parameters (Custom probe: sigma, epsilon_K, mass)
MD_data (xyz)
    CIF_file (required), element, temperature, frames {first, last, every}, time_between_frames_fs (MD diffusion),
    grid_shape (null: default), symmetry, symprec; optional (default: detected from the framework atoms): supercell
    (repetitions of the CIF cell in the MD box), origin (A: the point of the MD coordinates at the CIF origin)
multiparticle (cube, cif)
    run, loading, charge, sigma, epsilon_K, temperature, cycles, supercell, chains, seed;
    cube only: probe (defaults of charge and LJ), interpolation
TuTraSt
    Analysis_unit (of E_step, E_cutoff and the energies in output.log; default kJ/mol), E_step, E_cutoff (number or
    "zero"; a missing one: the default energy in Analysis_unit), E_threshold ("E_step" or a number in Analysis_unit),
    Dynamic_E_step, Dynamic_E_cutoff, Apply_symmetry (true/false, or "force": all symmetry operations of the atoms,
    also those that a noisy grid does not follow within the tolerance), Small_basins
kmc
    run, temperatures, steps, runs, particle_mass (kg/mol; null or missing: the mass of the probe or element)

Block and parameter names are case-insensitive ("tutrast", "E_STEP" and "e step" are read as "TuTraSt" and
"E_step"). A name that is not known, or a block that the file type does not use, gives a warning (with the likely
intended name) and is ignored: canonical(data, warnings).
Input files of earlier versions (with "cube_file" at the top level) are read too.

    kwargs = run_arguments(data, folder)          input.json (any version) -> keyword arguments of FES_analysis.run()
                                                  (kwargs["input_warnings"]: the warnings, logged by the run)
    data = input_from_arguments(kwargs, folder)   keyword arguments of FES_analysis.run() -> input.json
"""
import difflib
import os
from pathlib import Path

from FES_analysis import defaults
from FES_analysis import energy_units
from FES_analysis.defaults import is_on, on_off, DEFAULT_MASS                  #noqa: F401 (used by the scripts)

FILE_TYPES = ("cube", "cif", "xyz")
BLOCKS = {"cube": ("multiparticle",), "cif": ("sampling", "multiparticle"), "xyz": ("MD_data",)}

TUTRAST_DEFAULTS = defaults.TUTRAST
KMC_DEFAULTS = defaults.KMC

SAMPLING_KEYS = ("probe", "method", "grid_shape", "interpolation", "vdW_scale", "remove_probe_atoms", "FF_cutoff",
                 "symprec", "probe_parameters")
MD_KEYS = ("CIF_file", "element", "temperature", "frames", "time_between_frames_fs", "grid_shape", "symmetry", "symprec",
           "supercell", "origin")
MULTIPARTICLE_KEYS = ("run", "loading", "probe", "charge", "sigma", "epsilon_K", "temperature", "cycles", "supercell",
                      "interpolation", "chains", "seed")

SCHEMA = {                                                              #block -> its parameters
    "File": ("type", "path", "energy_unit", "recompute"),
    "sampling": SAMPLING_KEYS,
    "MD_data": MD_KEYS,
    "multiparticle": MULTIPARTICLE_KEYS,
    "TuTraSt": tuple(TUTRAST_DEFAULTS),
    "kmc": tuple(KMC_DEFAULTS),
}
NESTED = {("sampling", "probe_parameters"): ("sigma", "epsilon_K", "mass"),   #parameters that are blocks themselves
          ("MD_data", "frames"): ("first", "last", "every")}


# ----------------------------------------------------------------------------------------------------------------------
# Names: case-insensitive, checked
# ----------------------------------------------------------------------------------------------------------------------

def _key(name):
    """Comparison form of a name: lower case, spaces and hyphens as underscores"""
    return str(name).strip().lower().replace(" ", "_").replace("-", "_")


def _match(name, known, where, warnings):
    """The known name that `name` is (any case), or None with a warning naming the closest known name"""
    lookup = {_key(k): k for k in known}
    if _key(name) in lookup:
        return lookup[_key(name)]
    close = difflib.get_close_matches(_key(name), list(lookup), n=1, cutoff=0.6)
    hint = f'; did you mean "{lookup[close[0]]}"?' if close else f' (known: {", ".join(known)})'
    prefix = f'{where.rstrip(".")}: ' if where else ""
    warnings.append(f'{prefix}"{name}" is not a known {"block" if not where else "parameter"} and is ignored{hint}')
    return None


def _block(values, known, where, warnings, nested=None):
    if not isinstance(values, dict):
        warnings.append(f'{where.rstrip(".")} should be a block {{...}}; it is ignored')
        return {}
    out = {}
    for name, value in values.items():
        key = _match(name, known, where, warnings)
        if key is None:
            continue
        sub = (nested or {}).get(key)
        if sub and isinstance(value, dict):
            value = _block(value, sub, f"{where}{key}.", warnings)
        out[key] = value
    return out


def canonical(data, warnings=None):
    """input.json (any version, names in any case) -> the canonical form: known block and parameter names only.
    Unknown names and blocks that the file type does not use are left out, each with a message in `warnings`."""
    warnings = [] if warnings is None else warnings
    if not isinstance(data, dict):
        raise ValueError("input.json must contain one object {...} with the blocks")
    blocks = {}
    for name, value in data.items():
        if _key(name) in {_key(b) for b in SCHEMA}:
            blocks[_match(name, SCHEMA, "", warnings)] = value
        elif _key(name) in ("cube_file",):                             #earlier versions
            blocks["cube_file"] = value
        else:
            _match(name, list(SCHEMA), "", warnings)
    if "File" not in blocks:
        blocks = _legacy(blocks)
    out = {}
    for name, values in blocks.items():
        nested = {key: sub for (block, key), sub in NESTED.items() if block == name}
        out[name] = _block(values, SCHEMA[name], f"{name}.", warnings, nested)
    kind = str(out.get("File", {}).get("type", "")).strip().lower()
    if kind in FILE_TYPES:
        out["File"]["type"] = kind
        for name in ("sampling", "MD_data", "multiparticle"):
            if name in out and name not in BLOCKS[kind]:
                warnings.append(f'the "{name}" block is not used for File type "{kind}" and is ignored')
                del out[name]
    return out


def check(data):
    """The warnings of an input.json: unknown or misspelled blocks and parameters, blocks not used by the file type"""
    warnings = []
    canonical(data, warnings)
    return warnings


def resolve(path, folder):
    """A path of input.json: relative to its folder, or absolute"""
    path = Path(os.path.expanduser(str(path)))
    return path if path.is_absolute() else Path(folder) / path


def relative(path, folder):
    """A path written to input.json: relative to its folder if possible (absolute on another drive)"""
    try:
        return Path(os.path.relpath(os.path.abspath(path), os.path.abspath(folder))).as_posix()
    except ValueError:
        return Path(os.path.abspath(path)).as_posix()


# ----------------------------------------------------------------------------------------------------------------------
# Older input files
# ----------------------------------------------------------------------------------------------------------------------

def _legacy(old):
    """input.json of earlier versions ("cube_file" at the top level, the CIF or trajectory in "sampling") -> new format"""
    old = {name: (dict(value) if isinstance(value, dict) else value) for name, value in old.items()}
    lower = lambda block: {_key(k): v for k, v in (old.get(block) or {}).items()}
    sampling = dict(old.get("sampling") or {})
    tutrast = {k: v for k, v in (old.get("TuTraSt") or {}).items() if _key(k) != "e_unit"}
    unit = lower("TuTraSt").get("e_unit", "kJ/mol")
    data = {"TuTraSt": tutrast, "kmc": dict(old.get("kmc") or {})}
    s = lower("sampling")
    if s.get("trajectory_file"):
        data["File"] = {"type": "xyz", "path": s["trajectory_file"]}
        data["MD_data"] = {k: v for k, v in sampling.items() if _key(k) in {_key(m) for m in MD_KEYS}}
    elif sampling:
        if not s.get("cif_file"):
            raise ValueError('input.json has no "File" block (and no CIF file in "sampling")')
        data["File"] = {"type": "cif", "path": s["cif_file"]}
        data["sampling"] = {k: v for k, v in sampling.items() if _key(k) in {_key(m) for m in SAMPLING_KEYS}}
        if s.get("multiparticle"):
            data["multiparticle"] = {"run": True, **s["multiparticle"]}
    else:
        if not old.get("cube_file"):
            raise ValueError('input.json has no "File" block (type and path of the input)')
        data["File"] = {"type": "cube", "path": old["cube_file"], "energy_unit": unit}
        if is_on(lower("multiparticle").get("run", False)):
            data["multiparticle"] = dict(old["multiparticle"])
    return data


# ----------------------------------------------------------------------------------------------------------------------
# input.json -> FES_analysis.run()
# ----------------------------------------------------------------------------------------------------------------------

def file_type(data):
    data = canonical(data)
    kind = str(data["File"].get("type", "")).strip().lower()
    if kind not in FILE_TYPES:
        raise ValueError(f'File.type must be one of {", ".join(FILE_TYPES)} (got {data["File"].get("type")!r})')
    if not data["File"].get("path"):
        raise ValueError("File.path is missing (the cube file, CIF file or trajectory)")
    return kind


def _number(block, name, values, kind=float):
    """values[name] as a number, or a ValueError naming the parameter"""
    try:
        return kind(values[name])
    except (TypeError, ValueError):
        raise ValueError(f"{block}.{name} must be a number (got {values[name]!r})") from None


def kmc_settings(data):
    """The kmc block of input.json `data` as numbers: {"run", "temperatures", "steps", "runs", "particle_mass"}
    (kg/mol: the one given, or that of the probe (CIF), of the element (trajectory) or DEFAULT_MASS (cube)).
    No file is read (kMC on earlier results: FES_analysis/kMC.py, Diffusion > Run kMC simulations)."""
    data = canonical(data)
    kind = file_type(data)
    kmc = {**KMC_DEFAULTS, **(data.get("kmc") or {})}
    temperatures = kmc["temperatures"]
    temperatures = list(temperatures) if isinstance(temperatures, (list, tuple)) else [temperatures]
    try:
        temperatures = [float(T) for T in temperatures]
    except (TypeError, ValueError):
        raise ValueError(f"kmc.temperatures must be a list of numbers (got {kmc['temperatures']!r})") from None

    mass = kmc.get("particle_mass")
    if mass is None and kind == "cif":
        from Grid_preparation.probes import PROBES
        block = data.get("sampling") or {}
        mass = (block.get("probe_parameters") or {}).get("mass") or PROBES[block.get("probe", "CH4")]["mass"]
    elif mass is None and kind == "xyz":
        from Grid_preparation.Trajectory_histogram.trajectory import element_mass, element_symbol
        mass = element_mass(element_symbol((data.get("MD_data") or {}).get("element", "Li")))
    elif mass is None:
        mass = DEFAULT_MASS

    return {"run": is_on(kmc["run"]),
            "temperatures": [int(T) if T.is_integer() else T for T in temperatures],
            "steps": _number("kmc", "steps", kmc, int),
            "runs": _number("kmc", "runs", kmc, int),
            "particle_mass": _number("kmc", "particle_mass", {"particle_mass": mass})}


def run_arguments(data, folder, reuse=True, output_dir=None):
    """Keyword arguments of FES_analysis.run() for input.json `data` in `folder` (the folder of input.json: the paths are
    relative to it, and the results are written there unless output_dir is given). reuse: an energy grid of the workflow that is already in the folder is analysed instead of computed
    again, unless File.recompute is true. The extra key "reused" names such a grid (for the log), or is None."""
    warnings = []
    data = canonical(data, warnings)
    folder = Path(folder)
    output = Path(output_dir) if output_dir else folder
    kind = file_type(data)
    source = data["File"]
    path = resolve(source["path"], folder)
    tutrast = {**TUTRAST_DEFAULTS, **(data.get("TuTraSt") or {})}
    kmc = kmc_settings(data)
    mp = data.get("multiparticle") or {}
    multiparticle = {k: v for k, v in mp.items() if k != "run"} if is_on(mp.get("run", bool(mp))) else None

    try:
        analysis_unit = energy_units.canonical(tutrast["Analysis_unit"])
    except ValueError as error:
        raise ValueError(f"TuTraSt.Analysis_unit: {error}") from None
    given = data.get("TuTraSt") or {}                                   #missing E_step / E_cutoff: the default energies,
    for name in ("E_step", "E_cutoff"):                                 #in the analysis unit
        if given.get(name) is None:
            tutrast[name] = float(f"{energy_units.from_kJ(TUTRAST_DEFAULTS[name], analysis_unit):.6g}")
    E_cutoff = tutrast["E_cutoff"]
    if not (isinstance(E_cutoff, str) and E_cutoff.strip().lower() == "zero"):
        E_cutoff = _number("TuTraSt", "E_cutoff", tutrast)
    E_threshold = tutrast["E_threshold"]
    if not (isinstance(E_threshold, str) and E_threshold.strip().lower() in ("e_step", "step")):
        try:
            E_threshold = _number("TuTraSt", "E_threshold", tutrast)
        except ValueError:
            raise ValueError(f'TuTraSt.E_threshold must be "E_step" or a number (got {E_threshold!r})') from None
    else:
        E_threshold = "E_step"
    kwargs = dict(
        E_unit="kJ/mol",
        Analysis_unit=analysis_unit,
        E_step=_number("TuTraSt", "E_step", tutrast),
        E_cutoff=E_cutoff,
        E_threshold=E_threshold,
        Dynamic_E_step=on_off(tutrast["Dynamic_E_step"]),
        Dynamic_E_cutoff=on_off(tutrast["Dynamic_E_cutoff"]),
        Apply_symmetry=defaults.symmetry_mode(tutrast["Apply_symmetry"]),
        Small_basins=_number("TuTraSt", "Small_basins", {"Small_basins": tutrast["Small_basins"] or 0}, int),
        run_kMC=kmc["run"],
        temperatures=kmc["temperatures"],
        kMC_steps=kmc["steps"],
        kMC_runs=kmc["runs"],
        particle_mass=kmc["particle_mass"],
        output_dir=str(output),
    )

    if kind == "cube":
        kwargs["cube_file"] = str(path)
        kwargs["E_unit"] = source.get("energy_unit", "kJ/mol")
        kwargs["Multiparticle"] = multiparticle
        if multiparticle:
            corrected = output / f"{path.stem}_multiparticle.cube"       #written by the correction (EnGOAT_engine.py)
            if reuse and not is_on(source.get("recompute", False)) and corrected.exists():
                kwargs.update(cube_file=str(corrected), Multiparticle=None, reused=str(corrected))

    elif kind == "cif":
        from Grid_preparation.Grid_sampling.pipeline import default_sampling
        block = data.get("sampling") or {}
        probe = block.get("probe", "CH4")
        method = block.get("method", "UFF")
        sampling = default_sampling(path, output, probe=probe, method=method, grid_shape=block.get("grid_shape"),
                                    remove_probe_atoms=is_on(block.get("remove_probe_atoms", True)),
                                    interpolation=int(block.get("interpolation", 0) or 0),
                                    multiparticle=multiparticle, vdW_scale=block.get("vdW_scale"),
                                    probe_parameters=block.get("probe_parameters"))
        for key in ("FF_cutoff", "symprec"):
            if key in block and key in sampling:
                sampling[key] = block[key]
        kwargs["cube_file"] = sampling["cube_file"]
        kwargs["sampling"] = sampling

    else:                                                               #xyz
        from Grid_preparation.Trajectory_histogram.trajectory import default_trajectory
        block = data.get("MD_data") or {}
        if not block.get("CIF_file"):
            raise ValueError("MD_data: CIF_file is required for a trajectory (framework, unit cell, symmetry)")
        if block.get("temperature") is None:
            raise ValueError("MD_data: the temperature of the MD is required")
        sampling = default_trajectory(path, resolve(block["CIF_file"], folder), output,
                                      element=block.get("element", "Li"), temperature=float(block["temperature"]),
                                      frames=block.get("frames"), grid_shape=block.get("grid_shape"),
                                      symmetry=is_on(block.get("symmetry", True)),
                                      time_between_frames_fs=block.get("time_between_frames_fs"),
                                      supercell=block.get("supercell"), origin=block.get("origin"))
        if "symprec" in block:
            sampling["symprec"] = block["symprec"]
        kwargs["cube_file"] = sampling["cube_file"]
        kwargs["sampling"] = sampling

    if "sampling" in kwargs and reuse and not is_on(source.get("recompute", False)):
        if Path(kwargs["cube_file"]).exists():
            kwargs["reused"] = kwargs.pop("sampling")["cube_file"]        #the grid of an earlier run: analysed again
        elif kwargs["sampling"].get("multiparticle") and Path(kwargs["sampling"]["single_particle_cube"]).exists():
            kwargs["sampling"]["reuse_single_particle"] = True           #sampled already (run_sampling.py): only the correction
    kwargs.setdefault("reused", None)
    kwargs["input_warnings"] = warnings
    return kwargs


# ----------------------------------------------------------------------------------------------------------------------
# FES_analysis.run() -> input.json
# ----------------------------------------------------------------------------------------------------------------------

def input_from_arguments(kwargs, folder, source=None):
    """input.json for keyword arguments of FES_analysis.run() (as the dialogs give them) in `folder`. source: the File,
    sampling, MD_data and multiparticle blocks of an earlier input.json to keep (Rerun EnGOAT: only the analysis is
    new, the energy grid is the one of that run)."""
    folder = Path(folder)
    data = {}
    if source:
        source = canonical(source)
        for name in ("File",) + BLOCKS[file_type(source)]:
            if name in source:
                data[name] = source[name]
    else:
        sampling = kwargs.get("sampling")
        if sampling and sampling.get("trajectory_file"):
            data["File"] = {"type": "xyz", "path": relative(sampling["trajectory_file"], folder)}
            block = {key: sampling[key] for key in MD_KEYS if key in sampling}
            block["CIF_file"] = relative(sampling["CIF_file"], folder)
            data["MD_data"] = block
        elif sampling:
            data["File"] = {"type": "cif", "path": relative(sampling["CIF_file"], folder)}
            data["sampling"] = {key: sampling[key] for key in SAMPLING_KEYS if key in sampling}
            if sampling.get("multiparticle"):
                data["multiparticle"] = {"run": True, **sampling["multiparticle"]}
        else:
            data["File"] = {"type": "cube", "path": relative(kwargs["cube_file"], folder),
                            "energy_unit": kwargs.get("E_unit", "kJ/mol")}
            if kwargs.get("Multiparticle"):
                data["multiparticle"] = {"run": True, **kwargs["Multiparticle"]}
    kind = data["File"]["type"]
    if not source and (kind != "cube" or "multiparticle" in data):
        data["File"]["recompute"] = False                               #reuse the energy grid of an earlier run
    for name in ("sampling", "MD_data"):                               #the default tolerance is not written
        if name in data and data[name].get("symprec") == 1e-3:
            data[name] = {key: value for key, value in data[name].items() if key != "symprec"}
    analysis_unit = energy_units.canonical(kwargs.get("Analysis_unit"))
    E_step, E_cutoff = kwargs.get("E_step"), kwargs.get("E_cutoff")
    data["TuTraSt"] = {
        "Analysis_unit": analysis_unit,
        "E_step": float(f"{energy_units.from_kJ(TUTRAST_DEFAULTS['E_step'], analysis_unit):.6g}") if E_step is None else E_step,
        "E_cutoff": float(f"{energy_units.from_kJ(TUTRAST_DEFAULTS['E_cutoff'], analysis_unit):.6g}") if E_cutoff is None else E_cutoff,
        "E_threshold": kwargs.get("E_threshold", TUTRAST_DEFAULTS["E_threshold"]),
        "Dynamic_E_step": is_on(kwargs.get("Dynamic_E_step", True)),
        "Dynamic_E_cutoff": is_on(kwargs.get("Dynamic_E_cutoff", True)),
        "Apply_symmetry": ("force" if defaults.symmetry_mode(kwargs.get("Apply_symmetry", False)) == "force"
                           else is_on(kwargs.get("Apply_symmetry", False))),
        "Small_basins": kwargs.get("Small_basins", TUTRAST_DEFAULTS["Small_basins"]),
    }
    data["kmc"] = {
        "run": bool(kwargs.get("run_kMC", True)),
        "temperatures": list(kwargs.get("temperatures", KMC_DEFAULTS["temperatures"])),
        "steps": kwargs.get("kMC_steps", KMC_DEFAULTS["steps"]),
        "runs": kwargs.get("kMC_runs", KMC_DEFAULTS["runs"]),
        "particle_mass": kwargs.get("particle_mass"),
    }
    return data


# ----------------------------------------------------------------------------------------------------------------------
# Helpers for the application
# ----------------------------------------------------------------------------------------------------------------------

def energy_unit(data):
    """Unit of the cube files of a calculation (only a cube input can have another unit than kJ/mol)"""
    data = canonical(data)
    return data["File"].get("energy_unit", "kJ/mol") if file_type(data) == "cube" else "kJ/mol"


def single_particle_cube(data, folder):
    """The energy grid before the multi-particle correction: the cube file read, or the one the grid sampling wrote
    (None for a trajectory)"""
    data = canonical(data)
    kind = file_type(data)
    if kind == "cube":
        return resolve(data["File"]["path"], folder)
    if kind == "cif":
        kwargs = run_arguments(data, folder, reuse=False)
        return Path(kwargs["sampling"]["single_particle_cube"])
    return None
