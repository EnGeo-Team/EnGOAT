"""
Energy of a single-atom probe (Li, Na) on grid points with the MACE-MP-0 foundation model (mace-torch).

    E(point) = E(host + probe atom at the point) - E(host)          rigid host, single points, eV -> kJ/mol

    supercell       the host is repeated until every lattice plane distance is at least MIN_SUPERCELL_WIDTH
                    (12 A = the receptive field of MACE-MP-0, 2 layers x 6 A), so the probe atom does not
                    interact with its own periodic images; there is one probe atom per supercell
    precision       float32 model (fast); the energy difference is summed in float64 from the per-atom energies
                    of each configuration minus those of the host, so the large total energies do not cancel in
                    float32
    speed           configurations are evaluated in batches (BATCH_SIZE) on the GPU if there is one (CUDA),
                    otherwise on all CPU cores; one host calculation in total; if the batched path is not
                    supported by the installed mace-torch version, the points are calculated one at a time
                    with the ASE calculator (same energies, slower)

Needs: torch, mace-torch (python install.py installs them). The model weights (MACE-MP-0 medium) are downloaded
by mace-torch the first time and cached in the user's home folder.
"""
import contextlib
import io
import logging
import os
import sys
import warnings

import numpy as np

from Grid_preparation import grid as grid_tools

logger = logging.getLogger("EnGOAT.sampling")

EV_TO_KJ_MOL = 96.48533212
MIN_SUPERCELL_WIDTH = 12.0          #A
MODEL = "medium"
MODELS = ["medium", "small"]        #MACE-MP-0 sizes offered in the dialog (small: about 3x faster)
MODEL_FOLDER = "mace_models"        #installed EnGOAT: the model weights shipped with it (EnGOAT.spec), no download
BATCH_SIZE = 16
CHECK_TOLERANCE = 1.0               #kJ/mol: the first batched point must agree with the ASE calculator


def available():
    """(True, "") if torch and mace-torch are installed, else (False, reason).
    Only looks for the packages (importing torch takes seconds and prints warnings). In the installed EnGOAT
    (PyInstaller), the packages are also looked for in its _internal folder."""
    missing = [name for name, module in (("torch", "torch"), ("mace-torch", "mace")) if not package_found(module)]
    if missing:
        if getattr(sys, "frozen", False):
            return False, f"MACE is not part of this EnGOAT installation (missing: {', '.join(missing)})."
        return False, f"MACE is not installed (missing: {', '.join(missing)}). Install it with: python install.py"
    return True, ""


def package_found(module):
    """Whether a package can be imported (without importing it)"""
    import importlib.util
    try:
        if importlib.util.find_spec(module) is not None:
            return True
    except (ImportError, ValueError):
        pass
    bundle = getattr(sys, "_MEIPASS", None)                             #installed EnGOAT: its _internal folder
    return bundle is not None and os.path.isfile(os.path.join(bundle, module, "__init__.py"))


def model_label(model):
    """"MACE-MP-0 small" / "MACE-MP-0 medium", or the file name of an own model"""
    return f"MACE-MP-0 {model}" if model in MODELS else f"own model {os.path.basename(str(model))}"


def load_calculator(mace_mp, model, device):
    """The MACE calculator of a model ("small", "medium" or a model file). A model with several heads (fine-tuned
    with multihead fine-tuning) uses the head named "Default" if it has one (mace-torch's choice), otherwise its own
    head (choose_head)."""
    try:
        return mace_mp(model=model, device=device, default_dtype="float32")
    except Exception as error:
        if "head" not in str(error).lower() or not os.path.isfile(str(model)):
            raise
    head = choose_head(model)
    logger.info(f"Model head: {head}")
    return mace_mp(model=model, device=device, default_dtype="float32", head=head)


def choose_head(model_path):
    """The head of a fine-tuned model: the last one that is not the pre-trained head ("pt_head")"""
    import torch
    heads = list(getattr(torch.load(model_path, map_location="cpu", weights_only=False), "heads", None) or ["Default"])
    own = [head for head in heads if head != "pt_head"]
    return (own or heads)[-1]


def model_file(model):
    """The weights of a MACE-MP-0 model: in the installed EnGOAT, the file shipped with it (no internet needed);
    otherwise the model name (mace-torch downloads the file the first time and keeps it in its cache folder)"""
    bundle = getattr(sys, "_MEIPASS", None)
    if bundle is None:
        return model
    try:
        from mace.calculators.foundations_models import mace_mp_urls
        url = mace_mp_urls[model]
    except (ImportError, KeyError):
        return model
    name = "".join(c for c in os.path.basename(url) if c.isalnum() or c in "_")     #as mace-torch names its cache
    path = os.path.join(bundle, MODEL_FOLDER, name)
    return path if os.path.isfile(path) else model


def import_error(error):
    """Message for torch / mace-torch failing to load (installed, but not loadable)"""
    message = f"torch / MACE could not be loaded ({error.__class__.__name__}: {error})."
    if os.name == "nt" and ("DLL" in str(error) or "WinError" in str(error)):
        message += (" On Windows this is usually a missing Microsoft Visual C++ Redistributable: install it from "
                    "https://aka.ms/vs/17/release/vc_redist.x64.exe and try again.")
    return message


@contextlib.contextmanager
def quiet():
    """Silence the library messages of torch / e3nn / mace-torch while they are imported and the model is loaded
    (deprecation warnings, "Using float32 ...", "Default dtype float32 does not match ..."); the download messages
    of the model weights are passed on to the EnGOAT log"""
    output = io.StringIO()
    logging.disable(logging.WARNING)                                    #mace-torch warns through the root logger
    try:
        with warnings.catch_warnings(), contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
            warnings.simplefilter("ignore")
            yield
    finally:
        logging.disable(logging.NOTSET)
        for line in output.getvalue().replace("\r", "\n").splitlines():
            if line.startswith(("Downloading MACE model", "Cached MACE model")):
                logger.info(line.strip())


def supercell_repeats(cell, min_width=MIN_SUPERCELL_WIDTH):
    """Repetitions along a, b, c so that every lattice plane distance of the supercell is >= min_width"""
    return grid_tools.supercell_repeats(cell, min_width)


def host_supercell(structure, repeats):
    """ase.Atoms of the host repeated over the supercell"""
    from ase import Atoms
    host = Atoms(symbols=structure.elements, scaled_positions=structure.frac, cell=structure.cell, pbc=True)
    return host.repeat(tuple(repeats))


def describe(probe, sampling, host_structure):
    """Log lines (label, value, unit) of this method"""
    repeats = supercell_repeats(host_structure.cell)
    n_atoms = len(host_structure.elements) * int(np.prod(repeats))
    return [("Model:", model_label(sampling.get('mace_model', MODEL)), ""),
            ("Supercell:", " x ".join(str(r) for r in repeats), f"({n_atoms} host atoms + 1 {probe['element']})")]


def _device():
    import torch
    if torch.cuda.is_available():
        return "cuda"
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    return "cpu"


def mace_energies(host_structure, points, probe, model=MODEL, batch_size=BATCH_SIZE, progress=None, should_stop=None):
    """Energy (kJ/mol) of the probe atom at each Cartesian point (inside the unit cell of host_structure)"""
    try:
        with quiet():
            import torch
            from mace.calculators import mace_mp
            device = _device()
    except Exception as error:
        logger.exception("Loading torch / MACE failed")
        raise RuntimeError(import_error(error)) from error
    logger.info(f"Loading {model_label(model)} on {device} (float32)...")
    with quiet():
        calculator = load_calculator(mace_mp, model_file(model), device)
    repeats = supercell_repeats(host_structure.cell)
    host = host_supercell(host_structure, repeats)
    element = probe["element"]

    total = len(points)
    if total == 0:
        return np.zeros(0)

    try:
        check = _one_by_one(calculator, host, element, points[:1], None, None)[0]     #reference for the batched path
        energies = _batched(calculator, host, element, points, batch_size, device, progress, should_stop,
                            check=check)
    except InterruptedError:
        raise
    except Exception as error:                                           #API differences between mace-torch versions
        logger.info(f"Batched MACE evaluation not used ({error.__class__.__name__}: {error});")
        logger.info("calculating the points one at a time.")
        energies = _one_by_one(calculator, host, element, points, progress, should_stop)
    del calculator
    if device == "cuda":
        torch.cuda.empty_cache()
    return energies


def _configuration(host, element, point):
    from ase import Atom
    atoms = host.copy()
    atoms.append(Atom(element, position=point))
    return atoms


def _batched(calculator, host, element, points, batch_size, device, progress, should_stop, check=None):
    """Batches of configurations through the model; energy differences from per-atom energies (float64)"""
    with quiet():
        from mace import data as mace_data
        from mace.tools import torch_geometric

    model = calculator.models[0]
    z_table = calculator.z_table
    r_max = float(calculator.r_max)
    heads = getattr(calculator, "available_heads", None)

    head = getattr(calculator, "head", None)

    def to_data(atoms):
        config = mace_data.config_from_atoms(atoms)
        if isinstance(head, str) and hasattr(config, "head"):          #the head the calculator uses (own models)
            config.head = head
        if heads:
            return mace_data.AtomicData.from_config(config, z_table=z_table, cutoff=r_max, heads=heads)
        return mace_data.AtomicData.from_config(config, z_table=z_table, cutoff=r_max)

    def node_energies(configurations):
        loader = torch_geometric.dataloader.DataLoader(dataset=[to_data(a) for a in configurations],
                                                       batch_size=len(configurations), shuffle=False, drop_last=False)
        batch = next(iter(loader)).to(device)
        out = model(batch.to_dict(), compute_force=False, compute_stress=False, training=False)
        node = out["node_energy"].detach().to("cpu").double().numpy()
        owner = batch.batch.detach().to("cpu").numpy()
        return node, owner

    n_host = len(host)
    host_node, _ = node_energies([host])                                #per-atom energies of the empty host

    total = len(points)
    energies = np.empty(total)
    for start in range(0, total, batch_size):
        stop = min(total, start + batch_size)
        node, owner = node_energies([_configuration(host, element, p) for p in points[start:stop]])
        for n in range(stop - start):
            e = node[owner == n]                                       #host atoms first, the probe atom last
            energies[start + n] = np.sum(e[:n_host] - host_node) + e[n_host]
        if start == 0 and check is not None and abs(energies[0] * EV_TO_KJ_MOL - check) > CHECK_TOLERANCE:
            raise ValueError(f"batched energy {energies[0] * EV_TO_KJ_MOL:.3f} kJ/mol differs from the ASE "
                             f"calculator ({check:.3f} kJ/mol)")
        if progress is not None:
            progress(stop, total)
        if should_stop is not None and should_stop():
            raise InterruptedError("Grid sampling stopped.")
    return energies * EV_TO_KJ_MOL


def _one_by_one(calculator, host, element, points, progress, should_stop):
    host = host.copy()
    host.calc = calculator
    E_host = float(host.get_potential_energy())
    total = len(points)
    energies = np.empty(total)
    for n, point in enumerate(points):
        atoms = _configuration(host, element, point)
        atoms.calc = calculator
        energies[n] = float(atoms.get_potential_energy()) - E_host
        if progress is not None and ((n + 1) % 10 == 0 or n + 1 == total):
            progress(n + 1, total)
        if should_stop is not None and should_stop():
            raise InterruptedError("Grid sampling stopped.")
    return energies * EV_TO_KJ_MOL
