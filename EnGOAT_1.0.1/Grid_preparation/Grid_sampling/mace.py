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

Needs: torch, mace-torch (python install.py installs them). The model weights (MACE-MP-0 small, medium) are
downloaded once and cached in mace-torch's cache folder (~/.cache/mace), where mace-torch also finds them; the
installed EnGOAT ships them. EnGOAT downloads them itself (download_model) rather than leaving it to mace-torch,
so that the certificates of the operating system are used (truststore) and a failed download leaves no broken file:
Python from python.org on macOS has no certificates of its own until "Install Certificates.command" is run, and
networks that inspect HTTPS (companies, universities) use certificates that only the operating system knows.
python install.py downloads the weights right after installing MACE; python -m Grid_preparation.Grid_sampling.mace
downloads them at any time.
"""
import contextlib
import io
import logging
import os
import shutil
import sys
import tempfile
import warnings

import numpy as np

from Grid_preparation import grid as grid_tools
from Grid_preparation import resources

logger = logging.getLogger("EnGOAT.sampling")

EV_TO_KJ_MOL = 96.48533212
MIN_SUPERCELL_WIDTH = 12.0          #A
MODEL = "medium"
MODELS = ["medium", "small"]        #MACE-MP-0 sizes offered in the dialog (small: about 3x faster)
MODEL_FOLDER = "mace_models"        #installed EnGOAT: the model weights shipped with it (EnGOAT.spec), no download
BATCH_SIZE = 16                     #configurations per batch at most; fewer if they do not fit into the free memory
MEMORY_USE = 0.5                    #fraction of the free memory (on a cluster: below the job's limit) a batch may use
CHECK_TOLERANCE = 1.0               #kJ/mol: the first batched point must agree with the ASE calculator
CACHE_FOLDER = os.path.join(os.path.expanduser("~"), ".cache", "mace")     #mace-torch's cache folder
DOWNLOAD_TIMEOUT = 60               #s without data before a download is given up
MODEL_URLS = {                      #if mace-torch does not list them (mace_mp_urls)
    "small": "https://github.com/ACEsuit/mace-mp/releases/download/mace_mp_0/2023-12-10-mace-128-L0_energy_epoch-249.model",
    "medium": "https://github.com/ACEsuit/mace-mp/releases/download/mace_mp_0/2023-12-03-mace-128-L1_epoch-199.model",
}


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
    """The weights file of a model: an own model is its own file; for MACE-MP-0, the file shipped with the installed
    EnGOAT, otherwise the file in mace-torch's cache folder, downloaded first if it is not there (download_model)"""
    if model not in MODELS:
        return model
    url = model_url(model)
    bundle = getattr(sys, "_MEIPASS", None)
    if bundle is not None:
        path = os.path.join(bundle, MODEL_FOLDER, cache_name(url))
        if os.path.isfile(path):
            return path
    path = os.path.join(CACHE_FOLDER, cache_name(url))
    if os.path.isfile(path) and os.path.getsize(path) > 0:
        return path
    return download_model(model, url, path)


def model_url(model):
    """Download address of a MACE-MP-0 model: mace-torch's (mace_mp_urls), or MODEL_URLS"""
    try:
        with quiet():
            from mace.calculators.foundations_models import mace_mp_urls
        return mace_mp_urls[model]
    except (ImportError, KeyError, AttributeError):
        return MODEL_URLS[model]


def cache_name(url):
    """File name of the weights in the cache folder, as mace-torch names it (only letters, digits and _)"""
    return "".join(c for c in os.path.basename(url) if c.isalnum() or c in "_")


def ssl_contexts():
    """SSL contexts to download with, in this order: the certificate store of the operating system (truststore;
    also knows the certificates of networks that inspect HTTPS), the certifi bundle, Python's default"""
    import ssl
    contexts = []
    try:
        import truststore
        contexts.append(("system certificates", truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)))
    except Exception:                                                   #not installed, or not supported here
        pass
    try:
        import certifi
        contexts.append(("certifi", ssl.create_default_context(cafile=certifi.where())))
    except Exception:
        pass
    contexts.append(("Python default", ssl.create_default_context()))
    return contexts


def is_certificate_error(error):
    import ssl
    return isinstance(getattr(error, "reason", error), ssl.SSLError)


def download_model(model, url, path):
    """Download the weights to path (via a temporary file in the same folder, so that an interrupted download leaves
    no broken file). A certificate error is retried with the next SSL context (ssl_contexts); any other error
    (no internet, address not found) ends the download. Returns path; RuntimeError with what to do if it fails."""
    import urllib.request
    folder = os.path.dirname(path)
    os.makedirs(folder, exist_ok=True)
    logger.info(f"Downloading {model_label(model)} (once) from {url}")
    errors = []
    for name, context in ssl_contexts():
        opener = urllib.request.build_opener(urllib.request.HTTPSHandler(context=context))    #proxies: as urllib
        handle, partial = tempfile.mkstemp(prefix=cache_name(url), suffix=".part", dir=folder)
        try:
            with os.fdopen(handle, "wb") as out, opener.open(url, timeout=DOWNLOAD_TIMEOUT) as response:
                expected = response.headers.get("Content-Length")
                shutil.copyfileobj(response, out, 1 << 20)
            size = os.path.getsize(partial)
            if size == 0 or (expected is not None and size != int(expected)):
                raise OSError(f"incomplete download ({size} of {expected} bytes)")
            os.chmod(partial, 0o644)                                    #mkstemp: owner only
            os.replace(partial, path)
            logger.info(f"Saved as {path}")
            return path
        except Exception as error:
            errors.append(f"{name}: {getattr(error, 'reason', error)}")
            if not is_certificate_error(error):
                break
        finally:
            if os.path.exists(partial):
                os.remove(partial)
    raise RuntimeError(download_error(model, url, path, errors))


def download_error(model, url, path, errors):
    """What to do when the weights could not be downloaded"""
    lines = [f"The {model_label(model)} weights could not be downloaded ({'; '.join(errors)}).",
             "Download the file in a web browser from",
             f"    {url}",
             "and save it, renamed, as",
             f"    {path}",
             "then start the calculation again."]
    if any("CERTIFICATE" in error.upper() for error in errors):
        lines.append("The secure connection could not be verified (certificate error).")
        try:
            import truststore                                           # noqa: F401
        except ImportError:
            lines.append("Installing truststore (python -m pip install truststore) lets EnGOAT use the certificates "
                         "of the operating system.")
        if sys.platform == "darwin":
            lines.append("With Python from python.org on macOS, running 'Install Certificates.command' in the Python "
                         "folder of Applications also fixes this.")
    return "\n".join(lines)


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
    torch.set_num_threads(resources.usable_cpus())                     #the cores of the job, not of the whole node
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
    path = model_file(model)                                            #outside quiet(): its download is logged
    logger.info(f"Loading {model_label(model)} on {device} (float32)...")
    with quiet():
        calculator = load_calculator(mace_mp, path, device)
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
        import torch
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
        with torch.no_grad():                                           #energies only: no autograd graph (memory)
            out = model(batch.to_dict(), compute_force=False, compute_stress=False, training=False)
        node = out["node_energy"].detach().to("cpu").double().numpy()
        owner = batch.batch.detach().to("cpu").numpy()
        return node, owner

    n_host = len(host)
    host_node, _ = node_energies([host])                                #per-atom energies of the empty host

    total = len(points)
    energies = np.empty(total)

    def evaluate(start, stop):
        node, owner = node_energies([_configuration(host, element, p) for p in points[start:stop]])
        for n in range(stop - start):
            e = node[owner == n]                                       #host atoms first, the probe atom last
            energies[start + n] = np.sum(e[:n_host] - host_node) + e[n_host]

    #The first point alone: checks the batched path against the ASE calculator, and measures the memory of one
    #configuration, from which the batch size is chosen (a batch that does not fit is killed by the system)
    measured = resources.peak_memory_reset()
    before = resources.current_memory()
    evaluate(0, 1)
    if check is not None and abs(energies[0] * EV_TO_KJ_MOL - check) > CHECK_TOLERANCE:
        raise ValueError(f"batched energy {energies[0] * EV_TO_KJ_MOL:.3f} kJ/mol differs from the ASE "
                         f"calculator ({check:.3f} kJ/mol)")
    peak = resources.peak_memory()
    per_configuration = peak - before if measured and before is not None and peak is not None else None
    batch_size = fitted_batch_size(batch_size, per_configuration)
    if progress is not None:
        progress(1, total)

    start = 1
    while start < total:
        stop = min(total, start + batch_size)
        evaluate(start, stop)
        if progress is not None:
            progress(stop, total)
        if should_stop is not None and should_stop():
            raise InterruptedError("Grid sampling stopped.")
        start = stop
    return energies * EV_TO_KJ_MOL


def fitted_batch_size(batch_size, per_configuration):
    """At most batch_size configurations, and only as many as fit into MEMORY_USE of the free memory (on a cluster:
    the memory left below the job's limit). per_configuration: measured memory of one configuration in bytes, or None
    (then batch_size, limited by an estimate of 200 MB per configuration if the free memory is known)"""
    free = resources.available_memory()
    if free is None:
        return batch_size
    if per_configuration is None or per_configuration <= 0:
        per_configuration = 200 * 2 ** 20
    fitted = max(1, min(batch_size, int(MEMORY_USE * free // per_configuration)))
    if fitted < batch_size:
        logger.info(f"MACE batch size: {fitted} configurations (about {per_configuration / 2 ** 20:.0f} MB each, "
                    f"{free / 2 ** 30:.1f} GB free)")
    return fitted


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


def download_models(models=MODELS):
    """Make sure the MACE-MP-0 weights are on this computer (download those that are missing); True if all are"""
    ok = True
    for model in models:
        try:
            print(f"{model_label(model)}: {model_file(model)}")
        except Exception as error:
            print(error)
            ok = False
    return ok


if __name__ == "__main__":                                              #python -m Grid_preparation.Grid_sampling.mace
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    sys.exit(0 if download_models() else 1)
