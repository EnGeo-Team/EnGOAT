"""
Probes and the methods that compute their energy on the grid.

    CH4     united atom (TraPPE), UFF Lennard-Jones (Grid_preparation/Grid_sampling/uff.py)
    Custom  a Lennard-Jones probe with the user's sigma, epsilon/k and mass (UFF method only; "custom": the dialog
            asks for them and passes them as the sampling parameter "probe_parameters", see probe_definition)
    Li, Na, K  Li/Na/K atom/ion with the MACE-MP-0 foundation model (Grid_preparation/Grid_sampling/mace.py); "element" marks a probe that can
            also be an atom of the CIF (those atoms can be removed before the calculation)

Own MACE models (models/*.model, Grid_preparation/Grid_sampling/custom_models.py) are added as methods "MACE: <name>" for Li+, Na+ and K+.
"""
from Grid_preparation.Grid_sampling import custom_models

#Standard LJ convention: sigma (A) = zero crossing, epsilon/k_B (K)
#TraPPE-UA methane: Martin & Siepmann, J. Phys. Chem. B 1998, 102, 2569
PROBES = {
    "CH4": {
        "label": "CH4 (TraPPE united atom)",
        "sigma": 3.73,
        "epsilon_K": 148.0,
        "mass": 16.04e-3,           #kg/mol (EnGOAT particle mass)
        "charge": 0.0,
        "methods": ["UFF"],
        #Multi-particle correction (Grid_preparation/Multiparticle_correction/multiparticle.py): probe-probe LJ (TraPPE CH4-CH4), no charge, off by default
        "multiparticle": {"enabled": False, "loading": 1, "charge": 0.0, "sigma": 3.73, "epsilon_K": 148.0},
    },
    "Li": {
        "label": "Li+",
        "element": "Li",
        "mass": 6.941e-3,           #kg/mol
        "methods": ["MACE-MP-0 medium", "MACE-MP-0 small"],
        #Multi-particle correction: loading = the Li atoms of the CIF, effective charge 0.5 e (Gustafsson et al. 2024),
        #UFF Li-Li LJ (x1 = 2.451 A -> sigma = x1 / 2^(1/6); D1 = 0.025 kcal/mol = 12.58 K), on by default
        "multiparticle": {"enabled": True, "loading": None, "charge": 0.5, "sigma": 2.451 / 2 ** (1 / 6), "epsilon_K": 12.58},
    },
    "Na": {
        "label": "Na+",
        "element": "Na",
        "mass": 22.990e-3,          #kg/mol
        "methods": ["MACE-MP-0 medium", "MACE-MP-0 small"],
        #Same workflow as Li. UFF Na-Na LJ (x1 = 2.983 A -> sigma = x1 / 2^(1/6); D1 = 0.030 kcal/mol = 15.10 K);
        #effective charge 0.5 e as for Li (the paper fitted it for Li)
        "multiparticle": {"enabled": True, "loading": None, "charge": 0.5, "sigma": 2.983 / 2 ** (1 / 6), "epsilon_K": 15.10},
    },
    "K": {
        "label": "K+",
        "element": "K",
        "mass": 39.098e-3,          #kg/mol
        "methods": ["MACE-MP-0 medium", "MACE-MP-0 small"],
        #Same workflow as Li and Na. UFF K-K LJ (x1 = 3.812 A -> sigma = x1 / 2^(1/6); D1 = 0.035 kcal/mol = 17.61 K);
        #effective charge 0.5 e as for Li (the paper fitted it for Li)
        "multiparticle": {"enabled": True, "loading": None, "charge": 0.5, "sigma": 3.812 / 2 ** (1 / 6), "epsilon_K": 17.61},
    },
    "Custom": {
        "label": "Custom (Lennard-Jones)",
        "custom": True,             #sigma, epsilon_K and mass from the user (these are the defaults: CH4)
        "sigma": 3.73,
        "epsilon_K": 148.0,
        "mass": 16.04e-3,           #kg/mol
        "charge": 0.0,
        "methods": ["UFF"],
        #Multi-particle correction: probe-probe LJ = the probe's own sigma and epsilon, no charge, off by default
        "multiparticle": {"enabled": False, "loading": 1, "charge": 0.0, "sigma": 3.73, "epsilon_K": 148.0},
    },
}

CUSTOM_PARAMETERS = ("sigma", "epsilon_K", "mass")     #what the user gives for a custom probe

METHODS = {
    "UFF": "UFF Lennard-Jones, geometric mixing, 12 A cutoff",
    "MACE-MP-0 medium": "MACE-MP-0 medium, rigid host, periodic supercell (at least 12 A wide), one probe atom per supercell",
    "MACE-MP-0 small": "MACE-MP-0 small (about 3x faster than medium), rigid host, periodic supercell (at least 12 A wide), "
                       "one probe atom per supercell",
}


custom_models.register(PROBES, METHODS)


def is_custom_probe(name):
    return bool(PROBES.get(name, {}).get("custom"))


def probe_definition(name, parameters=None):
    """The probe as used by the calculation: PROBES[name], for a custom probe with the user's sigma (A),
    epsilon_K (K) and mass (kg/mol) from parameters (the sampling parameter "probe_parameters"); its probe-probe
    Lennard-Jones (multi-particle correction) is the same sigma and epsilon"""
    probe = dict(PROBES[name])
    if probe.get("custom") and parameters:
        probe.update({key: float(parameters[key]) for key in CUSTOM_PARAMETERS if parameters.get(key) is not None})
        probe["multiparticle"] = dict(probe["multiparticle"], sigma=probe["sigma"], epsilon_K=probe["epsilon_K"])
    return probe


def is_mace(method):
    """MACE-MP-0 methods are "MACE-MP-0 <model size>" (older sampling parameters: "MACE-MP-0" + "mace_model");
    own models "MACE: <name>" """
    return str(method).startswith("MACE-MP-0") or custom_models.is_custom(method)


def mace_model(method, default="medium"):
    """The model of a MACE method: "small" / "medium", or the path of an own model file"""
    if custom_models.is_custom(method):
        return custom_models.model_path(method)
    parts = str(method).split()
    return parts[1] if len(parts) > 1 else default


def file_tag(method):
    """Method name in file names ("MACE-MP-0 small" -> "MACE-MP-0-small")"""
    return custom_models.file_tag(method).replace(" ", "-")


#Grid defaults per method: spacing of the calculated grid (A) and points inserted by interpolation.
#Both are calculated at 0.2 A directly, without interpolation (the symmetry orbits and the excluded volume keep the
#number of MACE evaluations small).
METHOD_DEFAULTS = {
    "UFF": {"spacing": 0.2, "interpolation": 0},
    "MACE-MP-0": {"spacing": 0.2, "interpolation": 0},
}


def method_defaults(method):
    if is_mace(method):
        return METHOD_DEFAULTS["MACE-MP-0"]
    return METHOD_DEFAULTS.get(method, {"spacing": 0.2, "interpolation": 0})


def method_available(method):
    """(True, "") or (False, reason) for methods with optional dependencies"""
    if is_mace(method):
        from Grid_preparation.Grid_sampling.mace import available
        return available()
    return True, ""


def probe_names():
    return list(PROBES)


def methods_for(probe):
    return list(PROBES[probe]["methods"])
