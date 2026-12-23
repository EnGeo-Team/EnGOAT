"""
Own MACE models (e.g. fine-tuned): every *.model file in the models folder of EnGOAT becomes a grid sampling method
"MACE: <file name>" for the probes that MACE computes (Li+, Na+, K+), next to MACE-MP-0 small and medium.

    models/LATP-finetuned.model     ->  method "MACE: LATP-finetuned"

The build (packaging/EnGOAT.spec) copies the folder into the installed program, so everyone who installs EnGOAT has
the same models. The files are loaded by mace-torch (MACECalculator), the same way as MACE-MP-0; a fine-tuned model
with several heads uses its own head (Grid_preparation/Grid_sampling/mace.py, choose_head), not the pre-trained one ("pt_head").
"""
import os
import sys
from pathlib import Path

FOLDER = "models"
PREFIX = "MACE: "
EXTENSION = ".model"


def models_folder():
    """The models folder: next to FES_analysis/, gui/, Grid_preparation/ (in the installed program: in its _internal folder)"""
    bundle = getattr(sys, "_MEIPASS", None)
    if bundle is not None:
        return Path(bundle) / FOLDER
    return Path(__file__).resolve().parents[2] / FOLDER                #EnGOAT/Grid_preparation/Grid_sampling/


def model_files():
    """{name: path} of the model files, sorted by name (empty without a models folder)"""
    folder = models_folder()
    if not folder.is_dir():
        return {}
    return {path.stem: path for path in sorted(folder.glob(f"*{EXTENSION}"), key=lambda p: p.stem.lower())}


def method_name(name):
    return f"{PREFIX}{name}"


def is_custom(method):
    return str(method).startswith(PREFIX)


def model_path(method):
    """Path of the model file of a method "MACE: <name>" (ValueError if the file is not there)"""
    name = str(method)[len(PREFIX):]
    path = model_files().get(name)
    if path is None:
        raise ValueError(f"MACE model {name!r} not found: there is no {name}{EXTENSION} in {models_folder()}.")
    return str(path)


def file_tag(method):
    """Method name usable in file names: "MACE: LATP finetuned" -> "MACE-LATP-finetuned" """
    tag = str(method).replace(PREFIX, "MACE-") if is_custom(method) else str(method)
    return "".join(c if c.isalnum() or c in "-_." else "-" for c in tag)


def register(probes, methods):
    """Adds the methods of the model files to the probes that MACE computes (probes with MACE-MP-0 methods) and their
    descriptions to methods"""
    for name, path in model_files().items():
        method = method_name(name)
        methods[method] = f"Own MACE model {path.name}, rigid host, periodic supercell (at least 12 A wide), one probe atom per supercell"
        for probe in probes.values():
            if any(str(m).startswith("MACE-MP-0") for m in probe["methods"]) and method not in probe["methods"]:
                probe["methods"].append(method)
