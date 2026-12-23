"""
Installs the Python packages of EnGOAT (requirements.txt; the optional MACE packages: requirements-mace.txt):

    python install.py              required packages; asks before the optional MACE packages (about 2 GB)
    python install.py --mace       also the optional packages, without asking
    python install.py --no-mace    only the required packages

With the MACE packages, the MACE-MP-0 model weights are downloaded as well (once; Grid_preparation/Grid_sampling/mace.py),
so that the first MACE calculation needs no internet and a download problem shows up here, with what to do about it.
"""
import importlib
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REQUIRED_FILE = os.path.join(HERE, "requirements.txt")          # the same lists as the installer build (packaging/)
OPTIONAL_FILE = os.path.join(HERE, "requirements-mace.txt")
IMPORT_NAMES = {"pillow": "PIL", "mace-torch": "mace"}         # pip package name -> import name (if different)


def read_requirements(path):
    """Package names of a requirements file (comments and empty lines left out)"""
    with open(path, encoding="utf-8") as f:
        lines = [line.split("#", 1)[0].strip() for line in f]
    return [line for line in lines if line and not line.startswith("-")]


def missing_packages(packages):
    missing = []
    for package_name in packages:
        try:
            importlib.import_module(IMPORT_NAMES.get(package_name, package_name))
            print(f"{package_name} is already installed.")
        except ImportError:
            missing.append(package_name)
    return missing


def install_if_missing():
    for package_name in missing_packages(read_requirements(REQUIRED_FILE)):
        print(f"{package_name} is missing. Installing...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", package_name])
        print(f"{package_name} installed successfully.")


def ask_optional(missing):
    """Ask before installing the optional packages (large download). --mace / --no-mace answer without asking;
    without a terminal to ask (e.g. a script), they are not installed."""
    if "--mace" in sys.argv:
        return True
    if "--no-mace" in sys.argv:
        return False
    if not sys.stdin.isatty():
        print("Optional packages not installed (no terminal to ask; run with --mace to install them).")
        return False
    print(f"\nOptional: {', '.join(missing)} for MACE grid sampling (Li+, Na+ and K+ probes), about 2 GB.")
    print("EnGOAT works without them; only the MACE methods of the grid sampling are then unavailable.")
    while True:
        answer = input("Install them now? [y/n]: ").strip().lower()
        if answer in ("y", "yes"):
            return True
        if answer in ("n", "no"):
            return False
        print("Please answer y or n.")


def install_optional():
    """Install the optional packages (after asking); True if MACE can be used afterwards"""
    missing = missing_packages(read_requirements(OPTIONAL_FILE))
    if not missing:
        return True
    if not ask_optional(missing):
        print("Skipped the optional packages. Run python install.py again (or with --mace) to install them later.")
        return False
    failed = []
    for package_name in missing:
        print(f"Installing {package_name} (optional, for MACE grid sampling)...")
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", package_name])
            print(f"{package_name} installed successfully.")
        except subprocess.CalledProcessError:
            failed.append(package_name)
            print(f"Could not install {package_name}. EnGOAT works without it, but not MACE grid sampling.")
    return not ({"torch", "mace-torch"} & set(failed))


def download_mace_models():
    """Download the MACE-MP-0 weights (in a new Python process, which sees the packages just installed)"""
    print("\nMACE-MP-0 model weights:")
    if subprocess.call([sys.executable, "-m", "Grid_preparation.Grid_sampling.mace"], cwd=HERE) != 0:
        print("\nEnGOAT is installed, but the MACE weights are not downloaded yet (see above). EnGOAT tries again at "
              "the first MACE calculation; python install.py --mace also retries.")


if __name__ == "__main__":
    install_if_missing()
    print("\nAll required packages are installed.")
    if install_optional():
        download_mace_models()
