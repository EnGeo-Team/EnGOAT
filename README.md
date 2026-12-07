# EnGOAT

<p align="center">
  <img src="EnGOAT_1.0/gui/resources/logo.png" width="250" alt="EnGOAT logo">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/license-MIT-green" alt="License: MIT">
  <img src="https://img.shields.io/badge/python-3.10%2B-blue" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/version-1.0-lightgrey" alt="Version 1.0">
</p>

**EnGOAT** (Energy GeOmetry Analysis Toolkit) analyzes the (free) energy landscapes of mobile species in crystalline
solids, such as ions in solid electrolytes or molecules in porous materials. Starting from a CIF file, an MD
trajectory or an existing energy grid, it finds the binding sites and the transition states between them, the
diffusion pathways and their barriers, the geometry of the accessible space, and the self-diffusion coefficients.
The analysis is based on a modified version of the TuTraSt algorithm, and all results can be explored in an
interactive 3D application.

---

## Features

- **Energy grids from a CIF file**: the energy of a probe (Li⁺, Na⁺, CH₄ or a custom Lennard-Jones probe) on a grid
  in the unit cell, computed with UFF or with MACE machine-learned potentials (MACE-MP-0 or your own fine-tuned
  models). Excluded volume and symmetry reduce the calculation to a small fraction of the grid points.
- **Multi-particle correction**: a grid Monte Carlo simulation of the interacting particles converts the
  single-particle grid into the free energy grid at a given loading (Coulomb repulsion of ions, crowding of
  molecules).
- **Free energy grids from MD trajectories**: the probability density of the mobile atoms of an MD trajectory,
  with the MD self-diffusion coefficients.
- **Cube files from any source** (e.g. DFT), with optional symmetrization.
- **TuTraSt analysis**: partition of the energy landscape into basins (sites) and transition states, tunnel systems
  (percolating networks) and isolated groups, with breakthrough energies and dimensionality.
- **Geometry**: accessible and total volumes and surface areas (voxel and smoothed), energy–volume histograms and
  Boltzmann-weighted volumes of every site.
- **Graph analysis**: minimum energy pathways and their barriers along any lattice direction, and merge trees of
  the sites.
- **Kinetic Monte Carlo**: self-diffusion coefficients along the crystallographic and Cartesian directions at any
  temperature, MSD curves and Arrhenius activation energies.
- **Interactive application**: 3D views of the structure, isosurfaces, basins, transition states and pathways
  (volumetric, smooth and graph views), basin types by symmetry, the flooding level by level, plots and exports.
  Every step can also be run from the command line or from Python.

## Installation

### Windows installer

On Windows, the easiest way is the installer: download `EnGOAT-1.0.0-setup.exe` from the
[latest release](../../releases/latest) and run it. It needs no Python installation: it includes everything EnGOAT
needs, including MACE and the MACE-MP-0 model weights, so that all methods work offline. After the installation, EnGOAT is started
from the Start menu.

### From source (Windows, Linux, macOS)

EnGOAT requires Python 3.10 or newer (64-bit). Download or clone the repository, then install the Python packages:

```bash
cd EnGOAT_1.0
python install.py              # required packages; asks before the optional MACE packages
python install.py --mace       # also the optional MACE packages (torch, mace-torch; about 2 GB)
python install.py --no-mace    # only the required packages
```

`pip install -r requirements.txt` (and `requirements-mace.txt` for MACE) works as well. Without the MACE packages,
everything except the MACE grid sampling is available. Your own MACE models (`*.model`) can be placed in
`EnGOAT_1.0/models/`, where they appear as additional methods.

## Getting started

Start the application (from the Start menu with the installer, or from source):

```bash
python EnGOAT_1.0/EnGOAT.py
```

and choose **File > New calculation** to start from a CIF file, an MD trajectory or a cube file, or
**File > Open results** to open earlier results.

With a source installation, the same workflow also runs without the application, e.g. on a cluster, from an
`input.json` file:

```bash
python EnGOAT_1.0/RunFromClient/run_engoat.py input.json
```

The individual steps (`run_sampling.py`, `run_multiparticle.py`, `run_trajectory.py`, `run_tutrast.py`,
`run_kmc.py`) can also be run one at a time. All input parameters, output files and scripts are described in the
manual.

## Documentation

The **EnGOAT manual** (`EnGOAT_Manual/`) covers the installation, the input files and all parameters, the
application window by window, the command line and Python use, and the output files. Its appendices explain the
theory behind every step of the workflow, illustrated with methane in the zeolite LTA, and contain a hands-on
tutorial on Li⁺ diffusion in the solid electrolyte LLZO.

The `Examples/` folder contains structures to try EnGOAT on.

## Repository structure

```
./
├── EnGOAT_1.0/              # the EnGOAT software
│   ├── EnGOAT.py            #   starts the application
│   ├── install.py           #   installs the required Python packages
│   ├── Grid_preparation/    #   grid sampling, multi-particle correction, MD trajectories
│   ├── FES_analysis/        #   TuTraSt, geometry, graph analysis, kMC
│   ├── gui/                 #   the application
│   ├── RunFromClient/       #   command-line scripts
│   └── models/              #   custom MACE models
├── Examples/                # example structures
├── EnGOAT_Manual/           # the EnGOAT manual
├── README.md                # this file
└── LICENSE
```

## Citation

If you use EnGOAT, please cite:

```bibtex
@article{turk2026engoat,
  title={EnGOAT: An Energy--Geometry Analysis Toolkit for Free-Energy Surfaces of Mobile Species in Crystalline Materials},
  author={Turk, Matevž and Barthel, Senja and Mace, Amber},
  year={2026}
}
```

If you compute energy grids with MACE, please also cite the MACE model you use (e.g. MACE-MP-0).

## License

EnGOAT is licensed under the MIT License; see [LICENSE](LICENSE).

## Author

Matevž Turk, Department of Chemistry – Ångström Laboratory, Structural Chemistry, Uppsala University

Contact: matevz.turk@kemi.uu.se
