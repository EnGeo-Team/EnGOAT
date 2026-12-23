import matplotlib.pyplot as plt

from gui import units                   #energies in the display unit (Energy > Energy unit)

import logging

logger = logging.getLogger("EnGOAT.gui")         #messages for debugging (python EnGOAT.py --debug)


def plot_energy_histogram(histogram, title=None, color="steelblue"):

    if not histogram:
        logger.debug("No histogram data found.")
        return

    energies = [units.energy(energy) for energy in histogram.keys()]
    volumes = list(histogram.values())

    if len(energies) == 1:
        width = 1.0
    else:
        width = min(b - a for a, b in zip(energies, energies[1:]))

    energies = [energy - width for energy in energies]

    fig, ax = plt.subplots(figsize=(7, 4))

    ax.bar(
        energies,
        volumes,
        width=width,
        align="edge",
        color=color,
        edgecolor="black",
        linewidth=0.7,
        alpha=0.85,
    )

    ax.set_xlabel(f"Energy [{units.label()}]")
    ax.set_ylabel(r"Volume [$\AA^3$]")

    if title is not None:
        ax.set_title(title)

    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.show(block=False)