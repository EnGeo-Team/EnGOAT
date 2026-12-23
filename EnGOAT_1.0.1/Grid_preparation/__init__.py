"""
Grid preparation: the energy grid (cube file) that the FES analysis (FES_analysis/) reads, from one of the inputs.

    Grid_sampling/              CIF file -> single-particle energy grid of a probe (UFF or MACE)
    Multiparticle_correction/   single-particle grid -> free energy grid of one particle among N (grid Monte Carlo)
    Trajectory_histogram/       MD trajectory (.xyz) + CIF -> free energy grid F = -RT ln P (and MD diffusion)

Shared by the three: probes.py (probe definitions), structure.py (CIF reading), grid.py (grid shapes and symmetry),
interpolation.py (spline refinement of a grid).
"""
