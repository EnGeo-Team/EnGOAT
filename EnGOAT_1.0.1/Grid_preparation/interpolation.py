"""
Refining a periodic energy grid by spline interpolation ("Interpolation" in the CIF dialog).

N new points are inserted between neighbouring grid points along a, b and c: the grid shape becomes
(N + 1) x the calculated shape and the spacing 1 / (N + 1) of it. The calculated points keep their energies.

    spline      periodic tricubic B-spline through the calculated points (scipy.ndimage, mode "grid-wrap")
    walls       energies are capped at E_min + CAP before the spline (points inside atoms are 1e5 kJ/mol or more),
                so the steep walls do not dominate the spline
    no ringing  a cubic spline overshoots next to steep walls and would create minima that are not in the data.
                Every new point is therefore limited to the range of the calculated points around it: the 8
                corners of its grid cell, or, for a point on a plane or line of calculated points, the 4 or 2
                points of that face or edge (so the limit is the same for a point and its mirror image, and the
                symmetry of the calculated grid is kept): the interpolation never goes below or above its
                neighbours.
"""
import numpy as np

CAP = 1000.0            #kJ/mol above the minimum (the same range as the breakthrough search of the dynamic cutoff)


def interpolate(energies, n):
    """Grid with n points inserted between neighbouring points (periodic). Returns the new energy array."""
    from scipy import ndimage

    n = int(n)
    E = np.asarray(energies, dtype=float)
    if n < 1:
        return E.copy()
    factor = n + 1
    shape = np.array(E.shape)
    E_min = float(E.min())
    capped = np.minimum(E, E_min + CAP)

    coefficients = ndimage.spline_filter(capped, order=3, mode="grid-wrap")
    new_shape = shape * factor
    axes = [np.arange(m) / factor for m in new_shape]                   #positions in calculated-grid index units

    # Range of the 8 calculated corners of each new point's cell (periodic)
    # (a coordinate on a calculated plane uses that plane only: [k, k], not [k, k + 1], which would make the
    # limit differ between a point and its mirror image)
    lower = [np.floor(a).astype(int) % s for a, s in zip(axes, shape)]
    upper = [np.where(np.arange(len(a)) % factor == 0, l, (l + 1) % s) for a, l, s in zip(axes, lower, shape)]
    corner_min = np.full(tuple(new_shape), np.inf)
    corner_max = np.full(tuple(new_shape), -np.inf)
    for ia in (lower[0], upper[0]):
        for ib in (lower[1], upper[1]):
            for ic in (lower[2], upper[2]):
                corner = capped[np.ix_(ia, ib, ic)]
                np.minimum(corner_min, corner, out=corner_min)
                np.maximum(corner_max, corner, out=corner_max)

    result = np.empty(tuple(new_shape))
    a_axis, b_axis, c_axis = axes
    for i, a in enumerate(a_axis):                                      #one plane at a time (memory)
        B, C = np.meshgrid(b_axis, c_axis, indexing="ij")
        coordinates = np.stack([np.full(B.shape, a), B, C])
        result[i] = ndimage.map_coordinates(coefficients, coordinates, order=3, mode="grid-wrap", prefilter=False)

    result = np.clip(result, corner_min, corner_max)
    result[::factor, ::factor, ::factor] = E                            #calculated points exactly (also above the cap)
    return result
