"""
Color palettes (Color MEP, Color basins by type).

    PALETTES    name -> (label, colors): a list of RGB colors (repeated if more are needed), or the name of a
                matplotlib colormap (sampled evenly)
"""
TAB10 = [(0.122, 0.467, 0.706), (1.000, 0.498, 0.055), (0.173, 0.627, 0.173), (0.839, 0.153, 0.157),
         (0.580, 0.404, 0.741), (0.549, 0.337, 0.294), (0.890, 0.467, 0.761), (0.498, 0.498, 0.498),
         (0.737, 0.741, 0.133), (0.090, 0.745, 0.812)]

OKABE_ITO = [(0.902, 0.624, 0.000), (0.337, 0.706, 0.914), (0.000, 0.620, 0.451), (0.941, 0.894, 0.259),
             (0.000, 0.447, 0.698), (0.835, 0.369, 0.000), (0.800, 0.475, 0.655), (0.600, 0.600, 0.600)]

PALETTES = {
    "tab10": ("Standard (tab10)", TAB10),
    "colorblind": ("Colorblind (Okabe-Ito)", OKABE_ITO),
    "tab20": ("Many colors (tab20)", "tab20"),
    "Set2": ("Soft (Set2)", "Set2"),
    "Dark2": ("Dark (Dark2)", "Dark2"),
    "viridis": ("Sequential (viridis)", "viridis"),
}


def palette_colors(name, n):
    """n colors of a palette (RGB tuples)"""
    colors = PALETTES[name][1]
    if isinstance(colors, str):
        from matplotlib import colormaps
        colormap = colormaps[colors]
        if getattr(colormap, "N", 256) < 256:                  #a qualitative colormap: its own colors in order
            listed = [tuple(float(c) for c in colormap(i)[:3]) for i in range(colormap.N)]
            return [listed[i % len(listed)] for i in range(n)]
        return [tuple(float(c) for c in colormap(0.9 * i / max(n - 1, 1))[:3]) for i in range(n)]
    return [colors[i % len(colors)] for i in range(n)]
