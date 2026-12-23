"""
Common look of the EnGOAT plots (MEP energy diagram, merge tree): light axes, a faint energy grid, dark grey text.
"""
import matplotlib.patheffects as patheffects

TEXT = "#262626"
MUTED = "#6b6b6b"
AXIS = "#8c8c8c"
GRID = "#d9d9d9"
LEVEL = "#c0392b"            #the energy level shown in the 3D view

# A dark outline around colored lines and labels, so that light colors stay visible on white
OUTLINE = [patheffects.Stroke(linewidth=5.5, foreground="#4d4d4d"), patheffects.Normal()]
OUTLINE_THIN = [patheffects.Stroke(linewidth=3.2, foreground="#4d4d4d"), patheffects.Normal()]
HALO = [patheffects.withStroke(linewidth=2.5, foreground="white")]


def clean_axes(ax, grid_axis="y"):
    """Top and right spines off, grey axes, a faint dashed grid behind the data"""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=MUTED, labelcolor=TEXT, labelsize=9, length=3)
    ax.yaxis.label.set_color(TEXT)
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_size(10.5)
    ax.xaxis.label.set_size(10.5)
    ax.title.set_color(TEXT)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, linestyle="--", linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)
    return ax
