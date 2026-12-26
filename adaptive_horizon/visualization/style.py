"""Shared matplotlib style for the thesis figures."""

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

TEXT_WIDTH = 6.3

VIOLET, GREEN, RED = "#6a4ce2", "#008a17", "#e34948"
LIGHT_VIOLET, SKY, OCHRE = "#b0a2f0", "#1f8fbf", "#c9961f"
METHOD_COLORS = {
    "lm": VIOLET,
    "lmr": LIGHT_VIOLET,
    "ls": RED,
    "vs": SKY,
    "wl": OCHRE,
    "et": GREEN,
}
NEUTRAL, INK, INK_2, MUTED, GRID = "#f0efec", "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
SPINE = "#c3c2b7"

VIOLET_RAMP = LinearSegmentedColormap.from_list(
    "violet", ["#ece8fc", VIOLET, "#24145f"]
)
RED_RAMP = LinearSegmentedColormap.from_list("red", ["#f8d4d2", RED, "#6e1514"])
BLUE_RAMP = LinearSegmentedColormap.from_list("blue", ["#e3f1f8", SKY, "#0e4662"])
HORIZON_RAMP = LinearSegmentedColormap.from_list(
    "horizon", ["#8fd19a", SKY, VIOLET, "#2b1a73"]
)


def apply_rc():
    plt.rcParams.update({"font.family": "serif", "pdf.fonttype": 42})


def style_axes(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(SPINE)
    ax.tick_params(colors=INK_2, labelsize=7)
    ax.grid(True, color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)


def style_axes_3d(ax):
    """3D counterpart of `style_axes`: transparent panes, light grid."""
    for name, set_label in (
        ("x", ax.set_xlabel),
        ("y", ax.set_ylabel),
        ("z", ax.set_zlabel),
    ):
        set_label(f"${name}$", fontsize=7, labelpad=-10, color=INK_2)
    ax.tick_params(labelsize=5, pad=-3, colors=MUTED)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color((1, 1, 1, 0))
        # The 3D grid style is read from rcParams when the axes are created and
        # has no public setter (matplotlib 3.11), so it is set on _axinfo.
        # noinspection PyProtectedMember
        axis._axinfo["grid"]["color"] = GRID
        # noinspection PyProtectedMember
        axis._axinfo["grid"]["linewidth"] = 0.4
