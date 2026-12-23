"""The one dot-and-whisker figure the manuscript uses, and the style behind it."""

import os
import subprocess
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator

# The manuscript is typeset in Latin Modern.
MANUSCRIPT_FONT = "Latin Modern Roman"
MANUSCRIPT_FONT_FACES = "lmroman7-*.otf"


def _latin_modern_dir() -> Path | None:
    """Where TeX keeps the Latin Modern OpenType faces, or None if not installed."""
    override = os.environ.get("MANUSCRIPT_FONT_DIR")
    if override:
        return Path(override)
    try:
        found = subprocess.run(["kpsewhich", "lmroman10-regular.otf"],
                               capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    path = found.stdout.strip()
    return Path(path).parent if path else None


def use_manuscript_font() -> bool:
    """Draw every figure in the manuscript's font. False when TeX is not around."""
    directory = _latin_modern_dir()
    faces = sorted(directory.glob(MANUSCRIPT_FONT_FACES)) if directory else []
    if not faces:
        print(f"Note: {MANUSCRIPT_FONT} not found (no TeX installation?) — figures "
              f"fall back to the matplotlib default font")
        return False
    for face in faces:
        font_manager.fontManager.addfont(str(face))
    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.serif"] = [MANUSCRIPT_FONT] + plt.rcParams["font.serif"]
    # Computer Modern math, the companion Latin Modern was drawn against.
    plt.rcParams["mathtext.fontset"] = "cm"
    return True


use_manuscript_font()


# Journals publish figure requirements — size, resolution, fonts, CMYK — but no color palette.
OKABE_ITO = [
    "#0072B2",  # blue
    "#D55E00",  # vermillion
    "#009E73",  # bluish green
    "#CC79A7",  # reddish purple
    "#E69F00",  # orange
    "#56B4E9",  # sky blue
    "#F0E442",  # yellow
    "#000000",  # black
]
# Spelled-out domain names for the row labels.
DOMAIN_NAMES = {
    "N": "Neuroticism",
    "E": "Extraversion",
    "O": "Openness",
    "A": "Agreeableness",
    "C": "Conscientiousness",
}

NEUTRAL_COLOR = "#7f7f7f"  # a row that is a summary rather than a trait
TEXT_COLOR = "#1a1a1a"     # every piece of text, never a trait color

# A diverging scale for the one figure that needs a color *scale* rather than a color per
# category.
DIVERGING = LinearSegmentedColormap.from_list(
    "okabe_ito_diverging", ["#0072B2", "#8FC4E3", "#FFFFFF", "#EFB48A", "#D55E00"],
)

# Sizes are deliberately tight: these figures go into a two-column layout,
# where every line of height is a line of text the article loses.
ROW_HEIGHT = 0.145      # inches of figure height per row
PANEL_WIDTH = 1.70      # inches per panel, labels excluded
LABEL_WIDTH = 1.10      # inches reserved for the row labels on the left
VALUE_WIDTH = 0.34      # inches reserved for the value column right of a panel
AXIS_BAND = 0.42        # inches for the x axis, its ticks and its label
MIN_HEIGHT = 1.05       # inches, so a three-row figure is not a sliver
GROUP_GAP = 0.55        # blank space between groups, in row units
ROW_MARGIN = 0.55       # white above the first and below the last row, in row units
DODGE_SPAN = 0.56       # row units the series of one row are spread over
MARKER_SIZE = 15        # scatter point area
TICK_FONTSIZE = 7.0
AXIS_FONTSIZE = 7.5
# Emphasis for the rows whose label is bold. A heavier point and interval, so the
# row that matters is visible before the reader has read a single label.
EMPHASIS_LINEWIDTH = 2.0
EMPHASIS_MARKER_SCALE = 2.0
# Marker per series, cycled. Redundant with color, and the cue that survives
# grayscale printing.
SERIES_MARKERS = ["o", "s", "^", "D", "v", "P"]
# The exact number right of each panel.
SHOW_VALUE_LABELS = True


def trait_colors(n: int) -> list:
    """A stable color per trait, working for both 5 domains and 6 facets."""
    return [OKABE_ITO[i % len(OKABE_ITO)] for i in range(n)]


def fmt_value(value: float, decimals: int = 2, signed: bool = False) -> str:
    """Fixed decimals, without the '-0.00' that a tiny negative rounds to."""
    text = f"{value:{'+' if signed else ''}.{decimals}f}"
    if float(text) == 0.0:
        # A value that rounds to zero gets no sign: '+0.00' and '-0.00' both
        # claim a direction the number does not have.
        return f"{0.0:.{decimals}f}"
    # True minus sign (U+2212), as on the axes; a hyphen-minus is too short.
    return text.replace("-", "\u2212")


def row_positions(groups: list) -> np.ndarray:
    """One y position per row, with GROUP_GAP inserted wherever the group changes."""
    ys, y = [], 0.0
    for i, group in enumerate(groups):
        if i and group != groups[i - 1]:
            y += GROUP_GAP
        ys.append(y)
        y += 1.0
    return np.asarray(ys, dtype=np.float64)


def row_geometry(rows: list[tuple], stacked: int = 1) -> tuple:
    """(ys, line widths, marker sizes, row height in inches) for a stack of rows."""
    ys = row_positions([r[3] for r in rows])
    line_widths = [EMPHASIS_LINEWIDTH if r[2] else 1.0 for r in rows]
    marker_sizes = [MARKER_SIZE * (EMPHASIS_MARKER_SCALE if r[2] else 1.0) for r in rows]
    row_height = ROW_HEIGHT
    if SHOW_VALUE_LABELS and stacked > 1:
        line_in = TICK_FONTSIZE / 72.0 * 1.2
        row_height = max(row_height, line_in * (stacked - 1) / DODGE_SPAN)
    return ys, line_widths, marker_sizes, row_height


def stack_height(ys: np.ndarray, row_height: float) -> float:
    """Figure height in inches for one stack of rows plus its x axis."""
    return max(MIN_HEIGHT, row_height * (float(ys[-1]) + 1.0) + AXIS_BAND)


def panel_limits(reach: list[float], fixed_max: float | None, tag: str) -> tuple[float, float]:
    """(left, right) for one panel, zero always inside."""
    lo, hi = min(reach), max(reach)
    if fixed_max is None:
        pad = 0.06 * max(hi - lo, 1e-6)
        return min(0.0, lo) - pad, max(0.0, hi) + pad
    top = fixed_max
    if hi > top:
        top = hi * 1.06
        print(f"Note: a point or interval reaches {hi:.3f}, above the fixed ceiling "
              f"{fixed_max} — axis raised to {top:.3f} for [{tag}], not comparable "
              f"to other runs")
    return min(0.0, lo) - 0.02 * (top - min(0.0, lo)), top


def make_series(label: str, index: int = 0) -> dict:
    """An empty series entry; the caller fills values/lo/hi per panel key."""
    return {"label": label, "marker": SERIES_MARKERS[index % len(SERIES_MARKERS)],
            "values": {}, "lo": {}, "hi": {}}


def set_row_axis(ax, rows: list[tuple], ys: np.ndarray, labels: bool = True):
    """The shared y axis: one tick per row, first row on top, bold where marked."""
    ax.set_ylim(float(ys[-1]) + ROW_MARGIN, -ROW_MARGIN)
    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in rows] if labels else [])
    if labels:
        for tick, row in zip(ax.get_yticklabels(), rows):
            if row[2]:
                tick.set_fontweight("bold")
    ax.tick_params(axis="both", labelsize=TICK_FONTSIZE, length=0)


def draw_rows_panel(ax, rows: list[tuple], ys: np.ndarray, series: list[dict], key: str,
                    axis_label: str, *, line_widths, marker_sizes, fixed_max=None,
                    tag: str = "", decimals: int = 2, signed: bool = False) -> dict:
    """One dot-and-whisker panel on an existing axis; returns its legend handles."""
    ax.set_axisbelow(True)
    ax.grid(axis="x", alpha=0.25, linewidth=0.5)

    n_series = len(series)
    # Spread the series inside their row, leaving the row's own band clear.
    offsets = (np.linspace(-DODGE_SPAN / 2, DODGE_SPAN / 2, n_series)
               if n_series > 1 else np.zeros(1))

    reach = []
    for s in series:
        for arr in (s["values"][key], s["lo"][key], s["hi"][key]):
            finite = arr[np.isfinite(arr)]
            if finite.size:
                reach += [float(finite.min()), float(finite.max())]
    left, right = panel_limits(reach or [0.0], fixed_max, tag)

    handles: dict[str, object] = {}
    for si, s in enumerate(series):
        y = ys + offsets[si]
        colors = ([r[1] for r in rows] if n_series == 1
                  else [OKABE_ITO[si % len(OKABE_ITO)]] * len(rows))
        ax.hlines(y, s["lo"][key], s["hi"][key], color=colors, linewidth=line_widths,
                  zorder=2)
        handle = ax.scatter(s["values"][key], y, s=marker_sizes, color=colors, zorder=3,
                            marker=s["marker"], edgecolor="white", linewidth=0.4)
        if n_series > 1:
            handles.setdefault(s["label"], handle)
        if SHOW_VALUE_LABELS:
            # One column right of the panel rather than a label trailing each whisker: the numbers
            # line up under each other and stay readable where two rows sit close together.
            for row, yi, v in zip(rows, y, s["values"][key]):
                if np.isfinite(v):
                    ax.annotate(fmt_value(v, decimals, signed), xy=(1.02, yi),
                                xycoords=("axes fraction", "data"),
                                va="center", ha="left", color=TEXT_COLOR,
                                fontweight="bold" if row[2] else "normal",
                                fontsize=TICK_FONTSIZE, annotation_clip=False)

    # Zero is the reference every point is read against, so it is a line and not
    # just a tick.
    ax.axvline(0, color="black", linewidth=0.8, zorder=1)
    ax.set_xlim(left, right)
    if fixed_max is None:
        # An auto-scaled panel picks steps like 0.025 and prints every tick to
        # three decimals. Fewer ticks, two decimals, same information.
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.set_xlabel(axis_label, fontsize=AXIS_FONTSIZE, labelpad=2)
    ax.tick_params(axis="both", labelsize=TICK_FONTSIZE, length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)

    draw_row_guides(ax, rows, ys)
    return handles


def draw_row_guides(ax, rows: list[tuple], ys: np.ndarray):
    """A faint line along each row, and a separator wherever the group changes."""
    for y in ys:
        ax.axhline(y, color="0.93", linewidth=0.5, zorder=0)
    for i in range(1, len(rows)):
        if rows[i][3] != rows[i - 1][3]:
            ax.axhline((ys[i] + ys[i - 1]) / 2, color="0.75", linewidth=0.5, zorder=0)


def place_legend(fig, handles: dict, title: str | None = None):
    """Series names, outside the panels — inside, they land on their own points."""
    if handles:
        fig.legend(list(handles.values()), list(handles), loc="upper left",
                   bbox_to_anchor=(1.0, 0.98), fontsize=TICK_FONTSIZE, frameon=False,
                   handletextpad=0.3, borderaxespad=0.0, labelspacing=0.3,
                   title=title, title_fontsize=TICK_FONTSIZE, alignment="left")


def draw_overview(rows: list[tuple], series, panels: list[tuple], out_path: Path,
                  tag: str, fixed_max: dict | None = None, decimals: int = 2,
                  signed: bool = False, legend_title: str | None = None):
    """Dot-and-whisker figure: one row per thing, one panel per quantity."""
    keys = [k for k, _ in panels]
    per_key = series if isinstance(series, dict) else {k: series for k in keys}
    fixed_max = fixed_max or {}

    ys, line_widths, marker_sizes, row_height = row_geometry(
        rows, max(len(per_key[k]) for k in keys)
    )
    per_panel = PANEL_WIDTH + (VALUE_WIDTH if SHOW_VALUE_LABELS else 0.0)
    fig, axes = plt.subplots(
        1, len(panels), sharey=True, squeeze=False,
        figsize=(LABEL_WIDTH + per_panel * len(panels), stack_height(ys, row_height)),
    )

    handles: dict[str, object] = {}
    for col, (key, axis_label) in enumerate(panels):
        handles |= draw_rows_panel(
            axes[0][col], rows, ys, per_key[key], key, axis_label,
            line_widths=line_widths, marker_sizes=marker_sizes,
            fixed_max=fixed_max.get(key), tag=tag, decimals=decimals, signed=signed,
        )
    set_row_axis(axes[0][0], rows, ys)

    fig.tight_layout(pad=0.2, w_pad=0.4)
    place_legend(fig, handles, legend_title)
    save(fig, out_path)


def save(fig, out_path: Path):
    """Write a figure the way every figure in the paper is written."""
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"Saved {out_path}")
