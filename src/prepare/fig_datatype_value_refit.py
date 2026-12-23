"""Value of each data type with one type removed (figure `fig_datatype_value`), with the intervals of the refitted bootstrap."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from figure_style import (AXIS_BAND, AXIS_FONTSIZE, DIVERGING, LABEL_WIDTH,
                          NEUTRAL_COLOR, PANEL_WIDTH, TEXT_COLOR, TICK_FONTSIZE,
                          VALUE_WIDTH, draw_rows_panel, fmt_value, make_series,
                          row_geometry, save, set_row_axis, stack_height)

ROOT = Path(__file__).resolve().parents[2]
IN_FILE = (ROOT / "results" / "typealone_stage2_20261124" / "review_checks_20261125"
           / "amendment36_38" / "amendment36.json")
OUT_FILE = ROOT / "manuscript" / "figures" / "fig_datatype_value.png"

DOMAINS = ["N", "E", "O", "A", "C"]
# The values the figure showed before (fits held fixed); the points must not move.
PRINTED = {"comment": 0.053, "search": 0.039, "purchase": 0.019, "like": 0.011,
           "watch": -0.001}
# The 25 losses by type and domain as the figure printed them (rows in the order of PRINTED,
# columns N E O A C).
PRINTED_GRID = [[0.08, 0.06, 0.11, 0.01, 0.00],
                [0.06, 0.02, 0.03, 0.00, 0.08],
                [0.00, 0.06, 0.06, -0.02, -0.01],
                [0.01, 0.02, 0.01, -0.02, 0.04],
                [-0.01, 0.00, 0.03, -0.06, 0.03]]


def main():
    a = json.loads(IN_FILE.read_text())
    assert a["amendment"] == 36 and a["checks"]["n"] == 313
    assert a["reproduction"]["within_0.001"]
    u = a["unadjusted"]
    types = sorted(PRINTED, key=lambda t: -u["differences_mean"][t]["recentred"][0])
    assert types == list(PRINTED), types
    point = np.array([u["differences_mean"][t]["recentred"][0] for t in types])
    lo = np.array([u["differences_mean"][t]["recentred"][1] for t in types])
    hi = np.array([u["differences_mean"][t]["recentred"][2] for t in types])
    assert np.all(np.abs(point - np.array([PRINTED[t] for t in types])) < 5e-4)
    assert np.all(lo < 0) and np.all(hi > 0)  # no interval excludes zero (Amendment 36)
    grid = np.array([[u["differences_type_domain"][t][k]["recentred"][0] for k in DOMAINS]
                     for t in types])
    assert np.all(np.abs(grid.mean(axis=1) - point) < 5e-4)
    labels = np.array(PRINTED_GRID)
    assert np.all(np.abs(grid - labels) <= 0.005 + 1e-9)

    rows = [(name, NEUTRAL_COLOR, True, 0) for name in types]
    ys, line_widths, marker_sizes, row_height = row_geometry(rows)
    series = make_series("loo")
    series["values"]["d"], series["lo"]["d"], series["hi"]["d"] = point, lo, hi

    height = max(stack_height(ys, row_height), 0.34 * len(rows) + AXIS_BAND)
    width = LABEL_WIDTH + PANEL_WIDTH + VALUE_WIDTH + 0.42 * len(DOMAINS) + 0.55
    fig, (ax_dot, ax_map) = plt.subplots(
        1, 2, figsize=(width, height), sharey=True,
        gridspec_kw={"width_ratios": [1.0, 0.95]},
    )
    draw_rows_panel(ax_dot, rows, ys, [series], "d", "Δ Pearson r",
                    line_widths=line_widths, marker_sizes=marker_sizes,
                    tag="balanced10", decimals=3, signed=True)
    set_row_axis(ax_dot, rows, ys)

    limit = float(np.nanmax(np.abs(grid))) or 1.0
    image = ax_map.imshow(grid, cmap=DIVERGING, vmin=-limit, vmax=limit, aspect="auto",
                          extent=(-0.5, len(DOMAINS) - 0.5,
                                  float(ys[-1]) + 0.5, float(ys[0]) - 0.5))
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            ax_map.text(j, ys[i], fmt_value(labels[i, j], 2, True), ha="center",
                        va="center", fontsize=TICK_FONTSIZE, color=TEXT_COLOR)
    ax_map.set_xticks(range(len(DOMAINS)), DOMAINS)
    ax_map.set_xlabel("Δ Pearson r per trait", fontsize=AXIS_FONTSIZE, labelpad=2)
    ax_map.tick_params(axis="both", labelsize=TICK_FONTSIZE, length=0)
    for side in ("top", "right", "left", "bottom"):
        ax_map.spines[side].set_visible(False)
    bar = fig.colorbar(image, ax=ax_map, fraction=0.055, pad=0.03)
    bar.outline.set_visible(False)
    bar.ax.tick_params(labelsize=TICK_FONTSIZE - 0.5, length=2, width=0.5)

    fig.tight_layout(pad=0.2, w_pad=0.4)
    save(fig, OUT_FILE)
    print("refit intervals:", {t: (round(float(l), 3), round(float(h), 3))
                               for t, l, h in zip(types, lo, hi)})


if __name__ == "__main__":
    main()
