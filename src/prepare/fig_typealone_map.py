"""Type-alone map: which domain counts from which data type (figure `fig_typealone_map`)."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import figure_style  # noqa: F401  registers Latin Modern on import
from figure_style import (AXIS_FONTSIZE, DOMAIN_NAMES, NEUTRAL_COLOR, TEXT_COLOR,
                          TICK_FONTSIZE, fmt_value, trait_colors)

ROOT = Path(__file__).resolve().parents[2]
IN_FILE = ROOT / "results" / "typealone_stage2_20261124" / "final" / "tier_a.json"
OUT_DIR = ROOT / "manuscript" / "figures"

DOMAINS = ["N", "E", "O", "A", "C"]  # column order of the file
ROW_ORDER = ["search", "comment", "purchase", "watch", "like"]
N_PER_TYPE = {"search": 913, "comment": 796, "like": 819, "purchase": 813,
              "watch": 813}
REFIT_FILE = (ROOT / "results" / "typealone_stage2_20261124" / "review_checks_20261125"
              / "amendment25_33" / "amendment30.json")
EXPECTED_COUNTING = 12  # 12/25 cells count (fit held fixed)
EXPECTED_REFIT = 9      # Amendment 30: 9/25 cells under the refitted band

PANEL_W = 1.08      # inches per domain panel
LABEL_W = 1.05      # inches for the row labels
ROW_H = 0.34        # inches per type row (room for the value above the point)
AXIS_H = 0.55       # inches for ticks, axis label and the column titles
NONCOUNT_COLOR = "#b0b0b0"


def load() -> dict:
    adj = json.loads(IN_FILE.read_text())["adj"]
    idx = [adj["types"].index(t) for t in ROW_ORDER]
    out = {k: np.asarray(adj[k], dtype=float)[idx] for k in ("r", "sim_lo", "sim_hi")}
    out["counts"] = np.asarray(adj["cell_counts"], dtype=bool)[idx]
    out["q_sim"] = float(adj["q_sim"])
    # The flag and the band must agree; a mismatch means the file changed meaning.
    assert np.array_equal(out["counts"], (out["sim_lo"] > 0) | (out["sim_hi"] < 0))
    assert int(out["counts"].sum()) == EXPECTED_COUNTING, out["counts"].sum()

    band = json.loads(REFIT_FILE.read_text())["simultaneous_band_recentred"]
    cells = np.asarray([[band["cells"][t][dom] for dom in DOMAINS] for t in ROW_ORDER],
                       dtype=float)
    out["refit_lo"], out["refit_hi"] = cells[:, :, 1], cells[:, :, 2]
    out["refit_counts"] = np.asarray(
        [[dom in band["cells_excluding_zero"][t] for dom in DOMAINS] for t in ROW_ORDER])
    out["q_refit"] = float(band["q"])
    # Same point estimates in both files, and the flags must follow the band.
    assert np.allclose(cells[:, :, 0], out["r"], atol=5e-4), np.abs(cells[:, :, 0] - out["r"]).max()
    assert np.array_equal(out["refit_counts"], (out["refit_lo"] > 0) | (out["refit_hi"] < 0))
    assert int(out["refit_counts"].sum()) == EXPECTED_REFIT, out["refit_counts"].sum()
    # Every cell of the refitted band also counts with the fit held fixed.
    assert not (out["refit_counts"] & ~out["counts"]).any()
    return out


def main():
    d = load()
    n_rows, n_cols = len(ROW_ORDER), len(DOMAINS)
    colors = trait_colors(n_cols)
    ys = np.arange(n_rows, dtype=float)

    left = min(0.0, float(d["refit_lo"].min()))
    right = float(d["refit_hi"].max())
    pad = 0.04 * (right - left)
    xlim = (left - pad, right + pad)

    fig, axes = plt.subplots(1, n_cols, sharey=True, squeeze=False,
                             figsize=(LABEL_W + PANEL_W * n_cols, ROW_H * n_rows + AXIS_H))
    for c, dom in enumerate(DOMAINS):
        ax = axes[0][c]
        ax.set_axisbelow(True)
        ax.grid(axis="x", alpha=0.25, linewidth=0.5)
        for y in ys:
            ax.axhline(y, color="0.93", linewidth=0.5, zorder=0)
        ax.axvline(0, color="black", linewidth=0.8, zorder=1)
        for i in range(n_rows):
            r, lo, hi = d["r"][i, c], d["refit_lo"][i, c], d["refit_hi"][i, c]
            hit = d["refit_counts"][i, c]              # refitted band excludes zero
            fixed_only = d["counts"][i, c] and not hit  # only with the fit held fixed
            col = colors[c] if (hit or fixed_only) else NONCOUNT_COLOR
            ax.hlines(ys[i], lo, hi, color=col, zorder=2,
                      linewidth=2.0 if hit else 1.2 if fixed_only else 1.0)
            ax.scatter([r], [ys[i]], s=30 if hit else 24 if fixed_only else 16, zorder=3,
                       facecolor=col if hit else "white", edgecolor=col,
                       linewidth=0.4 if hit else 1.1 if fixed_only else 0.9)
            ax.annotate(fmt_value(r, 2), xy=(r, ys[i]), xytext=(0, 3.2),
                        textcoords="offset points", ha="center", va="bottom",
                        fontsize=TICK_FONTSIZE - 0.5,
                        color=NEUTRAL_COLOR if not (hit or fixed_only) else TEXT_COLOR,
                        fontweight="bold" if hit else "normal", zorder=4,
                        # White behind the number: near zero it sits on the
                        # reference line and would be crossed out by it.
                        bbox=dict(boxstyle="square,pad=0.05", facecolor="white",
                                  edgecolor="none"))
        ax.set_xlim(*xlim)
        ax.set_xticks([-0.2, 0.0, 0.2, 0.4])
        ax.set_xticklabels(["\u22120.2", "0", "0.2", "0.4"])
        ax.set_xticks([-0.1, 0.1, 0.3], minor=True)
        ax.grid(axis="x", which="minor", alpha=0.25, linewidth=0.5)
        ax.set_title(DOMAIN_NAMES[dom], fontsize=AXIS_FONTSIZE, color=TEXT_COLOR, pad=3)
        ax.tick_params(axis="both", labelsize=TICK_FONTSIZE, length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)

    ax0 = axes[0][0]
    ax0.set_ylim(n_rows - 0.45, -0.6)
    ax0.set_yticks(ys)
    ax0.set_yticklabels([f"{t} (n = {N_PER_TYPE[t]})" for t in ROW_ORDER])
    fig.supxlabel("Pearson r beyond age and gender, simultaneous 95% band (model refitted)",
                  fontsize=AXIS_FONTSIZE, y=0.02)

    fig.tight_layout(pad=0.2, w_pad=0.5)
    for ext in ("pdf", "png"):
        out = OUT_DIR / f"fig_typealone_map.{ext}"
        fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.02)
        print(f"Saved {out}")
    plt.close(fig)
    print(f"q_sim {d['q_sim']:.3f}; counting cells {int(d['counts'].sum())}/25; "
          f"per row {dict(zip(ROW_ORDER, d['counts'].sum(axis=1).tolist()))}; "
          f"per domain {dict(zip(DOMAINS, d['counts'].sum(axis=0).tolist()))}")
    print(f"q_refit {d['q_refit']:.3f}; refitted band {int(d['refit_counts'].sum())}/25; "
          f"per row {dict(zip(ROW_ORDER, d['refit_counts'].sum(axis=1).tolist()))}; "
          f"fixed fit only {int((d['counts'] & ~d['refit_counts']).sum())}")


if __name__ == "__main__":
    main()
