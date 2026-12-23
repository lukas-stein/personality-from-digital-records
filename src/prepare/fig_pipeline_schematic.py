"""Schematic of the feature pipeline (manuscript figure `fig_pipeline`)."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle, Wedge

import figure_style  # noqa: F401  registers Latin Modern on import
from figure_style import OKABE_ITO, TEXT_COLOR

OUT_DIR = Path(__file__).resolve().parents[2] / "manuscript" / "figures"

# No pdf.fonttype = 42 here: Latin Modern ships as OpenType/CFF, which cannot be wrapped as
# TrueType (Type 42) — poppler then warns "Mismatch between font type and embedded font file".

MM = 1 / 25.4
W, H = 178, 62                      # double-column width, in mm
fig = plt.figure(figsize=(W * MM, H * MM))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")


def tint(color: str, amount: float) -> tuple:
    """`color` mixed towards white; amount = share of white."""
    r, g, b = to_rgb(color)
    return (r + (1 - r) * amount, g + (1 - g) * amount, b + (1 - b) * amount)


INK = TEXT_COLOR
GREY = "#6b6b6b"
LINE = "#9a9a9a"
CARD = "#f4f4f4"
BLUE, ORNG, GRN = OKABE_ITO[0], OKABE_ITO[1], OKABE_ITO[2]
BLUE_L, ORNG_L = tint(BLUE, 0.86), tint(ORNG, 0.86)

# Latin Modern runs about a tenth wider than a grotesque at the same size;
# these sizes are what fits the 178 mm width without any label touching a box.
FS, FS_S, FS_XS, FS_T = 5.8, 5.4, 4.6, 7.0


def box(x, y, w, h, fc, ec=LINE, lw=0.5, r=1.2, z=1, ls="-"):
    patch = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                           fc=fc, ec=ec, lw=lw, zorder=z, linestyle=ls)
    ax.add_patch(patch)
    return patch


def arrow(x0, x1, y, label=None, sub=None, color=INK):
    ax.add_patch(FancyArrowPatch((x0, y), (x1, y),
                                 arrowstyle="-|>,head_length=1.6,head_width=0.9",
                                 mutation_scale=3.2, lw=0.7, color=color, zorder=6,
                                 shrinkA=0, shrinkB=0))
    if label:
        ax.text((x0 + x1) / 2, y + 1.5, label, ha="center", va="bottom",
                fontsize=FS_S, color=INK, linespacing=1.15)
    if sub:
        ax.text((x0 + x1) / 2, y - 1.5, sub, ha="center", va="top",
                fontsize=FS_XS, color=GREY, linespacing=1.15)


def panel(x, letter, title):
    ax.text(x, H - 2.6, letter, fontsize=9, fontweight="bold", ha="left", va="top", color=INK)
    ax.text(x + 3.6, H - 2.9, title, fontsize=FS_T, ha="left", va="top", color=INK)


def stack(x, y, w, h, n=2, d=1.1):
    for k in range(n, 0, -1):
        box(x + k * d, y + k * d, w, h, CARD, ec=LINE, z=1)


def user_icon(cx, cy, r, col):
    ax.add_patch(Circle((cx, cy), r, fc="white", ec=col, lw=0.7, zorder=4))
    ax.add_patch(Circle((cx, cy + r * 0.28), r * 0.33, fc=col, ec="none", zorder=5))
    ax.add_patch(Wedge((cx, cy - r * 0.72), r * 0.62, 0, 180, fc=col, ec="none", zorder=5))


def tag(x, y, text):
    ax.text(x, y, text, fontsize=FS_XS, color=GREY, va="top", zorder=4)


yc = 29.5                      # centre line of the pipeline
TOP, BOT = yc + 17.5, yc - 19.5  # extent of the two tall panels

# ------------------------------------------------------------ A  records
xA, wA = 3, 24
panel(xA, "A", "Behavioural data")
box(xA, BOT, wA, TOP - BOT, BLUE_L, ec=BLUE, lw=0.6)
user_icon(xA + wA / 2, yc + 13.0, 2.6, BLUE)
ax.text(xA + wA / 2, yc + 9.4, "Participant $u$", ha="center", va="top",
        fontsize=FS_S, color=INK)
records = ["Search queries", "Watched videos", "Likes", "Comments", "Purchases"]
for i, label in enumerate(records):
    yy = yc + 4.2 - i * 4.0
    box(xA + 1.8, yy - 1.6, wA - 3.6, 3.2, "white", ec=BLUE, lw=0.4, r=0.8, z=3)
    ax.text(xA + 3.2, yy, label, ha="left", va="center", fontsize=FS_S, color=INK, zorder=4)
yy = yc + 4.2 - len(records) * 4.0
box(xA + 1.8, yy - 1.6, wA - 3.6, 3.2, "white", ec=BLUE, lw=0.4, r=0.8, z=3, ls=(0, (2, 1.5)))
ax.text(xA + 3.2, yy, "Context summaries", ha="left", va="center", fontsize=FS_S,
        color=GREY, zorder=4)

# ------------------------------------------------------------ B  request
xB, wB = 33, 50
panel(xB, "B", "Request to the LLM")
stack(xB, BOT, wB, TOP - BOT)
box(xB, BOT, wB, TOP - BOT, "white", ec=INK, lw=0.6, z=2)
tx = xB + 2.4
tag(tx, TOP - 1.8, "REQUEST $b$ OF 24")

tag(tx, TOP - 5.2, "SYSTEM")
ax.text(tx, TOP - 7.4, "You are a participant in a market\nresearch study …",
        fontsize=FS, color=INK, va="top", linespacing=1.2, zorder=4)
yP = TOP - 18.6                                   # profile block
box(tx, yP, wB - 4.8, 4.8, BLUE_L, ec=BLUE, lw=0.5, r=0.8, z=3)
user_icon(tx + 2.8, yP + 2.4, 1.7, BLUE)
ax.text(tx + 5.6, yP + 2.4, "Profile of $u$", fontsize=FS, fontweight="bold",
        va="center", color=INK, zorder=4)
ax.text(xB + wB - 3.4, yP + 2.4, "records as text", fontsize=FS_S, va="center",
        ha="right", color=GREY, zorder=4)

yU = yP - 1.9                                     # system / user divider
ax.plot([tx, xB + wB - 2.4], [yU, yU], color=LINE, lw=0.4, ls=(0, (2, 1.5)), zorder=4)
tag(tx, yU - 1.0, "USER")
ax.text(tx, yU - 3.2, "Please explain your views on the following\n5 statements, "
        "one paragraph each:", fontsize=FS, color=INK, va="top", linespacing=1.2, zorder=4)
ax.text(tx, yU - 9.4, "[1] “…”$_{\\,\\mathrm{N}}$   [2] “…”$_{\\,\\mathrm{E}}$   "
        "[3] “…”$_{\\,\\mathrm{O}}$   …   [5] “…”$_{\\,\\mathrm{C}}$",
        fontsize=FS, color=ORNG, va="top", zorder=4)
ax.text(tx, yU - 12.6, "one inventory item from each domain", fontsize=FS_XS,
        color=GREY, va="top", zorder=4)

# records -> profile block
ax.add_patch(FancyArrowPatch((xA + wA, yP + 2.4), (tx - 0.2, yP + 2.4),
                             arrowstyle="-|>,head_length=1.6,head_width=0.9",
                             mutation_scale=3.2, lw=0.7, color=BLUE, zorder=6,
                             shrinkA=0, shrinkB=0))

# ------------------------------------------------------------ C  response
xC, wC, hC = 92, 27, 23
panel(xC, "C", "LLM response")
arrow(xB + wB + 2.2, xC, yc, label="LLM")
stack(xC, yc - hC / 2, wC, hC)
box(xC, yc - hC / 2, wC, hC, ORNG_L, ec=ORNG, lw=0.6, z=2)
tag(xC + 2, yc + hC / 2 - 1.6, "RESPONSE")
ax.text(xC + 2, yc + hC / 2 - 4.6, "[1] “Large parties are\nnot really my thing. I\nprefer smaller circles …”",
        fontsize=FS, color=INK, va="top", linespacing=1.2, zorder=4)
ax.text(xC + 2, yc - 4.6, "[2] “…”   …   [5] “…”", fontsize=FS, color=INK,
        va="top", zorder=4)
ax.text(xC + wC / 2, yc - hC / 2 - 1.2, "five paragraphs, no rating requested",
        ha="center", va="top", fontsize=FS_XS, color=GREY)

# brace under B-C
yb = BOT - 2.6
xr = xC + wC + 2.2
ax.plot([xB, xB, xr, xr], [yb + 1.2, yb, yb, yb + 1.2], color=GREY, lw=0.5)
ax.text((xB + xr) / 2, yb - 1.0,
        "24 requests $\\times$ 5 statements = 120 inventory items per participant",
        ha="center", va="top", fontsize=FS_S, color=GREY)

# ------------------------------------------------------------ D  embeddings
xD, wD, hD = 133, 12, 28
panel(xD - 4.0, "D", "Embeddings")
arrow(xr, xD - 4.0, yc, label="Text\nencoder")
rng = np.random.default_rng(7)


def grid(x0, y0, w, h, n_rows, n_cols, color):
    cmap = LinearSegmentedColormap.from_list("t", [tint(color, 0.9), color])
    values = rng.uniform(0.1, 0.85, size=(n_rows, n_cols))
    cw, ch = w / n_cols, h / n_rows
    for r in range(n_rows):
        for c in range(n_cols):
            ax.add_patch(Rectangle((x0 + c * cw, y0 + h - (r + 1) * ch), cw, ch,
                                   fc=cmap(values[r, c]), ec="white", lw=0.25, zorder=3))
    ax.add_patch(Rectangle((x0, y0), w, h, fc="none", ec=INK, lw=0.6, zorder=4))


grid(xD, yc - hD / 2, wD, hD, 16, 10, ORNG)
ax.text(xD + wD / 2, yc + hD / 2 + 0.9, "768", ha="center", va="bottom", fontsize=FS_S, color=INK)
ax.text(xD - 0.9, yc, "120", ha="right", va="center", fontsize=FS_S, color=INK, rotation=90)
ax.text(xD + wD / 2, yc - hD / 2 - 1.2, "$\\mathbf{E}_u \\in \\mathbb{R}^{120 \\times 768}$",
        ha="center", va="top", fontsize=FS_S, color=INK)
ax.text(xD + wD / 2, yc - hD / 2 - 4.3, "flattened: 92,160", ha="center", va="top",
        fontsize=FS_XS, color=GREY)

# ------------------------------------------------------------ E  components
xE, wE, hE = 155.5, 3.4, 20
panel(xE - 6.0, "E", "Features")
arrow(xD + wD + 1.5, xE - 1.5, yc, label="PCA")
grid(xE, yc - hE / 2, wE, hE, 12, 1, GRN)
ax.text(xE + wE / 2, yc + hE / 2 + 0.9, "64", ha="center", va="bottom", fontsize=FS_S, color=INK)
ax.text(xE + wE / 2, yc - hE / 2 - 1.2, "$\\mathbf{z}_u \\in \\mathbb{R}^{64}$",
        ha="center", va="top", fontsize=FS_S, color=INK)

# ------------------------------------------------------------ F  scores
xF, wF, ch = 168.5, 4.6, 3.4
panel(xF - 3.0, "F", "Scores")
arrow(xE + wE + 1.5, xF - 1.5, yc, label="Ridge")
for k, (dom, col) in enumerate(zip("NEOAC", OKABE_ITO[:5])):
    y0 = yc + 2.5 * ch - (k + 1) * ch
    ax.add_patch(Rectangle((xF, y0), wF, ch, fc=tint(col, 0.55), ec="white", lw=0.25, zorder=3))
    ax.text(xF + wF / 2, y0 + ch / 2, dom, ha="center", va="center", fontsize=FS_S,
            color=INK, zorder=4)
ax.add_patch(Rectangle((xF, yc - 2.5 * ch), wF, 5 * ch, fc="none", ec=INK, lw=0.6, zorder=4))
ax.text(xF + wF / 2, yc - 2.5 * ch - 1.2, "$\\hat{\\mathbf{y}}_u$", ha="center", va="top",
        fontsize=FS_S, color=INK)
ax.text(xF + wF / 2, yc - 2.5 * ch - 4.4, "5 domains,\n30 facets", ha="center", va="top",
        fontsize=FS_XS, color=GREY, linespacing=1.15)

OUT_DIR.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT_DIR / "fig_pipeline.pdf")
fig.savefig(OUT_DIR / "fig_pipeline.png", dpi=400)
print(f"Saved {OUT_DIR / 'fig_pipeline.pdf'} and .png")
