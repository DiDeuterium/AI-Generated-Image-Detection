"""Render the paper's four-panel method overview as a vector PDF."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


WIDTH, HEIGHT = 510, 206
INK = "#142739"
MUTED = "#4D6274"
BORDER = "#CAD7E1"
BLUE, TEAL, AMBER = "#315E98", "#16695E", "#965117"
PALE_BLUE, PALE_TEAL, PALE_AMBER = "#EAF1FA", "#E8F4F0", "#FBF0E3"

plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
figure = plt.figure(figsize=(WIDTH / 72, HEIGHT / 72))
ax = figure.add_axes((0, 0, 1, 1))
ax.set(xlim=(0, WIDTH), ylim=(0, HEIGHT), aspect="equal")
ax.set_axis_off()


def text(x, y, label, *, size=8, color=INK, weight="normal", align="left"):
    ax.text(x, y, label, fontsize=size, color=color, fontweight=weight,
            ha=align, va="center", linespacing=1.22)


def box(x, y, width, height, color, *, edge="none", radius=3):
    ax.add_patch(FancyBboxPatch(
        (x, y), width, height, boxstyle=f"round,pad=0,rounding_size={radius}",
        linewidth=0.65, facecolor=color, edgecolor=edge,
    ))


def panel(x, y, tag, title):
    box(x, y, 246, 96, "#FBFCFD", edge=BORDER, radius=5)
    text(x + 10, y + 83, tag, size=8.5, color=BLUE, weight="bold")
    text(x + 30, y + 83, title, size=10, weight="bold")


def arrow(x1, x2, y):
    ax.add_patch(FancyArrowPatch(
        (x1, y), (x2, y), arrowstyle="-|>", color=MUTED,
        mutation_scale=6, linewidth=0.9, shrinkA=0, shrinkB=0,
    ))


panel(1, 109, "(a)", "Train–test shift in pixel statistics")
text(13, 177, "Median sharpness", size=7.2, color=MUTED)
train_x, test_x = 46, 122
for x in (train_x, test_x):
    ax.plot((x, x), (137, 170), color=BORDER, linewidth=0.65)
for values, color, marker, style, label, legend_y in (
    ((0.0448, 0.0261), BLUE, "o", "-", "Real", 167),
    ((0.0291, 0.0323), AMBER, "s", "--", "Generated", 152),
):
    y = [138 + (value - 0.025) * 1450 for value in values]
    ax.plot((train_x, test_x), y, color=color, marker=marker,
            linestyle=style, markersize=3.5, linewidth=1.25)
    ax.plot((151, 164), (legend_y, legend_y), color=color,
            linestyle=style, linewidth=1.25)
    ax.plot(157.5, legend_y, color=color, marker=marker, markersize=3.5)
    text(169, legend_y, label, size=7.4, color=color)
text(train_x, 129, "Train", size=7.4, color=MUTED, align="center")
text(test_x, 129, "Test", size=7.4, color=MUTED, align="center")
text(13, 117, "Parity and grid ratios separate the classes less at test time.",
     size=7.2, color=MUTED)

panel(263, 109, "(b)", "Three-path data augmentation")
for y, label, probability in (
    (174, "Resize → JPEG → resize", "80%"),
    (151, "Keep native", "10%"),
    (128, "Random resize and JPEG", "10%"),
):
    box(274, y - 8, 129, 16, PALE_BLUE)
    text(280, y, label, size=7.3)
    text(397, y, probability, size=7.3, color=BLUE, weight="bold", align="right")
    ax.plot((403, 411), (y, y), color=MUTED, linewidth=0.8)
ax.plot((411, 411), (128, 174), color=MUTED, linewidth=0.8)
arrow(411, 421, 151)
box(423, 131, 75, 40, PALE_TEAL)
text(460.5, 151, "4 native-scale\npatches\nper image", size=7.3,
     color=TEAL, weight="bold", align="center")

panel(1, 1, "(c)", "Native-scale detection")
text(13, 69, "Delay the first downsampling step", size=7.6, color=TEAL, weight="bold")
for x, width, fill, label in (
    (12, 60, PALE_BLUE, "128 × 128\npatch"),
    (82, 77, PALE_TEAL, "5 residual blocks\nat native scale"),
    (169, 67, PALE_BLUE, "4 pooling\nstages"),
):
    box(x, 29, width, 29, fill)
    text(x + width / 2, 43.5, label, size=7.3, align="center", weight="bold")
arrow(73, 81, 43.5)
arrow(160, 168, 43.5)
text(13, 15, "Add periodicity and chroma statistics to learned features.",
     size=7.2, color=MUTED)

panel(263, 1, "(d)", "Two-stage adaptive fusion")
for x, width, fill, title, subtitle in (
    (274, 99, PALE_BLUE, "Image-level gate", "Main + specialist"),
    (385, 113, PALE_TEAL, "Quadrant reweighting", "Three-model evidence"),
):
    box(x, 28, width, 36, fill)
    text(x + width / 2, 50, title, size=8, align="center", weight="bold")
    text(x + width / 2, 38, subtitle, size=7.2, align="center", color=MUTED)
arrow(374, 384, 46)
text(274, 14, "Test accuracy", size=7.2, color=MUTED)
text(334, 14, "84.5% → 85.2% → 85.9%", size=8.6, color=TEAL, weight="bold")

figure.savefig(Path(__file__).with_suffix(".pdf"), facecolor="white")
