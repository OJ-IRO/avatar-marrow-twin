"""One palette for every slide figure, matching the deck's CSS.

The deck is dark (flight-instrument direction), so figures are drawn on the
same near-black as the slide. BG here MUST equal --bg in project/deck.css,
or the figures read as pasted-on rectangles instead of part of the slide.

Series colours differ in hue AND lightness, so they stay distinguishable in
greyscale and for colour-vision deficiency. The primary contrast pair is
cyan/amber rather than red/green for the same reason.
"""
from __future__ import annotations

# --- must match project/deck.css ------------------------------------------
BG = "#0A0E14"      # --bg
PANEL = "#121826"   # --panel
INK = "#ECF1F8"     # --ink   (near-white body/heading text)
BODY = "#9AA6B8"    # --body  (axis labels, captions)
MUTED = "#7D8899"   # --muted
RULE = "#263040"    # --rule  (hairlines)

CYAN = "#4FD1E0"    # --cyan   primary accent
AMBER = "#E0A14F"   # --amber  secondary accent
MINT = "#5FD39A"
ROSE = "#EF6B7D"
GREY = "#8793A6"    # reference lines, fitted points

# legacy names, so the figure scripts read naturally
BLUE, ORANGE, GREEN, RED = CYAN, AMBER, MINT, ROSE


def rc(font_size: int = 19) -> dict:
    """rcParams for a slide figure on the deck's dark background."""
    return {
        "font.size": font_size,
        "axes.labelsize": font_size + 1,
        "axes.titlesize": font_size + 2,
        "xtick.labelsize": font_size - 1,
        "ytick.labelsize": font_size - 1,
        "legend.fontsize": font_size - 2,
        "figure.facecolor": BG,
        "axes.facecolor": BG,
        "savefig.facecolor": BG,
        "text.color": INK,
        "axes.labelcolor": BODY,
        "xtick.color": BODY,
        "ytick.color": BODY,
        "axes.edgecolor": RULE,
        "axes.linewidth": 1.1,
        "grid.color": RULE,
        "font.family": "sans-serif",
        # DejaVu Sans ships with matplotlib; IBM Plex Sans is used if present
        # so the figures match the deck's typeface where it is installed.
        "font.sans-serif": ["IBM Plex Sans", "DejaVu Sans", "Helvetica"],
    }
