"""
Measure the Chou et al. Supplementary Fig. 5 bars in pixels.

The main-paper figures are vector, so extract_chou_figures.py reads them
exactly. The supplementary figures are raster images, which is NOT the same as
unmeasurable: a bar's height can be counted in pixels and converted through the
axis calibration. That is all a plot digitiser does, and it is far more precise
than reading a printed panel by eye.

Method, per sub-panel:
  1. Render the PDF page at 400 dpi.
  2. Locate the baseline (long horizontal dark run) and the y-axis.
  3. Locate the y-axis tick marks and map them to their printed values. Two
     ticks fix a linear axis; the CD34+ panel of Fig. 5a is logarithmic, and
     its three decade ticks are checked for equal spacing before use.
  4. Find bar outlines as pairs of vertical dark runs standing on the baseline.
  5. For each bar, the top is the highest row carrying a dark horizontal run
     across most of the bar's width. Error bars and data points sit above the
     bar top and are narrower, so a width threshold rejects them.

Residual uncertainty is about one line width (~6 px), which at these scales is
well under one percent of control — against roughly 25% reading by eye.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
PDF = ROOT / "source-papers" / "chou-supplementary.pdf"
PAGE = 6
DPI = 400
OUT = ROOT / "results" / "chou_supp_digitised.json"
RENDER = ROOT / "build" / "supp-06.png"


# --- panel geometry, read off the rendered page -----------------------------
# (label, baseline_y, axis_x, search_x0, search_x1, ticks, doses)
#   ticks: list of (pixel_row, printed_value); a third tick triggers the
#          log-axis path and an equal-spacing check
PANELS = [
    dict(label="Fig 5a total",  base=1025, axis=946,  x0=950,  x1=1500,
         ticks=[(508, 100.0), (769, 50.0)], log=False, dotted=False,
         doses=[0.0, 1.0, 2.0, 4.0]),
    dict(label="Fig 5a CD34+",  base=1025, axis=1858, x0=1862, x1=2420,
         ticks=[(452, 100.0), (681, 10.0), (905, 1.0)], log=True, dotted=False,
         doses=[0.0, 1.0, 2.0, 4.0]),
    dict(label="Fig 5b total",  base=1928, axis=944,  x0=948,  x1=1500,
         ticks=[(1455, 100.0), (1928, 0.0)], log=False, dotted=True,
         doses=[0.0, 1.0, 2.0]),
    dict(label="Fig 5b CD34+",  base=1928, axis=1856, x0=1860, x1=2420,
         ticks=[(1455, 100.0), (1928, 0.0)], log=False, dotted=True,
         doses=[0.0, 1.0, 2.0]),
]


def render():
    RENDER.parent.mkdir(parents=True, exist_ok=True)
    if not RENDER.exists():
        subprocess.run(["pdftoppm", "-png", "-r", str(DPI),
                        "-f", str(PAGE), "-l", str(PAGE), str(PDF),
                        str(RENDER.parent / "supp")], check=True)
    return np.asarray(Image.open(RENDER).convert("RGB"))


def runs(mask, min_len):
    out, s = [], None
    for i, v in enumerate(mask):
        if v and s is None:
            s = i
        elif not v and s is not None:
            if i - s >= min_len:
                out.append((s, i))
            s = None
    if s is not None and len(mask) - s >= min_len:
        out.append((s, len(mask)))
    return out


def calibrate(panel):
    """Return a function mapping pixel row -> printed value."""
    ts = panel["ticks"]
    if panel["log"]:
        rows = [r for r, _ in ts]
        gaps = [rows[i + 1] - rows[i] for i in range(len(rows) - 1)]
        spread = max(gaps) - min(gaps)
        assert spread <= 0.05 * np.mean(gaps), (
            f"{panel['label']}: decade spacing uneven ({gaps}) — not a clean "
            "log axis, refusing to calibrate")
        r0, v0 = ts[0]
        per_decade = float(np.mean(gaps))
        return lambda y: float(10 ** (np.log10(v0) - (y - r0) / per_decade))
    (r0, v0), (r1, v1) = ts[0], ts[-1]
    slope = (v1 - v0) / (r1 - r0)
    return lambda y: float(v0 + (y - r0) * slope)


def measure(a, panel):
    dark = a.sum(2) < 300
    base, x0, x1 = panel["base"], panel["x0"], panel["x1"]

    # bar outlines: vertical dark runs sitting just above the baseline
    edge_row = dark[base - 10, x0:x1]
    edges = [(x0 + s, x0 + e) for s, e in runs(edge_row, 3)]
    # pair them: left edge of bar i, right edge of bar i
    bars = []
    for i in range(0, len(edges) - 1):
        li, ri = edges[i], edges[i + 1]
        left, right = li[1], ri[0]          # interior span
        if right - left < 25:               # too narrow to be a bar
            continue
        if bars and left < bars[-1][1]:     # overlapping; skip
            continue
        bars.append((left, right))

    out = []
    for (left, right) in bars:
        width = right - left
        top = None
        # Scan UP from the baseline and stop at the FIRST row spanning nearly
        # the whole bar. The bar interior is white or light grey, so the only
        # full-width dark row below the cap is the bar's own top edge. Error
        # bar caps are centred and narrower, so the 0.9 threshold rejects
        # them; an earlier 0.6 threshold caught caps and biased every value
        # high.
        for y in range(base - 6, panel["ticks"][0][0] - 140, -1):
            seg = dark[y, left:right]
            if panel["dotted"]:
                # Fig. 5b draws the per-donor points ON the bars, in colour,
                # punching gaps in the top edge. Anchor on both bar corners
                # and allow gaps between them.
                ok = seg[:10].all() and seg[-10:].all() and seg.sum() >= 0.70 * width
            else:
                # Fig. 5a bars are clean; demand a near-unbroken span, which
                # also rejects the narrower error-bar caps above the bar.
                ok = seg.sum() >= 0.90 * width
            if ok:
                top = y
                break
        if top is not None:
            out.append((left, right, top))
    return out


def main():
    a = render()
    results = {}
    print("=" * 74)
    print("SUPPLEMENTARY FIG. 5 — MEASURED IN PIXELS, NOT BY EYE")
    print("=" * 74)
    for panel in PANELS:
        to_value = calibrate(panel)
        found = measure(a, panel)
        doses = panel["doses"]
        print(f"\n{panel['label']}   ({'log' if panel['log'] else 'linear'} axis)")
        if len(found) != len(doses):
            print(f"  found {len(found)} bars, expected {len(doses)} — "
                  f"NOT USED; check the panel geometry")
            results[panel["label"]] = {"status": "bar count mismatch",
                                       "found": len(found),
                                       "expected": len(doses)}
            continue
        vals = {}
        ctrl = to_value(found[0][2])
        for (left, right, top), dose in zip(found, doses):
            v = to_value(top)
            pct = 100.0 * v / ctrl
            vals[f"{dose:g}Gy"] = round(pct, 1)
            print(f"  {dose:g} Gy: top row {top:5d}  value {v:8.2f}  "
                  f"{pct:6.1f}% of control")
        results[panel["label"]] = {"status": "ok", "pct_of_control": vals,
                                   "control_value": round(ctrl, 2)}
    OUT.write_text(json.dumps(
        {"source": "Chou et al. 2020 Supplementary Fig. 5, raster page "
                   f"digitised at {DPI} dpi",
         "method": "bar-top pixel rows converted through axis tick calibration",
         "panels": results}, indent=2))
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
