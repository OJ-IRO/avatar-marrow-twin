"""
Read the calibration anchors out of the Chou et al. 2020 PDF exactly.

The main paper's figures are vector graphics, so every bar is a rectangle whose
height is stored in the file. That replaces the figure-panel values read by eye
(which carried roughly 25% uncertainty) with exact ones.

Each bar group is normalised to its own control bar, which is what the published
axes already do ("% relative to 0 Gy" / "% relative to 0 uM"), so the extraction
is self-calibrating and needs no axis reading.

Supplementary figures are bitmaps, not vector, and are NOT recoverable this way;
those anchors remain figure reads. This script says so explicitly rather than
implying the whole calibration set is exact.
"""
from __future__ import annotations

import json
from pathlib import Path

from pypdf import PdfReader
from pypdf.generic import ContentStream

PDF = Path(__file__).resolve().parents[1] / "source-papers" / "chou-2020.pdf"
OUT = Path(__file__).resolve().parents[1] / "results" / "chou_exact_anchors.json"

FIG4_PAGE = 6  # zero-based; "Fig. 4" caption is on this page

# Fill colours Nature used for the four differentiated compartments.
COLOURS = {
    (0.784, 0.871, 0.976): "N1",   # pale blue   CD16lo, immature neutrophil
    (0.341, 0.341, 0.976): "N2",   # solid blue  CD16hi, mature neutrophil
    (1.0, 0.878, 0.878): "E1",     # pale red    immature erythroid
    (0.627, 0.0, 0.0): "E3",       # dark red    mature erythroid
}


def mat_mul(a, b):
    return [a[0]*b[0] + a[1]*b[2], a[0]*b[1] + a[1]*b[3],
            a[2]*b[0] + a[3]*b[2], a[2]*b[1] + a[3]*b[3],
            a[4]*b[0] + a[5]*b[2] + b[4], a[4]*b[1] + a[5]*b[3] + b[5]]


def rectangles(page, reader):
    """Every filled rectangle on the page, in page coordinates."""
    cs = ContentStream(page.get_contents(), reader)
    ctm, stack, fill = [1, 0, 0, 1, 0, 0], [], (0, 0, 0)
    out = []
    for operands, op in cs.operations:
        o = op.decode() if isinstance(op, bytes) else str(op)
        if o == "q":
            stack.append((list(ctm), fill))
        elif o == "Q":
            if stack:
                ctm, fill = stack.pop()
                ctm = list(ctm)
        elif o == "cm":
            try:
                ctm = mat_mul([float(x) for x in operands], ctm)
            except Exception:
                pass
        elif o in ("rg", "sc", "scn"):
            try:
                fill = tuple(round(float(x), 3) for x in operands[:3])
            except Exception:
                pass
        elif o == "re":
            try:
                x, y, w, h = (float(v) for v in operands)
                out.append((ctm[0]*x + ctm[2]*y + ctm[4],
                            ctm[1]*x + ctm[3]*y + ctm[5],
                            ctm[0]*w + ctm[2]*h,
                            ctm[1]*w + ctm[3]*h,
                            fill))
            except Exception:
                pass
    return out


def group_bars(rects, baseline, tol=2.0, xlo=0.0, xhi=1e9):
    """Bars standing on one baseline, as {compartment: [(x, height), ...]}."""
    bars = {}
    for x, y, w, h, fill in rects:
        name = COLOURS.get(fill)
        if name is None or abs(y - baseline) > tol:
            continue
        if not (xlo <= x <= xhi) or not (1.0 < w < 20.0) or h <= 0.05:
            continue
        bars.setdefault(name, []).append((x, h))
    return {k: sorted(v) for k, v in bars.items()}


def as_percent(bars):
    """Normalise each compartment to its own first (control) bar."""
    out = {}
    for name, series in bars.items():
        if not series:
            continue
        ctrl = series[0][1]
        out[name] = [round(100.0 * h / ctrl, 1) for _, h in series]
    return out


def main():
    reader = PdfReader(str(PDF))
    rects = rectangles(reader.pages[FIG4_PAGE], reader)

    # Baselines found by inspecting the page: panel b upper (neutrophil) and
    # lower (erythroid) sit on distinct baselines, as do the panel a bars.
    panel_b_top = group_bars(rects, 643.4, xlo=390, xhi=490)
    panel_b_bot = group_bars(rects, 538.6, xlo=390, xhi=490)
    panel_a = group_bars(rects, 544.2, tol=0.6, xlo=100, xhi=360)

    rad = {}
    rad.update(as_percent(panel_b_top))
    rad.update(as_percent(panel_b_bot))
    drug = as_percent(panel_a)

    print("=" * 66)
    print("EXACT VALUES FROM THE VECTOR PDF  (Fig. 4, main paper)")
    print("=" * 66)

    print("\nFig 4b — radiation, % of the 0 Gy control")
    print(f"  {'compartment':<14}{'0 Gy':>8}{'1 Gy':>8}{'4 Gy':>8}"
          f"      previously read by eye")
    eyeball = {"E1": (42, 5), "N1": (78, 12), "E3": (75, 38), "N2": (88, 35)}
    rows = {}
    for name in ("E1", "N1", "E3", "N2"):
        v = rad.get(name, [])
        got = v + [None] * (3 - len(v))
        prev = eyeball[name]
        print(f"  {name:<14}" + "".join(f"{x:>8.1f}" if x is not None else f"{'--':>8}"
                                        for x in got[:3])
              + f"      {prev[0]}% / {prev[1]}%")
        rows[name] = {"0Gy": got[0], "1Gy": got[1], "4Gy": got[2],
                      "eyeball_1Gy": prev[0], "eyeball_4Gy": prev[1]}

    print("\nFig 4a — AZD2811 drug, % of the untreated control")
    print(f"  {'compartment':<14}{'none':>8}{'2 h':>8}{'48 h':>8}")
    for name in ("N1", "N2", "E1", "E3"):
        v = drug.get(name, [])
        print(f"  {name:<14}" + "".join(f"{x:>8.1f}" for x in v[:3]))

    OUT.parent.mkdir(exist_ok=True)
    json.dump({"source": "Chou et al. 2020, Fig. 4, vector extraction",
               "method": "filled-rectangle heights from the PDF content stream, "
                         "each group normalised to its own control bar",
               "fig4b_radiation_pct_of_0Gy": rows,
               "fig4a_drug_pct_of_untreated": drug,
               "note": "Supplementary figures are bitmap images in the PDF and "
                       "cannot be extracted this way; CD34+ and total-cell "
                       "anchors remain figure reads."},
              open(OUT, "w"), indent=2)
    print(f"\nwrote {OUT}")
    print("\nSupplementary figures are bitmaps — CD34+ and total-cell anchors")
    print("stay as figure reads. Only the four above become exact.")


if __name__ == "__main__":
    main()
