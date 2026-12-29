"""Read the variance shares drawn in Figure 4 of Brignone and Piffer (2025).

    uv run --with pymupdf python scripts/extract_paper_fevd_shares.py

The paper gives its variance decomposition only as a drawing. In the PDF each
colour of each panel is one filled polygon with one step per quarter, so the
shares can be read from the vertices. Every slab must start where the one below
it ends; the script stops if one does not. PyMuPDF is AGPL and is not a
dependency: the tests read the committed CSV.

The CSV records the COLOUR and the legend's name for it, not a shock. The
legend cannot be right as printed: see docs/paper_figure4_labels.md.
"""

from __future__ import annotations

import csv
import os

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
PDF = os.path.join(ROOT, "docs", "a-structural-var-model-for-the-uk-economy.pdf")
OUT = os.path.join(ROOT, "data", "external",
                   "brignone_piffer_2025_fig4_fevd_shares.csv")
PAGE = 15  # zero-based; printed page 14
PANELS = ["world_gdp", "world_cpi", "oil_price", "bank_rate", "eri", "cpisa",
          "cpi_energy", "uk_gdp"]  # left to right, top to bottom
# bottom of the stack first
COLOURS = [("cyan", "World demand", (0, 1, 1)),
           ("yellow", "World supply", (0.93, 0.69, 0.13)),
           ("orange", "World energy", (0.85, 0.33, 0.10)),
           ("blue", "UK demand", (0, 0, 0.8)),
           ("green", "UK supply", (0, 0.5, 0)),
           ("red", "UK monetary", (1, 0, 0))]
QUARTERS = 100  # bars 0 to 99; the first and last are drawn half-width
KEEP = 21


def _near(a, b, tol=0.02):
    return a is not None and max(abs(x - y) for x, y in zip(a, b)) < tol


def extract(pdf_path: str = PDF) -> list[dict]:
    import pymupdf

    drawings = pymupdf.open(pdf_path)[PAGE].get_drawings()
    boxes = sorted((d["rect"] for d in drawings
                    if d["type"] == "f" and _near(d["fill"], (1, 1, 1))
                    and len(d["items"]) == 1 and 140 < d["rect"].width < 150
                    and 80 < d["rect"].height < 85),
                   key=lambda r: (round(r.y0 / 10), r.x0))
    if len(boxes) != len(PANELS):
        raise SystemExit(f"expected {len(PANELS)} panels, found {len(boxes)}")
    rows = []
    for panel, box in zip(PANELS, boxes):
        axis = {round(d["rect"].y0, 2) for d in drawings
                if d["type"] == "s" and d["rect"].width > 120
                and d["rect"].height < 0.01
                and abs(d["rect"].x1 - box.x1) < 0.2
                and abs(d["rect"].y0 - box.y1) < 0.2}
        if len(axis) != 1:
            raise SystemExit(f"{panel}: {len(axis)} zero lines")
        zero, left = axis.pop(), box.x0 + 0.12
        step = (box.x1 - left) / (QUARTERS - 1)
        base = [zero] * KEEP
        for colour, legend, rgb in COLOURS:
            slabs = [d for d in drawings
                     if d["type"] == "f" and len(d["items"]) > 200
                     and _near(d["fill"], rgb)
                     and box.x0 - 1 < d["rect"].x0 and d["rect"].x1 < box.x1 + 1
                     and box.y0 - 1 < d["rect"].y0 and d["rect"].y1 < box.y1 + 1]
            if len(slabs) != 1:
                raise SystemExit(f"{panel}, {colour}: {len(slabs)} slabs")
            flat = [(i[1], i[2]) for i in slabs[0]["items"] if i[0] == "l"
                    and abs(i[1].y - i[2].y) < 0.01]
            for h in range(KEEP):
                x = left + h * step + (0.35 if h == 0 else 0.0)
                ys = [a.y for a, b in flat
                      if min(a.x, b.x) <= x <= max(a.x, b.x)]
                low, high = (max(ys), min(ys)) if ys else (base[h], base[h])
                if abs(low - base[h]) > 0.05:
                    raise SystemExit(f"{panel}, {colour}, quarter {h}: the "
                                     "slab does not start where the last ends")
                base[h] = high
                rows.append({"variable": panel, "colour": colour,
                             "legend": legend, "horizon": h,
                             "share": f"{(low - high) / (zero - box.y0):.4f}"})
    return rows


def main() -> None:
    rows = extract()
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows to {os.path.relpath(OUT, ROOT)}")


if __name__ == "__main__":
    main()
