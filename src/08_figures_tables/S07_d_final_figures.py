"""S07 D: final figures (08_Release/figures_final/). Labels only; data and layout unchanged.

The S06L figure code (02_Code/S06L/s06l_3_figures.py) is read as text, the label strings listed in LABEL_EDITS are replaced
(D1: terminology aligned with manuscript Table 5 / D-46), save() is redirected to write <FigX>.pdf and a 600 dpi LZW TIFF into
08_Release/figures_final/, and the figure functions are executed. The S06L script and its outputs are not modified; the
number registry is not written. FigA5 is copied unchanged from the original manuscript; FigA6 is cropped with the task-book code.
"""
from __future__ import annotations

import io
import shutil
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE / "00_common"))  # S07
from repo_config import REBUILD_ROOT  # S07
ROOT = REBUILD_ROOT  # S07
FINAL = ROOT / "08_Release/figures_final"
SRC = CODE / "08_figures_tables/s06l_3_figures.py"  # S07 repo layout
ORIG_FIG = ROOT / "04_Manuscript/R1_source/source/Figugres"

LABEL_EDITS = [  # (old, new) - visible label text only
    ('("Feasibility layer", "capacity\\n(map proxy; field verification needed)")',
     '("Opportunity layer", "mapped ground opportunity\\n(proxy; site verification needed)")'),
    ('codes = [("N", "demand < threshold"), ("G", "blue-green index\\n> threshold"), ("O", "observation\\nsupport missing"),\n'
     '             ("X", "capacity = 0"), ("U", "response support\\nOut"), ("A", "all conditions met")]',
     'codes = [("N", "Demand not high"), ("G", "Already relatively\\ngreen"), ("O", "More observation\\nneeded"),\n'
     '             ("X", "No mapped ground\\nopportunity"), ("U", "Response uncertain"), ("A", "Candidate for site\\nassessment")]'),
    ('names = {"N": "N  demand not high", "G": "G  already green", "O": "O  observation needed", "X": "X  no ground opportunity",\n'
     '             "U": "U  response uncertain", "A": "A  actionable"}',
     'names = {"N": "N  Demand not high", "G": "G  Already relatively green", "O": "O  More observation needed",\n'
     '             "X": "X  No mapped ground opportunity", "U": "U  Response uncertain", "A": "A  Candidate for site assessment"}'),
    ('"Exploratory annotation: did not pass the pre-registered quality criteria; descriptive only"',
     '"Exploratory annotation: did not pass the pre-specified quality criteria; descriptive only"'),  # D-46 (5)
]
MAP = {"F1_study_area_framework": "Fig1", "F3_demand_maps": "Fig2", "F4_validation": "Fig3", "F5_transfer_by_city": "Fig4",
       "F6_screening": "Fig5", "F2_annual_trend_reexport": "FigA1", "SF1_clearsky_ipw_truncation": "FigA2",
       "SF2_interval_coverage_by_city": "FigA3", "SF3_annotation_grade_distribution": "FigA4"}


def save_final(fig, name, *args, **kwargs):
    import matplotlib.pyplot as plt
    from PIL import Image
    out = MAP[name]
    fig.savefig(FINAL / f"{out}.pdf")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=600)
    plt.close(fig)
    im = Image.open(buf).convert("RGB")
    im.save(FINAL / f"{out}.tif", compression="tiff_lzw", dpi=(600, 600))
    print("saved", out)


def main() -> None:
    src = SRC.read_text(encoding="utf-8")
    for old, new in LABEL_EDITS:
        assert src.count(old) == 1, old[:60]
        src = src.replace(old, new)
    src = src.split("\ndef main")[0]
    sys.path.insert(0, str(SRC.parent))
    ns = {"__name__": "s07_final_figures", "__file__": str(SRC)}
    exec(compile(src, str(SRC), "exec"), ns)
    ns["save"] = save_final
    for fn in ("f1", "f3", "f4", "f5", "f6", "f2", "sf1", "sf2", "sf3"):
        ns[fn]()
    a5 = FINAL / "FigA5.pdf"
    if not (a5.exists() and a5.read_bytes() == (ORIG_FIG / "Supp_Figure_S01_MODISQuality.pdf").read_bytes()):
        shutil.copy2(ORIG_FIG / "Supp_Figure_S01_MODISQuality.pdf", a5)


def figa6() -> None:
    """Run separately with an interpreter that has pypdf (any environment with pypdf): python S07_d_final_figures.py figa6"""
    # FigA6: task-book code (crop to panels A-C)
    from pypdf import PdfReader, PdfWriter
    from pypdf.generic import RectangleObject
    r = PdfReader(str(ORIG_FIG / "Supp_Figure_S08_S10_Combined.pdf")); p = r.pages[0]
    w, h = float(p.mediabox.width), float(p.mediabox.height)
    p.mediabox = RectangleObject([0, h*0.505, w, h]); p.cropbox = p.mediabox
    wr = PdfWriter(); wr.add_page(p); wr.write(str(FINAL / "FigA6.pdf"))
    print("FigA6 cropped")


def tiff_from_pdf() -> None:
    """FigA5, FigA6 come as PDF only: rendered at 600 dpi with pdftoppm (MiKTeX poppler, crop box, PNG to a temporary file),
    then saved as RGB LZW TIFF with PIL. PDF content unchanged."""
    import subprocess
    import tempfile
    from PIL import Image
    with tempfile.TemporaryDirectory() as tmp:
        for f in ("FigA5", "FigA6"):
            pdf = Path(tmp) / "in.pdf"
            shutil.copyfile(FINAL / f"{f}.pdf", pdf)
            subprocess.run(["pdftoppm", "-r", "600", "-cropbox", "-png", "-singlefile", str(pdf), str(Path(tmp) / "out")], check=True)
            with Image.open(Path(tmp) / "out.png") as im:
                im.convert("RGB").save(FINAL / f"{f}.tif", compression="tiff_lzw", dpi=(600, 600))
            print("tiff", f)


if __name__ == "__main__":
    {"figa6": figa6, "tiff": tiff_from_pdf}.get(sys.argv[1] if len(sys.argv) > 1 else "", main)()
