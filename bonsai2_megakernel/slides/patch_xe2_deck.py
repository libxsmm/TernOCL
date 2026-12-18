#!/usr/bin/env python3
"""Update ternary-llm-megakernels-xe2.pptx (the hand-edited deck) in place: SFC prefill numbers on the prefill
results and summary slides, plus the SFC slide (with animations and notes) after "What made the prefill megakernel fast".
The original is kept as backup/ternary-llm-megakernels-xe2.<time>.pptx."""
import copy
import shutil
import time

from mk_slides_common import *  # noqa: F401,F403
from pptx import Presentation as _Presentation
from sfc_slide import SFC_TITLE, draw_sfc

DECK = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "..", "ternary-llm-megakernels-xe2.pptx")
os.makedirs(os.path.join(HERE, "backup"), exist_ok=True)
shutil.copy(DECK, os.path.join(HERE, "backup", f"ternary-llm-megakernels-xe2.{time.strftime('%Y%m%d-%H%M%S')}.pptx"))
P = _Presentation(DECK)
slides = list(P.slides)
title = lambda s: s.shapes.title.text_frame.text if s.shapes.title else ""
find = lambda sub: next(s for s in slides if sub in title(s))


def shape_with(s, text):
    return next(sh for sh in s.shapes if sh.has_text_frame and text in sh.text_frame.text)


def set_runs(sh, para, *texts):
    """Rewrite the runs of one paragraph (keeps their formatting); extra old runs are emptied."""
    runs = sh.text_frame.paragraphs[para].runs
    for i, r in enumerate(runs):
        r.text = texts[i] if i < len(texts) else ""


def place(sh, top, height=None):
    sh.top = int(Inches(top))
    if height is not None:
        sh.height = int(Inches(height))


# (prompt, megakernel ms, OV int8 ms): queue in SFC order, pcl-zen4
PF = [("60", 31.3, 42.4), ("1K", 369.1, 412.7), ("2K", 749.5, 857.2), ("4K", 1552.4, 1762.9), ("8K", 3237.9, 3600.6)]
ms = lambda v: f"{v:,.0f} ms" if v >= 100 else f"{v:.1f} ms"

# ---- prefill results: bars of megakernel / OV (base 4.70 in, 2.70 in per 1.0)
s7 = find("Prefill vs OpenVINO int8")
for lab, mk, ov in PF:
    cap = shape_with(s7, f"{lab} prompt")
    set_runs(cap, 1, f"OV {ms(ov)}")
    bar = next(sh for sh in s7.shapes if sh.has_text_frame and abs(sh.left - cap.left - Inches(0.20)) < Inches(0.02)
               and sh is not cap and len(sh.text_frame.paragraphs) == 2)
    r = mk / ov
    place(bar, 4.70 - r * 2.70, r * 2.70)
    set_runs(bar, 0, f"{r:.2f}")
    set_runs(bar, 1, ms(mk))
bub = shape_with(s7, "Ahead at every length")
set_runs(bub, 1, "8K: 3653 → 3238 ms: tile queue + SFC order")
tk = shape_with(s7, "same greedy tokens")
set_runs(tk, 1, "as OpenVINO int8: 256/256 at 60, 128/128 at 1K and 8K")
kp = shape_with(s7, "faster time to first token")
set_runs(kp, 0, "1.11–1.35× ", "faster time to first token at every prompt length")

# ---- summary speedups: prefill bars (base 5.45 in, 2.50 in per 1.0x); value label 0.40 in above the bar
s8 = find("Speedup over OpenVINO")
labs = [sh for sh in s8.shapes if sh.has_text_frame and sh.left < Inches(6.5) and sh.text_frame.text in [l for l, _, _ in PF]]
for lab, mk, ov in PF:
    cap = next(sh for sh in labs if sh.text_frame.text == lab)
    r = ov / mk
    bar = next(sh for sh in s8.shapes if not sh.text_frame.text.strip() and abs(sh.left - cap.left - Inches(0.15)) < Inches(0.02)
               and sh.height > Inches(1.0))
    val = next(sh for sh in s8.shapes if sh.has_text_frame and sh.text_frame.text.endswith("×") and abs(sh.left - cap.left + Inches(0.05)) < Inches(0.02)
               and sh.top < cap.top)
    place(bar, 5.45 - r * 2.50, r * 2.50)
    place(val, 5.45 - r * 2.50 - 0.40)
    set_runs(val, 0, f"{r:.2f}×")
note = shape_with(s8, "Same greedy output as OpenVINO")
set_runs(note, 0, "Same greedy output as OpenVINO int8 ",
         "(256/256 at 60, 128/128 at 1K and 8K) · one launch per prompt, one per output token")

# ---- the SFC slide, after "What made the prefill megakernel fast", in this deck's layout and footer
s6 = find("What made the prefill")
sn = P.slides.add_slide(s6.slide_layout)
for ph in list(sn.placeholders):
    if ph.placeholder_format.idx != 0:
        ph._element.getparent().remove(ph._element)
sn.shapes.title.text = SFC_TITLE
tsrc = s6.shapes.title.text_frame.paragraphs[0].runs[0].font
for r in sn.shapes.title.text_frame.paragraphs[0].runs:
    r.font.size, r.font.bold = tsrc.size, tsrc.bold
sn.shapes.title.left, sn.shapes.title.top = s6.shapes.title.left, s6.shapes.title.top
sn.shapes.title.width, sn.shapes.title.height = s6.shapes.title.width, s6.shapes.title.height
foot = next(sh for sh in s6.shapes if sh.name.startswith("Footer"))
sn.shapes._spTree.append(copy.deepcopy(foot._element))
draw_sfc(sn, captions=True)
ids = P.slides._sldIdLst
el = ids[-1]
ids.remove(el)
ids.insert(slides.index(s6) + 1, el)
P.save(DECK)
print("updated", os.path.abspath(DECK), "->", len(P.slides), "slides")
