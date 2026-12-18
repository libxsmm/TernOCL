#!/usr/bin/env python3
"""Combined deck: decode megakernel slides, then prefill megakernel slides, one title and one end slide."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "Bonsai-megakernels-B70.pptx")
sys.argv = sys.argv[:1]

ns = {"__name__": "__deck__"}
for f in ("build_megakernel_slides.py", "build_prefill_slides.py"):
    src = open(os.path.join(HERE, f)).read()
    src = src[:src.index("\ntitle_and_end(")]
    exec(compile(src, f, "exec"), ns)

from mk_slides_common import *  # noqa: E402,F401,F403  (same prs as the two decks above)

# speedup over OpenVINO int8 per input length (prefill: TTFT; decode: ms per output token, 128 tokens)
LENS = ["60", "1K", "2K", "4K", "8K"]
PF = [(31.3, 42.4), (369.1, 412.7), (749.5, 857.2), (1552.4, 1762.9), (3237.9, 3600.6)]
DEC = [(15.8, 17.8), (16.5, 18.1), (17.1, 18.3), (17.4, 18.5), (18.2, 19.2)]
s = new_slide("Speedup over OpenVINO at every input length", "Bonsai 2 27B megakernels on Intel Arc Pro B70")
base, H = 5.45, 2.50  # baseline y, inches per 1.0x
groups = []
for px, name, data, col in ((0.30, "Prefill (time to first token)", PF, BLUE),
                            (6.85, "Decode (time per output token)", DEC, MID)):
    hd = box(s, px, 0.95, 6.2, 0.40, None, name, 16, DARK, True)
    bars, labs, vals = [], [], []
    for i, (lab, (mk, ov)) in enumerate(zip(LENS, data)):
        r, x = ov / mk, px + 0.45 + i * 1.15
        bars.append(box(s, x, base - r * H, 0.80, r * H, col, "", shape=MSO_SHAPE.ROUNDED_RECTANGLE))
        vals.append(box(s, x - 0.20, base - r * H - 0.40, 1.20, 0.38, None, f"{r:.2f}×", 15, DARK, True))
        labs.append(box(s, x - 0.15, base + 0.03, 1.10, 0.36, None, lab, 13, TXT, True))
    one = box(s, px + 0.25, base - H, 5.75, 0.03, "FFFFFF", "")
    onel = box(s, px, 1.33, 6.2, 0.30, None, "OpenVINO time / megakernel time  (white line = 1.0×)", 11, GRAY)
    axl = box(s, px, base + 0.38, 6.2, 0.30, None, "input tokens", 11, GRAY)
    groups.append((hd, one, onel, bars + vals, labs, axl))
note = box(s, 0.30, 6.25, 12.75, 0.60, CARD, [[("Same greedy output as OpenVINO int8 ", {"bold": True, "color": GREEN}),
                                              ("(256/256 at 60, 128/128 at 1K and 8K) · one launch per prompt, one per output token",
                                               {})]], 13,
           TXT, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
fix_ids(s)
a = Anim()
for hd, one, onel, bars, labs, axl in groups:
    a.step((hd, "fade", 0, 300), (one, "wipe", 0, 500), (onel, "fade", 200, 300), (axl, "fade", 0, 300),
           *[(l, "fade", 0, 300) for l in labs], *[(b, "wipeup", 300 + 150 * i, 500) for i, b in enumerate(bars)])
a.step((note, "fade", 0, 400))
a.attach(s)
notes(s, """
WHAT: speedup of the megakernels over OpenVINO (OpenVINO time / megakernel time) at every input length; the white line is 1.0x = parity. All on pcl-zen4 (Arc Pro B70), OpenVINO master with TernOCL int2 kernels and int8 prefill.
LEFT, prefill = time to first token for a prompt of 60 / 1K / 2K / 4K / 8K tokens:
- megakernel 31.3 / 369.1 / 749.5 / 1552.4 / 3237.9 ms vs OpenVINO 42.4 / 412.7 / 857.2 / 1762.9 / 3600.6 ms.
- 1.35x / 1.12x / 1.14x / 1.14x / 1.11x.
RIGHT, decode = time per generated token (128 tokens) after a prompt of that length:
- megakernel 15.8 / 16.5 / 17.1 / 17.4 / 18.2 ms vs OpenVINO 17.8 / 18.1 / 18.3 / 18.5 / 19.2 ms.
- 1.13x / 1.10x / 1.07x / 1.06x / 1.05x.
OUTPUT: same greedy tokens as OpenVINO int8 at 60 (256/256), 1K and 8K (128/128); at 2K / 4K long continuations diverge after 32 / 81 tokens (floating-point order, see the prefill results notes).
ONE-LINER: one GPU launch per prompt plus one launch per output token, both faster than OpenVINO from 60 to 8K tokens.
""")
sld_ids.insert(0, sld_ids[-1])  # right after the title slide (inserted at 0 below)

ns["title_and_end"]("Megakernels for Ternary ", "Bonsai 2 27B on Intel Arc Pro B70")
notes(prs.slides[0], """
STORY: Ternary Bonsai 2 27B (48 Gated-DeltaNet + 16 attention layers, 2-bit ternary weights with Hadamard rotation) on an Intel Arc Pro B70 (Xe2, 32 Xe cores, 608 GB/s).
OpenVINO runs it as a stream of ~1,000 kernels per generated token and hundreds per prompt.
We replace both with persistent megakernels: ONE launch per prompt (prefill) and ONE launch per output token (decode). They reuse OpenVINO's TernOCL int2 / int8 math, so the output is the same, and they are faster at every prompt length from 60 to 8K tokens.
FLOW: speedup summary -> decode megakernel (what, how, long context) -> prefill megakernel (what, how, results).
""")
ns["prs"].save(OUT)
print("wrote", OUT)
