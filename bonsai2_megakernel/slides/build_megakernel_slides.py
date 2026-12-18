#!/usr/bin/env python3
"""3 animated slides on the Bonsai 2 27B decode megakernel (Arc Pro B70), plus title and end slides."""
from mk_slides_common import *  # noqa: F401,F403

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "Bonsai-megakernel-B70.pptx")

# ================================================================= slide 1: OV vs megakernel
s1 = new_slide("One kernel per token: a decode megakernel for Bonsai 2 27B on Arc Pro B70")
W = 0.32  # inches per ms on the timelines
# left: OpenVINO
hl = box(s1, 0.30, 0.95, 6.15, 0.42, None, "OpenVINO master today (TernOCL, PR #41181)", 16, DARK, True,
         align=PP_ALIGN.LEFT)
lane = box(s1, 0.30, 1.45, 6.15, 1.55, CARD, "", shape=MSO_SHAPE.ROUNDED_RECTANGLE)
train = []
xs = 0.45
pattern = [(0.55, BLUE), (0.12, ORANGE), (0.10, ORANGE), (0.40, BLUE), (0.12, ORANGE), (0.70, BLUE), (0.10, ORANGE),
           (0.12, ORANGE), (0.30, BLUE), (0.10, ORANGE), (0.55, BLUE), (0.12, ORANGE), (0.25, BLUE), (0.10, ORANGE)]
for w, col in pattern:
    train.append(box(s1, xs, 1.62, w, 0.55, col, "", shape=MSO_SHAPE.ROUNDED_RECTANGLE))
    xs += w + 0.07
lbl1 = box(s1, 0.45, 2.27, 5.9, 0.62, None,
           [[("≈ 1,000 kernel launches per token: ", {"bold": True}),
             ("int2 GEMVs ", {"color": BLUE, "bold": True}), ("+ ~600 tiny ops ", {"color": ORANGE, "bold": True}),
             ("(norms, Hadamard, GDN, RoPE, eltwise…) + host gaps", {})]], 12, TXT, align=PP_ALIGN.LEFT,
           font="Intel Clear Light")
t1lab = box(s1, 0.30, 3.12, 6.15, 0.32, None, "Decode time per token (unitrace): 18.2 ms", 12, TXT, True,
            align=PP_ALIGN.LEFT)
t1 = tbar(s1, 0.30, 3.48, W, [(12.9, BLUE, "int2 GEMV 12.9"), (3.9, ORANGE, "small ops 3.9"), (1.4, LGRAY, "1.4")])
gaplab = box(s1, 5.10, 3.93, 1.40, 0.30, None, "launch gaps", 10, GRAY, align=PP_ALIGN.CENTER)
# right: megakernel
hr = box(s1, 6.85, 0.95, 6.2, 0.42, None, "This work: one persistent megakernel", 16, DARK, True, align=PP_ALIGN.LEFT)
lane2 = box(s1, 6.85, 1.45, 6.2, 1.55, CARD, "", shape=MSO_SHAPE.ROUNDED_RECTANGLE)
mk = box(s1, 7.00, 1.58, 5.90, 0.40, BLUE, "1 launch / token · 32 work-groups × 1024 threads stay resident", 12,
         "FFFFFF", True, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
workers = []
for i in range(7):
    g = mascot(s1, 7.05 + i * 0.52, 2.05, 0.26, name=f"WG{i}")
    workers.append(g)
barrier = box(s1, 11.05, 2.02, 0.07, 0.92, RED, "")
blab = box(s1, 11.15, 2.10, 1.85, 0.80, None, [[("grid barrier", {"bold": True, "color": RED})],
                                               [("322 per token, 0.45 µs each", {"size": 10})]], 11, TXT,
           align=PP_ALIGN.LEFT)
t2lab = box(s1, 6.85, 3.12, 6.2, 0.32, None, "Decode time per token (in-kernel timers): 15.8 ms", 12, TXT, True,
            align=PP_ALIGN.LEFT)
t2 = tbar(s1, 6.85, 3.48, W, [(12.0, BLUE, "int2 GEMV 12.0"), (3.4, ORANGE, "fused 3.4"), (0.4, LGRAY, "")])
synclab = box(s1, 11.55, 3.93, 1.40, 0.30, None, "sync 0.4", 10, GRAY)
# bottom KPIs
k1 = box(s1, 0.30, 4.45, 4.05, 1.30, CARD, [[("1.15×", {"size": 34, "bold": True, "color": BLUE})],
                                            [("faster decode: 55 → 63 tok/s", {"size": 13})]],
         shape=MSO_SHAPE.ROUNDED_RECTANGLE)
k2 = box(s1, 4.62, 4.45, 4.05, 1.30, CARD, [[("256 / 256", {"size": 34, "bold": True, "color": GREEN})],
                                            [("tokens identical to OpenVINO greedy", {"size": 13})]],
         shape=MSO_SHAPE.ROUNDED_RECTANGLE)
k3 = box(s1, 8.94, 4.45, 4.05, 1.30, CARD, [[("8K ctx", {"size": 34, "bold": True, "color": ORANGE})],
                                            [("still ahead: 18.2 vs 19.2 ms/token", {"size": 13})]],
         shape=MSO_SHAPE.ROUNDED_RECTANGLE)
take1 = box(s1, 0.30, 5.95, 12.70, 0.95, BLUE,
            [[("Same model, same TernOCL int2 decode, same output: ", {"color": CYAN}),
              ("the ~5 ms of launches, gaps and tiny kernels collapse into one resident kernel "
               "that streams 6.9 GB of ternary weights per token at 540–590 GB/s.", {"color": "FFFFFF"})]],
            15, "FFFFFF", True, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
fix_ids(s1)
a = Anim()
a.step((hl, "fade", 0, 400), (lane, "fade", 0, 400),
       *[(b, "appear", 150 + 110 * i, 1) for i, b in enumerate(train)], (lbl1, "fade", 1700, 500))
a.step((t1lab, "fade", 0, 300), (t1[0], "wipe", 0, 900), (t1[1], "wipe", 900, 500), (t1[2], "wipe", 1400, 400),
       (gaplab, "fade", 1800, 300))
a.step((hr, "fade", 0, 400), (lane2, "fade", 0, 400), (mk, "wipe", 300, 900),
       *[(g, "pop", 1100 + 120 * i, 300) for i, g in enumerate(workers)], (barrier, "wipeup", 2000, 400),
       (blab, "fade", 2200, 400))
a.step(*[(g, "path", 0, 1400, "M 0 0 L 0.0 0.0 L 0.012 -0.012 L 0.024 0.0 E") for g in workers],
       *[(g, "teeter", 1400, 500) for g in workers])
a.step((t2lab, "fade", 0, 300), (t2[0], "wipe", 0, 900), (t2[1], "wipe", 900, 400), (t2[2], "wipe", 1300, 200),
       (synclab, "fade", 1500, 300))
a.step((k1, "pop", 0, 400), (k2, "pop", 250, 400), (k3, "pop", 500, 400), (take1, "fade", 900, 500))
a.attach(s1)
notes(s1, """
WHAT: decode = generating one output token at a time. Each token has to stream all 6.9 GB of ternary weights once, so decode is memory-bandwidth bound.
MODEL: Ternary Bonsai 2 27B (GGUF arch qwen35): 48 Gated-DeltaNet (GDN, linear-attention) layers + 16 full-attention layers. Weights are PQ2_0 ternary (-1/0/+1, 2 bits) with a Prism Hadamard rotation in front of every matrix.
HARDWARE: Intel Arc Pro B70 (Xe2 / BMG-G31): 32 Xe cores, 608 GB/s peak.

LEFT, OpenVINO master today (TernOCL int2 kernels, PR #41181): 18.16 ms per token = 55.1 tok/s (llm_bench, pcl-arl01).
- Per token the GPU runs about 1,000 kernels: the int2 GEMVs (blue) plus ~600 small ops (orange): RMSNorm, Hadamard, GDN conv + delta rule, RoPE, element-wise ops.
- unitrace split: int2 GEMV 12.9 ms, small ops 3.9 ms, launch / host gaps 1.4 ms.
- So about 5 ms of every 18 ms is not weight streaming.

RIGHT, this work: ONE persistent OpenCL kernel per token.
- 32 work-groups x 1024 work-items: one work-group per Xe core, 64 sub-groups each, 2048 sub-groups in total. All of them stay resident for the whole token.
- They walk through 322 phases (embedding, 5 phases x 64 layers, head), separated by grid barriers (red fence, ~0.45 us each).
- The mascots are the resident work-groups.
- In-kernel timers: GEMV 12.0 ms, fused small work 3.4 ms, sync ~0.4 ms. Total 15.79 ms = 63.3 tok/s, 1.15x.
- The head (final norm + lm_head + argmax) runs inside the kernel too. The last work-group writes the token id and the next launch reads it on the device, so there is no host round trip.

KPIs:
- 1.15x on the 60-token chat prompt (pcl-arl01).
- 256/256 generated tokens identical to OpenVINO GenAI greedy output (prompt "Explain photosynthesis in two sentences.").
- At 8K context still ahead: 18.2 vs 19.2 ms/token (pcl-zen4, same B70 GPU).
TAKE-AWAY: same TernOCL int2 math, same output. Launches, gaps and tiny kernels collapse into one resident kernel that streams weights at 540-590 GB/s (89-97% of peak).
""")

# ================================================================= slide 2: inside the megakernel
s2 = new_slide("Inside the megakernel: activations flow through 322 grid-synchronized phases")
stages = [("P1", "RMSNorm +\nHadamard →\nin-proj GEMV", BLUE), ("P2", "Gated DeltaNet\nor attention", MID),
          ("P3", "gated norm +\nHadamard →\nout-proj GEMV", BLUE), ("P4", "post-norm +\nHadamard →\ngate|up GEMV", BLUE),
          ("P5", "SwiGLU +\nHadamard →\ndown GEMV", BLUE)]
sx, sy, sw, sh_ = 0.55, 1.25, 1.95, 1.15
stg_shapes, fences = [], []
for i, (tag, txt, col) in enumerate(stages):
    x = sx + i * (sw + 0.55)
    b = box(s2, x, sy, sw, sh_, col, [[(tag + "  ", {"bold": True, "color": CYAN, "size": 13})]] +
            [[(t, {"size": 11})] for t in txt.split("\n")], 11, "FFFFFF", shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    stg_shapes.append(b)
    if i < len(stages) - 1:
        fences.append(box(s2, x + sw + 0.24, sy - 0.08, 0.07, sh_ + 0.16, RED, ""))
loop = box(s2, 0.55, 2.50, 12.15, 0.38, None,
           [[("× 64 layers (48 GDN + 16 attention)  ", {"bold": True, "color": DARK}),
             ("then lm_head + argmax; the next token is read on the device", {"color": GRAY})]], 13,
           align=PP_ALIGN.CENTER, font="Intel Clear Light")
fence_lab = box(s2, 10.75, 0.80, 2.30, 0.40, None, [[("▌", {"color": RED}), (" grid barrier", {})]], 12, TXT,
                align=PP_ALIGN.LEFT)
tok = box(s2, 0.10, 1.62, 0.45, 0.45, YELLOW, "act", 10, DARK, True, shape=MSO_SHAPE.OVAL)
# five optimizations as cartoon tiles
TW, TH, TY = 2.42, 3.75, 3.02
tiles = []
for i, (title, badge, col) in enumerate([("Ternary DPAS", "TernOCL math", BLUE), ("Own slice", "540–590 GB/s", BLUE),
                                         ("Fast Hadamard", "3 → 0.9 µs", BLUE), ("Cheap barrier", "0.45 µs", BLUE),
                                         ("Flash-decoding", "8K: 25 → 18 ms", ORANGE)]):
    tiles.append((0.30 + i * (TW + 0.12), tile(s2, 0.30 + i * (TW + 0.12), TY, TW, TH, title, badge, col), []))
cy = TY + 0.70  # top of the drawing area
# 1: ternary weights -> DPAS
x, _, d = tiles[0]
for r in range(4):
    for c in range(4):
        v = "+−0+0−+00+−+−0+0"[r * 4 + c]
        d.append(box(s2, x + 0.15 + c * 0.30, cy + 0.25 + r * 0.30, 0.27, 0.27, {"+": BLUE, "−": ORANGE, "0": LGRAY}[v],
                     v.replace("+", "+1").replace("−", "−1"), 8, "FFFFFF", True))
d.append(box(s2, x + 1.40, cy + 0.68, 0.32, 0.36, MID, "", shape=MSO_SHAPE.RIGHT_ARROW))
d.append(box(s2, x + 1.75, cy + 0.50, 0.55, 0.75, DARK, "DPAS", 10, "FFFFFF", True, shape=MSO_SHAPE.ROUNDED_RECTANGLE))
# 2: each sub-group streams its own contiguous slice of weights
x, _, d = tiles[1]
for j, colj in enumerate((BLUE, MID, ORANGE, GREEN)):
    d.append(box(s2, x + 0.15 + j * 0.53, cy + 0.20, 0.53, 0.45, colj, "", line="FFFFFF", lw=1))
    d.append(box(s2, x + 0.27 + j * 0.53, cy + 0.75, 0.28, 0.55, colj, "", shape=MSO_SHAPE.UP_ARROW))
    d.append(box(s2, x + 0.18 + j * 0.53, cy + 1.38, 0.46, 0.46, colj, f"SG{j}", 9, "FFFFFF", True, shape=MSO_SHAPE.OVAL))
d.append(box(s2, x + 0.15, cy - 0.10, 2.12, 0.28, None, "weights", 10, GRAY))
# 3: butterfly through SLM
x, _, d = tiles[2]
cols = [x + 0.35, x + 1.21, x + 2.07]
for k in range(2):
    for r in range(4):
        for rr in (r, r ^ (1 << k)):
            d.append(line(s2, cols[k], cy + 0.30 + r * 0.42, cols[k + 1], cy + 0.30 + rr * 0.42, MID, 1.5))
for c in cols:
    for r in range(4):
        d.append(box(s2, c - 0.09, cy + 0.21 + r * 0.42, 0.18, 0.18, DARK, "", shape=MSO_SHAPE.OVAL))
d.append(box(s2, x + 0.15, cy + 1.85, 2.12, 0.28, None, "via SLM, no shuffles", 10, GRAY))
# 4: work-groups arrive at one fence, one atomic counter
x, _, d = tiles[3]
fence = box(s2, x + 1.80, cy + 0.10, 0.10, 1.95, RED, "")
cnt = box(s2, x + 1.45, cy - 0.20, 0.80, 0.30, "FFFFFF", "32/32", 10, RED, True, line=RED, lw=1)
runners = [box(s2, x + 0.20 + 0.25 * (j % 3), cy + 0.20 + j * 0.47, 0.36, 0.36, (BLUE, MID, DARK, CYAN)[j], "",
               shape=MSO_SHAPE.OVAL) for j in range(4)]
d += [fence, cnt] + runners
# 5: KV chunks -> partial sums -> combine once
x, _, d = tiles[4]
for j in range(6):
    d.append(box(s2, x + 0.15 + j * 0.36, cy + 0.10, 0.32, 0.40, MID if j % 2 else BLUE, "", shape=MSO_SHAPE.ROUNDED_RECTANGLE))
    d.append(box(s2, x + 0.15 + j * 0.36, cy + 0.65, 0.32, 0.36, YELLOW, "∑", 11, DARK, True, shape=MSO_SHAPE.FLOWCHART_DOCUMENT))
fun = box(s2, x + 0.45, cy + 1.15, 1.55, 0.45, ORANGE, "", shape=MSO_SHAPE.TRAPEZOID)
fun.rotation = 180
d += [fun, box(s2, x + 0.90, cy + 1.70, 0.65, 0.32, GREEN, "o", 12, "FFFFFF", True, shape=MSO_SHAPE.ROUNDED_RECTANGLE)]
fix_ids(s2)
a = Anim()
a.step(*[(b, "pop", 150 * i, 350) for i, b in enumerate(stg_shapes)],
       *[(f, "wipeup", 150 * i + 120, 250) for i, f in enumerate(fences)], (fence_lab, "fade", 900, 400),
       (loop, "fade", 1000, 400))
a.step((tok, "appear", 0, 1), (tok, "path", 0, 4200,
                                "M 0 0 L 0.10 0 L 0.20 0 L 0.29 0 L 0.39 0 L 0.48 0 L 0.58 0 L 0.67 0 L 0.77 0 L 0.85 0 E"),
       *[(f, "pulse", 300 + 950 * i, 200) for i, f in enumerate(fences)])
for i, (x, (p, t, b), d) in enumerate(tiles):
    eff = [(p, "fade", 0, 300), (t, "pop", 100, 300), *[(e, "fade", 300 + 40 * k, 250) for k, e in enumerate(d)]]
    if i == 3:  # runners race to the fence
        eff += [(r, "path", 900 + 150 * j, 700, f"M 0 0 L {(1.22 - 0.25 * (j % 3)) / 13.333:.3f} 0 E")
                for j, r in enumerate(runners)] + [(fence, "pulse", 1700, 250)]
    a.step(*eff, (b, "pop", 600 + 40 * len(d), 300))
a.attach(s2)
notes(s2, """
TOP STRIP: the 5 phases of every layer; red bars = grid barriers.
- P1: RMSNorm + Hadamard, then the merged input projection (GDN qkv|z = 16384 rows, or attention q|k|v = 14336 rows). GDN layers also compute the alpha/beta gate rows here.
- P2: GDN conv1d + gated delta rule (fp32 recurrent state, 6 MB per layer read + written), or attention over the KV cache.
- P3: gated RMSNorm (GDN) or attention combine + sigmoid gate, Hadamard, then the output projection added into the residual stream.
- P4: post-attention norm + Hadamard, then gate|up (34816 rows).
- P5: SwiGLU + Hadamard, then down, added into the residual.
- x 64 layers (48 GDN + 16 attention), then lm_head + argmax.
The yellow ball is the ACTIVATION FLOW: the hidden-state vector of the current token passing phase by phase through the barriers.

TILE 1, Ternary DPAS (reuse TernOCL):
- The inner loop is TernOCL's tuned int2 decode, included unchanged from OpenVINO's source: dq_word (inline vISA) unpacks 2-bit ternary codes to fp16, and an fp16 DPAS 'step' does the multiply-accumulate on the systolic array.
- Same math as OpenVINO, which is why the generated tokens are identical.

TILE 2, Own slice (each sub-group streams its own contiguous weights):
- At load time the weights are repacked into tiles of 8x16 words (2048 weights + 16 fp16 scales).
- The tile space (column block, k-step) is cut into 2048 equal contiguous ranges, one per sub-group. Every sub-group streams its slice with no work-group barriers, and partial column sums are combined with fp32 atomics.
- Tiles are stored time-ordered (phys = i*T + t), so 2048 sub-groups starting together after a barrier don't all hit the same DRAM channel: 442 -> 526 GB/s in a microbenchmark.
- Each sub-group preloads its first 2 tiles of the next GEMV before the barrier.
- Result: 530-590 GB/s per GEMV phase; the 338 MB lm_head runs at 573 GB/s.

TILE 3, Fast Hadamard:
- The Prism rotation needs a fast Walsh-Hadamard transform (FWHT) of the activation before every GEMV.
- Every work-group computes it redundantly into its own SLM (no extra grid barrier): two register passes per 256-element unit, a transpose through padded SLM, then a 4-point pass. No sub-group shuffles.
- 0.9 us for 5 blocks, vs 3 us per block with sub_group_shuffle_xor.
- The Hadamard sign vectors are folded into the norm weights / up rows on the host, so they cost nothing at run time.

TILE 4, Cheap barrier:
- Grid barrier = one monotonic device-scope atomic counter. Lane 0 of each work-group adds 1 (release) and spins until the counter reaches the next multiple of 32 (acquire); the '32/32' in the cartoon.
- ~0.45 us per barrier vs ~4 us for a device-scope work_group_barrier.
- 322 barriers per token: ~0.4 ms/token including phase skew.

TILE 5, Flash-decoding (long context):
- Problem: at 8K context each attention head's scan over the whole KV cache was handled by too few sub-groups: 25 ms/token vs OpenVINO 19.2.
- Fix 1: split the KV cache into 64-key chunks, one task per chunk, spread over all 2048 sub-groups (interleaved across Xe cores).
- Fix 2: in each task the 6 query heads that share a KV head form the rows of a DPAS (K read with transposing 2D block loads, V with transform loads). The current token's K/V is added as one extra partial.
- Fix 3: each chunk leaves a partial (max, sum, output); a distributed combine phase merges them once (one extra grid barrier per attention layer).
- This code lives in a second token kernel, used from 3072 positions on, so the short-context kernel keeps its lean register budget.
- 8K: 25.0 -> 18.2 ms/token.
""")

# ================================================================= slide 3: decode vs context
s3 = new_slide("Decode stays ahead of OpenVINO from 60 to 8K tokens of context")
hd = box(s3, 0.30, 0.92, 7.6, 0.40, None, "ms per output token, 128 tokens (lower is better)", 15, DARK, True, align=PP_ALIGN.LEFT)
ctx = [("60", 15.8, 17.8), ("1K", 16.5, 18.1), ("2K", 17.1, 18.3), ("4K", 17.4, 18.5), ("8K", 18.2, 19.2)]
base, H = 4.85, 0.135  # baseline y, inches per ms
bars, labs = [], []
for i, (lab, mkv, ovv) in enumerate(ctx):
    x = 0.55 + i * 1.48
    ov = box(s3, x, base - ovv * H, 0.58, ovv * H, LGRAY, f"{ovv:.1f}", 11, "FFFFFF", True, anchor=MSO_ANCHOR.TOP)
    mk = box(s3, x + 0.62, base - mkv * H, 0.58, mkv * H, BLUE, f"{mkv:.1f}", 11, "FFFFFF", True,
             anchor=MSO_ANCHOR.TOP)
    labs.append(box(s3, x, base + 0.05, 1.20, 0.32, None, lab + " ctx", 12, TXT, True))
    bars.append((ov, mk))
was = box(s3, 0.55 + 4 * 1.48 + 0.62, base - 25.0 * H, 0.58, (25.0 - 18.2) * H, None, "25.0", 11, RED, True,
          line=RED, dash=True, anchor=MSO_ANCHOR.TOP)
leg = box(s3, 0.55, 5.28, 7.2, 0.32, None,
          [[("■ ", {"color": LGRAY}), ("OpenVINO   ", {}), ("■ ", {"color": BLUE}), ("megakernel   ", {}),
            ("┆ ", {"color": RED}), ("8K before the fix", {})]], 11, TXT, align=PP_ALIGN.LEFT,
          font="Intel Clear Light")
# right: cartoon of the long-context fix
pan = box(s3, 8.15, 0.92, 4.90, 4.40, CARD, "", shape=MSO_SHAPE.ROUNDED_RECTANGLE)
ttl = box(s3, 8.30, 1.00, 4.60, 0.36, None, "Long context: flash-decoding", 14, DARK, True)
kv = [box(s3, 8.40 + i * 0.36, 1.50, 0.30, 0.55, MID if i % 2 else BLUE, "", shape=MSO_SHAPE.ROUNDED_RECTANGLE)
      for i in range(12)]
kvl = box(s3, 8.40, 2.08, 4.40, 0.28, None, "KV cache in 64-key chunks → sub-groups, DPAS", 10, GRAY)
parts = [box(s3, 8.55 + i * 0.58, 2.55, 0.46, 0.40, YELLOW, "∑", 12, DARK, True, shape=MSO_SHAPE.FLOWCHART_DOCUMENT)
         for i in range(7)]
funnel = box(s3, 9.75, 3.10, 1.95, 0.55, ORANGE, "combine once", 11, "FFFFFF", True, shape=MSO_SHAPE.TRAPEZOID)
funnel.rotation = 180
outv = box(s3, 10.20, 3.78, 1.05, 0.36, GREEN, "o", 12, "FFFFFF", True, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
sw = box(s3, 8.40, 4.35, 4.45, 0.80, None,
         [[("2 token kernels: ", {"bold": True}), ("short ctx keeps the lean one,", {})],
          [("≥ 3K positions switch to flash-decoding", {})]], 11, TXT, font="Intel Clear Light")
m3 = mascot(s3, 0.40, 5.55, 0.40, name="Mascot")
bub3 = bubble(s3, 1.35, 5.75, 3.0, 0.80, "8K: 25.0 → 18.2 ms/token!", 13, tail=(-0.12, 0.70))
exact = box(s3, 4.75, 5.75, 3.6, 0.95, CARD, [[("256 / 256", {"size": 24, "bold": True, "color": GREEN})],
                                              [("tokens = OpenVINO greedy (60-tok chat)", {"size": 11})]],
            shape=MSO_SHAPE.ROUNDED_RECTANGLE)
kpi = box(s3, 8.60, 5.75, 4.45, 0.95, BLUE, [[("1.06–1.13× ", {"size": 22, "bold": True, "color": CYAN}),
                                             ("faster decode at every context", {"size": 12, "color": "FFFFFF"})]],
          shape=MSO_SHAPE.ROUNDED_RECTANGLE)
fix_ids(s3)
a = Anim()
a.step((hd, "fade", 0, 300), *[(l, "fade", 0, 300) for l in labs],
       *[(b, "wipeup", 150 * i, 500) for i, (ov, mk) in enumerate(bars) for b in (ov,)],
       *[(mk, "wipeup", 800 + 150 * i, 500) for i, (ov, mk) in enumerate(bars)], (leg, "fade", 1600, 300))
a.step((pan, "fade", 0, 300), (ttl, "fade", 0, 300), *[(k, "appear", 100 + 60 * i, 1) for i, k in enumerate(kv)],
       (kvl, "fade", 800, 300), *[(p_, "pop", 1100 + 100 * i, 250) for i, p_ in enumerate(parts)],
       (funnel, "wipe", 1900, 400), (outv, "pop", 2300, 300), (sw, "fade", 2600, 400))
a.step((was, "fade", 0, 300), (was, "teeter", 300, 500), (m3, "pop", 800, 400), (bub3, "fade", 1100, 300))
a.step((exact, "pop", 0, 400), (kpi, "fade", 300, 400))
a.attach(s3)
notes(s3, """
WHAT: decode speed vs context length (prompt length), 128 generated tokens, ms per output token; lower is better. Measured on pcl-zen4 (Arc Pro B70); OpenVINO int8-prefill build, TPOT from run.py.

| context | megakernel | OpenVINO | speedup |
| 60 | 15.8 | 17.8 | 1.13x |
| 1K | 16.5 | 18.1 | 1.10x |
| 2K | 17.1 | 18.3 | 1.07x |
| 4K | 17.4 | 18.5 | 1.06x |
| 8K | 18.2 | 19.2 | 1.05x |

- The dashed red outline on the 8K bar is the megakernel BEFORE the long-context work: 25.0 ms/token.

RIGHT CARTOON, flash-decoding:
- Blue/dark boxes: the KV cache cut into 64-key chunks.
- Each chunk is one task on some sub-group, using DPAS (6 query heads per KV head as matrix rows).
- Yellow sigma boxes: each chunk's partial result (running max, sum, weighted V).
- Orange funnel: the partials are combined once in a distributed phase.
- Green 'o': the attention output.
- Two token kernels: below 3072 positions the lean short-context kernel runs; from 3072 on, the flash-decoding kernel. The host picks one per token.

KPIs:
- 256/256 tokens identical to OpenVINO on the 60-token chat prompt. 128/128 also match OpenVINO at 8K context (allp.sh).
- 1.05-1.13x faster decode at every context length.
""")


title_and_end("A Decode Megakernel for Ternary ", "Bonsai 2 27B on Intel Arc Pro B70")
prs.save(OUT)
print("wrote", OUT)
