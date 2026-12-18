"""The SFC (space-filling-curve) slide of the prefill megakernel: drawn into any slide that already has its title."""
from mk_slides_common import *  # noqa: F401,F403

SFC_TITLE = "Space-filling-curve order for the GEMM C blocks"


def gilbert2d(w, h):
    """Generalized Hilbert curve over a w x h grid (J. Cerveny), as in libxsmm/sfc_ca_gemm."""
    sg = lambda v: (v > 0) - (v < 0)

    def gen(x, y, ax, ay, bx, by):
        W, H = abs(ax + ay), abs(bx + by)
        dax, day, dbx, dby = sg(ax), sg(ay), sg(bx), sg(by)
        if H == 1 or W == 1:
            n, dx, dy = (W, dax, day) if H == 1 else (H, dbx, dby)
            for _ in range(n):
                yield x, y
                x, y = x + dx, y + dy
            return
        ax2, ay2, bx2, by2 = ax // 2, ay // 2, bx // 2, by // 2
        if 2 * W > 3 * H:
            if abs(ax2 + ay2) % 2 and W > 2:
                ax2, ay2 = ax2 + dax, ay2 + day
            yield from gen(x, y, ax2, ay2, bx, by)
            yield from gen(x + ax2, y + ay2, ax - ax2, ay - ay2, bx, by)
            return
        if abs(bx2 + by2) % 2 and H > 2:
            bx2, by2 = bx2 + dbx, by2 + dby
        yield from gen(x, y, bx2, by2, ax2, ay2)
        yield from gen(x + bx2, y + by2, ax, ay, bx - bx2, by - by2)
        yield from gen(x + (ax - dax) + (bx2 - dbx), y + (ay - day) + (by2 - dby), -bx2, -by2, -(ax - ax2), -(ay - ay2))

    return list(gen(0, 0, w, 0, 0, h) if w >= h else gen(0, 0, 0, h, w, 0))


def draw_sfc(s4, captions=False):
    """Grid cartoons (row-major vs Hilbert, blocks in flight + the A/B panels they read), speedup bars, KPI,
    mascot + bubble, click animations and speaker notes. captions=True adds one-line captions under the grids."""
    G8, CS, INFL = 8, 0.33, 16  # grid size, cell inches, blocks in flight
    grids = []
    for gx, name, order in ((0.75, "row-major (hardware order)", [(x, y) for y in range(G8) for x in range(G8)]),
                            (4.55, "Hilbert curve (SFC)", gilbert2d(G8, G8))):
        gy = 1.95
        first = set(order[:INFL])
        hd = box(s4, gx - 0.45, 1.00, 3.55, 0.38, None, name, 15, DARK, True)
        cells = [box(s4, gx + x * CS, gy + y * CS, CS - 0.03, CS - 0.03, CARD, "") for y in range(G8) for x in range(G8)]
        hot = [box(s4, gx + x * CS, gy + y * CS, CS - 0.03, CS - 0.03, YELLOW, "") for (x, y) in order[:INFL]]
        path = [line(s4, gx + a[0] * CS + CS / 2 - 0.015, gy + a[1] * CS + CS / 2 - 0.015, gx + b[0] * CS + CS / 2 - 0.015,
                     gy + b[1] * CS + CS / 2 - 0.015, ORANGE if i < INFL - 1 else LGRAY, 2.0 if i < INFL - 1 else 1.0)
                for i, (a, b) in enumerate(zip(order, order[1:]))]
        rows, cols = {y for _, y in first}, {x for x, _ in first}
        ap = [box(s4, gx - 0.30, gy + y * CS, 0.22, CS - 0.03, BLUE if y in rows else "D9D9D9", "") for y in range(G8)]
        bp = [box(s4, gx + x * CS, gy - 0.30, CS - 0.03, 0.22, MID if x in cols else "D9D9D9", "") for x in range(G8)]
        lab = box(s4, gx - 0.45, gy + G8 * CS + 0.08, 3.55, 0.40, None,
                  [[("16 blocks in flight read ", {}), (f"{len(rows)} A", {"bold": True, "color": BLUE}), (" + ", {}),
                    (f"{len(cols)} B", {"bold": True, "color": MID}), (" panels", {})]], 13, TXT)
        grids.append([hd, cells, ap, bp, path, hot, lab])
    if captions:
        for g, txt in zip(grids, ([("Row of C: ", {"bold": True}), ("each new row streams all of B through L2 again.", {})],
                                  [("2D patch: ", {"bold": True}), ("neighbours share A and B panels, which stay in L2.", {})])):
            g.append(box(s4, g[6].left / 914400, 5.15, 3.55, 0.45, None, [txt], 10, TXT,
                         font="Intel Clear Light"))
    box(s4, 0.20, 2.45, 0.30, 1.2, None, "A", 14, BLUE, True)
    box(s4, 1.70, 1.38, 1.2, 0.34, None, "B", 14, MID, True)
    # right: measured speedups (row-major queue -> SFC queue), same int8 tiles, same tokens
    SP = [("1K", 391.7, 367.9), ("2K", 794.2, 744.7), ("4K", 1617.9, 1534.4), ("8K", 3413.6, 3233.7)]
    rh = box(s4, 8.30, 1.00, 4.75, 0.38, None, "Prefill speedup from the SFC order", 15, DARK, True)
    base, H = 4.70, 2.55
    bars = []
    for i, (lab, a, b) in enumerate(SP):
        r, x = a / b, 8.55 + i * 1.12
        bars.append(box(s4, x, base - r * H, 0.78, r * H, BLUE, "", shape=MSO_SHAPE.ROUNDED_RECTANGLE))
        bars.append(box(s4, x - 0.20, base - r * H - 0.40, 1.18, 0.38, None, f"{r:.3f}×", 13, DARK, True))
        bars.append(box(s4, x - 0.20, base + 0.03, 1.18, 0.36, None, lab, 13, TXT, True))
    one4 = box(s4, 8.40, base - H, 4.55, 0.03, "FFFFFF", "")
    cap = box(s4, 8.30, base + 0.40, 4.75, 0.30, None, "prompt tokens · end-to-end prefill time", 11, GRAY)
    k4 = box(s4, 8.30, 5.45, 4.75, 1.30, CARD, [[("GEMMs 1.08–1.09×", {"size": 24, "bold": True, "color": BLUE})],
                                                [("gate|up 1.18–1.21× · bit-exact tokens", {"size": 12})]],
             shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    m4 = mascot(s4, 0.40, 5.70, 0.36, name="Mascot")
    bub4 = bubble(s4, 1.35, 5.85, 6.5, 0.72, "Same tiles, same queue: only the order of the C blocks changes", 13,
                  tail=(-0.08, 0.60))
    fix_ids(s4)
    a = Anim()
    for g in grids:
        hd, cells, ap, bp, path, hot, lab = g[:7]
        a.step((hd, "fade", 0, 300), *[(c, "fade", 0, 300) for c in cells], *[(p, "fade", 0, 300) for p in ap + bp],
               *[(l, "appear", 300 + 60 * k, 1) for k, l in enumerate(path[:INFL - 1])],
               *[(h, "pop", 300 + 60 * k, 200) for k, h in enumerate(hot)],
               *[(l, "fade", 300 + 60 * INFL, 400) for l in path[INFL - 1:]], (lab, "fade", 1500, 400),
               *([(g[7], "fade", 1800, 400)] if len(g) > 7 else []))
    a.step((rh, "fade", 0, 300), (one4, "wipe", 0, 400), (cap, "fade", 0, 300),
           *[(b, "wipeup" if k % 3 == 0 else "fade", 200 + 150 * (k // 3), 500) for k, b in enumerate(bars)])
    a.step((k4, "pop", 0, 400), (m4, "pop", 300, 400), (bub4, "fade", 600, 400))
    a.attach(s4)
    notes(s4, """
WHAT: the order in which the persistent work-groups take the GEMM output (C) blocks from the dynamic tile queue.
Each virtual work-group = one C block (e.g. gate|up at 8K: 64 rows x 256 columns, 128 x 136 = 17,408 blocks). At any moment ~64 of them are in flight on the 32 Xe cores.
- LEFT, row-major (= hardware dispatch order): consecutive blocks walk along one row of C. The ~64 blocks in flight need 1-2 A row-panels but ~64 different B column-panels (each B panel = 128 columns x all of K of the ternary weights), and every new row of blocks streams all of B again through L2.
- RIGHT, generalized Hilbert curve ('gilbert', Cerveny; the order used in libxsmm/sfc_ca_gemm): consecutive blocks form a compact 2D patch, so the same 16 blocks touch ~4 A panels + ~4 B panels. A and B stay in L2 across neighbours: fewer DRAM/L2 misses for the same math.
- Cartoon: yellow = the first 16 blocks taken from the queue; orange path = the order; blue/mid bars = the A/B panels they read.
IMPLEMENTATION: the host builds one table per GEMM (position on the curve -> m-block, n-block) for the prompt length and uploads it once; the queue index just goes through the table (pm_gemm_wg_dyn, -DPM_SFC, MK_PF_SFC=0 turns it off). Works for any rectangle (gilbert handles non-power-of-two sizes).
RESULTS (pcl-zen4, B70; end-to-end prefill, best of 8):
- 1K 391.7 -> 367.9 ms (1.065x), 2K 794.2 -> 744.7 (1.067x), 4K 1617.9 -> 1534.4 (1.054x), 8K 3413.6 -> 3233.7 (1.056x).
- GEMM phases only at 8K (in-kernel timers): all GEMMs 2045 -> 1900 ms (1.076x); gate|up 1029 -> 870 ms (1.18x) - the largest GEMM (B = 34816 x 5120) gains most.
- GEMM phases only at 2K: all GEMMs 512.2 -> 469.5 ms (1.09x); gate|up 257.0 -> 213.2 ms (1.21x).
- The non-GEMM phases don't change: the end-to-end gain (~5-7%) is the GEMM gain diluted by attention, GDN and row phases.
- Bit-exact: 128 generated tokens identical with and without SFC at 2K and 4K (each C block is still computed by one sub-group with the same K loop).
""")
