#!/usr/bin/env python3
"""Approximate slide renderer + text-overflow check for a .pptx (no LibreOffice needed).

Text is measured with DejaVu Sans scaled by CAL (Calibri is narrower than DejaVu Sans), so a box that fits
here fits in PowerPoint with margin to spare. Writes preview/slide-NN.png and lists every text frame
whose wrapped text is taller than its box, and table cells that would grow their row."""
import io
import os
import sys

from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation


def _rgb(c, default):
    """theme (scheme) colors have no rgb: draw them in a default color"""
    try:
        return "#" + str(c.rgb)
    except AttributeError:
        return default
from pptx.enum.shapes import MSO_SHAPE_TYPE
from pptx.oxml.ns import qn
from pptx.util import Emu

CAL = 0.90          # Calibri width / DejaVu Sans width, rounded up (conservative)
PX = 120            # pixels per inch
LINE = 1.2          # line height in em
EMU = 914400
HERE = os.path.dirname(os.path.abspath(__file__))
REG = "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf"
BLD = "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans-Bold.ttf"
_fc = {}


def font(pt, bold):
    key = (round(pt * 2) / 2, bold)
    if key not in _fc:
        _fc[key] = ImageFont.truetype(BLD if bold else REG, max(1, int(round(pt * CAL * PX / 72))))
    return _fc[key]


def rgb(fill):
    try:
        if fill.type == 1:
            return _rgb(fill.fore_color, "#BBBBBB")
    except Exception:
        pass
    return None


def para_runs(p):
    out = []
    for r in p.runs:
        sz = r.font.size.pt if r.font.size else 18
        b = bool(r.font.bold)
        col = _rgb(r.font.color, "#000000") if r.font.color and r.font.color.type is not None else "#000000"
        out.append((r.text, sz, b, col))
    return out


def wrap(runs, width_px):
    """Greedy word wrap over styled runs -> lines of [(text, size, bold, color)], respecting '\n'."""
    words = []
    for t, sz, b, col in runs:
        for k, seg in enumerate(t.split("\n")):
            if k:
                words.append(("\n", sz, b, col))
            for w in seg.split(" "):
                words.append((w, sz, b, col))
                words.append((" ", sz, b, col))
            if words and words[-1][0] == " ":
                words.pop()
    lines, cur, cur_w = [], [], 0.0
    for w, sz, b, col in words:
        if w == "\n":
            lines.append(cur)
            cur, cur_w = [], 0.0
            continue
        ww = font(sz, b).getlength(w)
        if w != " " and cur and cur_w + ww > width_px:
            while cur and cur[-1][0] == " ":
                cur_w -= font(cur[-1][1], cur[-1][2]).getlength(" ")
                cur.pop()
            lines.append(cur)
            cur, cur_w = [], 0.0
        if w == " " and not cur:
            continue
        cur.append((w, sz, b, col))
        cur_w += ww
    lines.append(cur)
    return lines


def layout_tf(tf, w_px):
    """-> list of (lines, para_size, indent_px, space_after_px, align, bullet)"""
    out = []
    for p in tf.paragraphs:
        runs = para_runs(p)
        sz = max([r[1] for r in runs], default=18)
        pPr = p._p.find(qn("a:pPr"))
        marL = int(pPr.get("marL", "0")) if pPr is not None else 0
        bullet = pPr is not None and pPr.find(qn("a:buChar")) is not None
        ind = marL / EMU * PX
        sa = (p.space_after.pt if p.space_after is not None else 0) * PX / 72
        ls = p.line_spacing if isinstance(p.line_spacing, float) else 1.0
        lines = wrap(runs, w_px - ind)
        out.append((lines, sz, ind, sa, p.alignment, bullet, ls))
    return out


def tf_height(layout):
    h = 0.0
    for lines, sz, ind, sa, al, bu, ls in layout:
        for ln in lines:
            lsz = max([r[1] for r in ln], default=sz)
            h += lsz * LINE * ls * PX / 72
        h += sa
    if layout:
        h -= layout[-1][3]
    return h


def draw_tf(d, layout, x, y, w, h, anchor):
    th = tf_height(layout)
    yy = y + (h - th) / 2 if anchor == 3 else (y + h - th if anchor == 4 else y)
    for lines, sz, ind, sa, al, bu, ls in layout:
        first = True
        for ln in lines:
            lsz = max([r[1] for r in ln], default=sz)
            lw = sum(font(r[1], r[2]).getlength(r[0]) for r in ln)
            if al == 2:
                xx = x + ind + (w - ind - lw) / 2
            elif al == 3:
                xx = x + w - lw
            else:
                xx = x + ind
            if bu and first:
                d.text((x + ind - 0.2 * PX, yy), "•", font=font(lsz, False), fill="#0068B5")
            for t, s_, b_, c_ in ln:
                d.text((xx, yy + (lsz - s_) * PX / 72 * 0.8), t, font=font(s_, b_), fill=c_)
                xx += font(s_, b_).getlength(t)
            yy += lsz * LINE * ls * PX / 72
            first = False
        yy += sa


def ins(tf, side, default):
    v = getattr(tf, f"margin_{side}")
    return (v if v is not None else Emu(int(default * EMU))) / EMU * PX


def render(path, outdir):
    prs = Presentation(path)
    W, H = int(prs.slide_width / EMU * PX), int(prs.slide_height / EMU * PX)
    os.makedirs(outdir, exist_ok=True)
    issues = []
    for n, slide in enumerate(prs.slides, 1):
        im = Image.new("RGB", (W, H), "white")
        d = ImageDraw.Draw(im)
        for sh in slide.shapes:
            x, y = sh.left / EMU * PX, sh.top / EMU * PX
            w, h = sh.width / EMU * PX, sh.height / EMU * PX
            if x + w > W + 2 or y + h > H + 2 or x < -2 or y < -2:
                issues.append(f"slide {n}: shape '{sh.name}' extends off the slide")
            if sh.shape_type == MSO_SHAPE_TYPE.PICTURE:
                pic = Image.open(io.BytesIO(sh.image.blob)).convert("RGB").resize((max(1, int(w)), max(1, int(h))))
                im.paste(pic, (int(x), int(y)))
                continue
            if sh.shape_type == MSO_SHAPE_TYPE.LINE or hasattr(sh, "begin_x"):
                col = _rgb(sh.line.color, "#888888") if sh.line.color and sh.line.color.type else "#888888"
                bx, by = sh.begin_x / EMU * PX, sh.begin_y / EMU * PX
                ex, ey = sh.end_x / EMU * PX, sh.end_y / EMU * PX
                d.line([(bx, by), (ex, ey)], fill=col, width=max(1, int((sh.line.width or 12700) / 12700 * PX / 72)))
                continue
            if sh.has_table if hasattr(sh, "has_table") else False:
                tbl = sh.table
                yy = y
                for i, row in enumerate(tbl.rows):
                    rh = row.height / EMU * PX
                    need = 0
                    xx = x
                    lays = []
                    for j, col_ in enumerate(tbl.columns):
                        cw = col_.width / EMU * PX
                        c = tbl.cell(i, j)
                        tf = c.text_frame
                        ml, mr = c.margin_left / EMU * PX, c.margin_right / EMU * PX
                        mt, mb = c.margin_top / EMU * PX, c.margin_bottom / EMU * PX
                        lay = layout_tf(tf, cw - ml - mr)
                        need = max(need, tf_height(lay) + mt + mb)
                        lays.append((xx, cw, c, lay, ml, mr, mt, mb))
                        xx += cw
                    if need > rh + 1:
                        issues.append(f"slide {n}: table row {i} grows {rh / PX:.2f} -> {need / PX:.2f} in")
                        rh = need
                    for xx, cw, c, lay, ml, mr, mt, mb in lays:
                        f = rgb(c.fill) or "#FFFFFF"
                        d.rectangle([xx, yy, xx + cw, yy + rh], fill=f, outline="#C9D3DF")
                        draw_tf(d, lay, xx + ml, yy + mt, cw - ml - mr, rh - mt - mb, 3)
                    yy += rh
                if yy > y + h + 2:
                    issues.append(f"slide {n}: table '{sh.name}' ends at {yy / PX:.2f} in (box {(y + h) / PX:.2f})")
                if yy > H - 0.5 * PX:
                    issues.append(f"slide {n}: table '{sh.name}' reaches the footer ({yy / PX:.2f} in)")
                continue
            f = rgb(sh.fill) if hasattr(sh, "fill") else None
            if f:
                try:
                    rounded = sh.auto_shape_type == 5
                except Exception:
                    rounded = False
                lc = None
                try:
                    if sh.line.fill.type == 1:
                        lc = _rgb(sh.line.color, "#888888")
                except Exception:
                    pass
                if rounded:
                    d.rounded_rectangle([x, y, x + w, y + h], radius=min(w, h) * 0.06, fill=f, outline=lc, width=2)
                else:
                    d.rectangle([x, y, x + w, y + h], fill=f, outline=lc)
            if sh.has_text_frame and sh.text_frame.text.strip():
                tf = sh.text_frame
                ml, mr = ins(tf, "left", 0.1), ins(tf, "right", 0.1)
                mt, mb = ins(tf, "top", 0.05), ins(tf, "bottom", 0.05)
                lay = layout_tf(tf, w - ml - mr)
                th = tf_height(lay)
                if th > h - mt - mb + 1:
                    first = tf.text.strip().split("\n")[0][:50]
                    issues.append(f"slide {n}: text overflows by {(th - (h - mt - mb)) / PX:.2f} in: '{first}'")
                anchor = tf.vertical_anchor if tf.vertical_anchor is not None else 1
                draw_tf(d, lay, x + ml, y + mt, w - ml - mr, h - mt - mb, anchor)
        im.save(os.path.join(outdir, f"slide-{n:02d}.png"))
    return issues


if __name__ == "__main__":
    p = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "Kimi-K3-on-Xeon.pptx")
    iss = render(p, os.path.join(HERE, "preview"))
    print("\n".join(iss) if iss else "no overflow found")
