#!/usr/bin/env python3
"""Shared deck setup for the Bonsai B70 slide decks: the master, footer, palette and ternary-chip
mascot of 14_12_2026_ultralow_bit_inference_v3.pptx, shape helpers and native click animations."""
import copy
import os
import sys

from lxml import etree
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

HERE = os.path.dirname(os.path.abspath(__file__))
REF = os.path.join(HERE, "..", "..", "14_12_2026_ultralow_bit_inference_v3.pptx")

BLUE, DARK, MID, CYAN = "0071C5", "004A86", "0068B5", "00C7FD"
RED, CARD, NOTE, TXT, GRAY = "C8102E", "F2F4F7", "FFF6DB", "262626", "8C8C8C"
ORANGE, GREEN, YELLOW, LGRAY = "D96930", "8BAE46", "F6CB4B", "A6A6A6"
FOOTER = "Bonsai 2 27B decode megakernel, Intel Arc Pro B70"

# ---------------------------------------------------------------- deck setup
prs = Presentation(REF)
ref_slides = list(prs.slides)
MASCOT = next(s for s in ref_slides[2].shapes if s.name == "Group 26")._element
FOOT = next(s for s in ref_slides[1].shapes if s.name.startswith("Footer"))._element
LAYOUT = ref_slides[1].slide_layout
TITLE_LAYOUT, TITLE_SPS = ref_slides[0].slide_layout, [copy.deepcopy(sh._element) for sh in ref_slides[0].shapes]
END_LAYOUT = ref_slides[-1].slide_layout
sld_ids = prs.slides._sldIdLst
for sid in list(sld_ids):
    prs.part.drop_rel(sid.rId)
    sld_ids.remove(sid)


def new_slide(title, footer=None):
    s = prs.slides.add_slide(LAYOUT)
    s.shapes.title.text = title
    f = copy.deepcopy(FOOT)
    s.shapes._spTree.append(f)
    for t in f.iter(qn("a:t")):
        t.text = ""
    f.find(".//" + qn("a:t")).text = footer or FOOTER
    return s


def box(s, x, y, w, h, fill=None, text="", size=14, color=TXT, bold=False, font="Intel Clear", shape=MSO_SHAPE.RECTANGLE,
        align=PP_ALIGN.CENTER, line=None, anchor=MSO_ANCHOR.MIDDLE, name=None, dash=False, lw=1.5):
    sh = s.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        sh.name = name
    if fill:
        sh.fill.solid()
        sh.fill.fore_color.rgb = RGBColor.from_string(fill)
    else:
        sh.fill.background()
    if line:
        sh.line.color.rgb = RGBColor.from_string(line)
        sh.line.width = Pt(lw)
        if dash:
            ln = sh.line._get_or_add_ln()
            pd = etree.SubElement(ln, qn("a:prstDash"))
            pd.set("val", "dash")
    else:
        sh.line.fill.background()
    sh.shadow.inherit = False
    tf = sh.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    for m in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, m, Inches(0.05))
    lines = text if isinstance(text, list) else [text]
    for i, ln in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        runs = ln if isinstance(ln, list) else [(ln, {})]
        for rt, st in runs:
            r = p.add_run()
            r.text = rt
            r.font.size = Pt(st.get("size", size))
            r.font.bold = st.get("bold", bold)
            r.font.name = st.get("font", font)
            r.font.color.rgb = RGBColor.from_string(st.get("color", color))
    return sh


def mascot(s, x, y, scale=1.0, name="Mascot"):
    g = copy.deepcopy(MASCOT)
    s.shapes._spTree.append(g)
    xfrm = g.find(qn("p:grpSpPr")).find(qn("a:xfrm"))
    off, ext = xfrm.find(qn("a:off")), xfrm.find(qn("a:ext"))
    off.set("x", str(int(Inches(x))))
    off.set("y", str(int(Inches(y))))
    ext.set("cx", str(int(int(ext.get("cx")) * scale)))
    ext.set("cy", str(int(int(ext.get("cy")) * scale)))
    g.find(qn("p:nvGrpSpPr")).find(qn("p:cNvPr")).set("name", name)
    return g


def sid(sh):
    el = sh if isinstance(sh, etree._Element) else sh._element
    return int(el.find(".//" + qn("p:cNvPr")).get("id"))


def fix_ids(s):
    """Deep-copied groups duplicate shape ids: renumber everything uniquely."""
    n = 2
    for c in s.shapes._spTree.iter(qn("p:cNvPr")):
        c.set("id", str(n))
        n += 1


# ---------------------------------------------------------------- animations
P = "http://schemas.openxmlformats.org/presentationml/2006/main"


class Anim:
    """Click steps of effects; each effect = (shape, kind, delay_ms, dur_ms, arg)."""

    def __init__(self):
        self.steps, self.n = [], 2

    def step(self, *effects):
        self.steps.append(effects)

    def _id(self):
        self.n += 1
        return str(self.n)

    def _ctn(self, parent, **kw):
        c = etree.SubElement(parent, f"{{{P}}}cTn", id=self._id(), **kw)
        return c

    def _bhvr(self, parent, spid, dur, attrs=None, fill=None):
        b = etree.SubElement(parent, f"{{{P}}}cBhvr")
        kw = {"dur": str(dur)}
        if fill:
            kw["fill"] = fill
        c = self._ctn(b, **kw)
        if dur == 1:
            sc = etree.SubElement(c, f"{{{P}}}stCondLst")
            etree.SubElement(sc, f"{{{P}}}cond", delay="0")
        t = etree.SubElement(b, f"{{{P}}}tgtEl")
        etree.SubElement(t, f"{{{P}}}spTgt", spid=str(spid))
        if attrs:
            al = etree.SubElement(b, f"{{{P}}}attrNameLst")
            for a in attrs:
                etree.SubElement(al, f"{{{P}}}attrName").text = a
        return b

    def _visible(self, kids, spid):
        st = etree.SubElement(kids, f"{{{P}}}set")
        self._bhvr(st, spid, 1, ["style.visibility"], fill="hold")
        to = etree.SubElement(st, f"{{{P}}}to")
        etree.SubElement(to, f"{{{P}}}strVal", val="visible")

    def _effect(self, parent, spid, kind, delay, dur, arg, node):
        cls, pid, sub = {"fade": ("entr", "10", "0"), "wipe": ("entr", "22", "8"), "wipeup": ("entr", "22", "4"),
                         "pop": ("entr", "53", "16"), "appear": ("entr", "1", "0"), "path": ("path", "0", "0"),
                         "teeter": ("emph", "32", "0"), "pulse": ("emph", "26", "0")}[kind]
        par = etree.SubElement(parent, f"{{{P}}}par")
        c = self._ctn(par, presetID=pid, presetClass=cls, presetSubtype=sub, fill="hold", grpId="0", nodeType=node)
        sc = etree.SubElement(c, f"{{{P}}}stCondLst")
        etree.SubElement(sc, f"{{{P}}}cond", delay=str(delay))
        kids = etree.SubElement(c, f"{{{P}}}childTnLst")
        if cls == "entr":
            self._visible(kids, spid)
            if kind in ("fade", "wipe", "wipeup"):
                e = etree.SubElement(kids, f"{{{P}}}animEffect", transition="in",
                                     filter={"fade": "fade", "wipe": "wipe(left)", "wipeup": "wipe(down)"}[kind])
                self._bhvr(e, spid, dur)
            elif kind == "pop":
                for a in ("ppt_w", "ppt_h"):
                    an = etree.SubElement(kids, f"{{{P}}}anim", calcmode="lin", valueType="num")
                    self._bhvr(an, spid, dur, [a], fill="hold")
                    tl = etree.SubElement(an, f"{{{P}}}tavLst")
                    for tm, v in (("0", "0"), ("100000", "#" + a)):
                        tv = etree.SubElement(tl, f"{{{P}}}tav", tm=tm)
                        vv = etree.SubElement(tv, f"{{{P}}}val")
                        etree.SubElement(vv, f"{{{P}}}strVal", val=v)
                e = etree.SubElement(kids, f"{{{P}}}animEffect", transition="in", filter="fade")
                self._bhvr(e, spid, dur)
        elif cls == "path":
            m = etree.SubElement(kids, f"{{{P}}}animMotion", origin="layout", path=arg, pathEditMode="relative",
                                 ptsTypes="")
            self._bhvr(m, spid, dur, ["ppt_x", "ppt_y"], fill="hold")
        elif kind == "teeter":
            for i, by in enumerate((240000, -480000, 480000, -480000, 240000)):
                r = etree.SubElement(kids, f"{{{P}}}animRot", by=str(by))
                b = etree.SubElement(r, f"{{{P}}}cBhvr")
                cc = self._ctn(b, dur=str(dur // 5), fill="hold")
                s2 = etree.SubElement(cc, f"{{{P}}}stCondLst")
                etree.SubElement(s2, f"{{{P}}}cond", delay=str(i * (dur // 5)))
                t = etree.SubElement(b, f"{{{P}}}tgtEl")
                etree.SubElement(t, f"{{{P}}}spTgt", spid=str(spid))
                al = etree.SubElement(b, f"{{{P}}}attrNameLst")
                etree.SubElement(al, f"{{{P}}}attrName").text = "r"
        elif kind == "pulse":
            sc_ = etree.SubElement(kids, f"{{{P}}}animScale")
            b = etree.SubElement(sc_, f"{{{P}}}cBhvr")
            self._ctn(b, dur=str(dur), autoRev="1", fill="hold")
            t = etree.SubElement(b, f"{{{P}}}tgtEl")
            etree.SubElement(t, f"{{{P}}}spTgt", spid=str(spid))
            etree.SubElement(sc_, f"{{{P}}}by", x="112000", y="112000")

    def attach(self, slide):
        sld = slide._element
        tm = etree.SubElement(sld, f"{{{P}}}timing")
        tl = etree.SubElement(tm, f"{{{P}}}tnLst")
        root = etree.SubElement(tl, f"{{{P}}}par")
        rc = etree.SubElement(root, f"{{{P}}}cTn", id="1", dur="indefinite", restart="never", nodeType="tmRoot")
        rk = etree.SubElement(rc, f"{{{P}}}childTnLst")
        seq = etree.SubElement(rk, f"{{{P}}}seq", concurrent="1", nextAc="seek")
        mc = etree.SubElement(seq, f"{{{P}}}cTn", id="2", dur="indefinite", nodeType="mainSeq")
        mk = etree.SubElement(mc, f"{{{P}}}childTnLst")
        animated = []
        for effects in self.steps:
            outer = etree.SubElement(mk, f"{{{P}}}par")
            oc = self._ctn(outer, fill="hold")
            sc = etree.SubElement(oc, f"{{{P}}}stCondLst")
            etree.SubElement(sc, f"{{{P}}}cond", delay="indefinite")
            ok = etree.SubElement(oc, f"{{{P}}}childTnLst")
            inner = etree.SubElement(ok, f"{{{P}}}par")
            ic = self._ctn(inner, fill="hold")
            sc2 = etree.SubElement(ic, f"{{{P}}}stCondLst")
            etree.SubElement(sc2, f"{{{P}}}cond", delay="0")
            ik = etree.SubElement(ic, f"{{{P}}}childTnLst")
            for i, (sh, kind, delay, dur, *arg) in enumerate(effects):
                spid = sid(sh)
                self._effect(ik, spid, kind, delay, dur, arg[0] if arg else None,
                             "clickEffect" if i == 0 else "withEffect")
                el = sh if isinstance(sh, etree._Element) else sh._element
                if el.tag == qn("p:sp") and spid not in animated:
                    animated.append(spid)
        prev = etree.SubElement(seq, f"{{{P}}}prevCondLst")
        c = etree.SubElement(prev, f"{{{P}}}cond", evt="onPrev", delay="0")
        etree.SubElement(etree.SubElement(c, f"{{{P}}}tgtEl"), f"{{{P}}}sldTgt")
        nxt = etree.SubElement(seq, f"{{{P}}}nextCondLst")
        c = etree.SubElement(nxt, f"{{{P}}}cond", evt="onNext", delay="0")
        etree.SubElement(etree.SubElement(c, f"{{{P}}}tgtEl"), f"{{{P}}}sldTgt")
        bl = etree.SubElement(tm, f"{{{P}}}bldLst")
        for spid in animated:
            etree.SubElement(bl, f"{{{P}}}bldP", spid=str(spid), grpId="0", animBg="1")


def bubble(s, x, y, w, h, text, size=14, name="Bubble", tail=(-0.05, 0.85)):
    b = box(s, x, y, w, h, NOTE, text, size=size, color=DARK, shape=MSO_SHAPE.ROUNDED_RECTANGULAR_CALLOUT,
            font="Intel Clear", name=name)
    b.adjustments[0], b.adjustments[1] = tail
    return b


def line(s, x1, y1, x2, y2, color=GRAY, w=1.5):
    c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = RGBColor.from_string(color)
    c.line.width = Pt(w)
    return c


def tile(s, x, y, w, h, title, badge, col=BLUE):
    """Cartoon card: colored title tag on top, drawing area in between, green gain badge at the bottom."""
    p = box(s, x, y, w, h, CARD, "", shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    t = box(s, x + 0.12, y + 0.10, w - 0.24, 0.42, col, title, 13, "FFFFFF", True, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    b = box(s, x + 0.15, y + h - 0.58, w - 0.30, 0.46, "FFFFFF", badge, 12, GREEN, True, line=GREEN,
            shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    return p, t, b


def tbar(s, x, y, w_in, segs, h=0.42, label_size=11):
    """Stacked timeline bar: segs = [(ms, color, label)], w_in inches per ms."""
    out = []
    for ms, col, lab in segs:
        w = ms * w_in
        out.append(box(s, x, y, w, h, col, lab, size=label_size, color="FFFFFF", bold=True))
        x += w
    return out


def bare_slide(layout):
    s = prs.slides.add_slide(layout)
    for ph in list(s.placeholders):
        ph._element.getparent().remove(ph._element)
    return s



def title_and_end(line1, line2):
    """Title slide cloned from the reference's first slide (same placeholders), first; end slide last."""
    st = bare_slide(TITLE_LAYOUT)
    for el in TITLE_SPS:
        st.shapes._spTree.append(copy.deepcopy(el))
    runs = st.shapes.title.text_frame.paragraphs[0].runs
    runs[0].text, runs[1].text = line1, line2
    sld_ids.insert(0, sld_ids[-1])
    bare_slide(END_LAYOUT)


def notes(s, text):
    """Speaker notes: the detailed story behind the cartoon."""
    s.notes_slide.notes_text_frame.text = "\n".join(l.strip() for l in text.strip().splitlines())
