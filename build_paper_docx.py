"""Build a publication-ready, fully editable Microsoft Word (.docx) manuscript
for "Semantic-Aware Tunable Consistency in Distributed NoSQL Databases for AI Workloads"
with native Word OMML equations, formatted tables, Algorithm 1 pseudocode,
and embedded 300 DPI figures from `results/paper_figures/`.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Inches, Mm, Pt, RGBColor

ROOT = Path(__file__).resolve().parent
FIG_DIR = ROOT / "results" / "paper_figures"
OUT_DOCX = ROOT / "Semantic_Aware_Tunable_Consistency_Paper.docx"

M_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"
W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"


# ---------------------------------------------------------------------------
# Native Word OMML (Office Math Markup Language) Equation Compiler
# ---------------------------------------------------------------------------

def _m_el(tag: str, attrib: dict[str, str] | None = None) -> OxmlElement:
    el = OxmlElement(f"m:{tag}")
    if attrib:
        for k, v in attrib.items():
            el.set(qn(f"m:{k}"), v)
    return el


def _m_run(text: str, style: str | None = None) -> OxmlElement:
    """Create a native OMML math run (<m:r>) rendered in Cambria Math."""
    r = _m_el("r")
    if style is not None:
        rpr = _m_el("rPr")
        sty = _m_el("sty", {"val": style})
        rpr.append(sty)
        r.append(rpr)
    wrpr = OxmlElement("w:rPr")
    rfonts = OxmlElement("w:rFonts")
    rfonts.set(qn("w:ascii"), "Cambria Math")
    rfonts.set(qn("w:hAnsi"), "Cambria Math")
    wrpr.append(rfonts)
    r.append(wrpr)
    t = _m_el("t")
    t.text = text
    r.append(t)
    return r


def _m_box(elements: list[OxmlElement]) -> list[OxmlElement]:
    return elements if elements else [_m_run("")]


MATHCAL_MAP: dict[str, str] = {
    "A": "\U0001D49C",
    "B": "\u212C",
    "C": "\U0001D49E",
    "D": "\U0001D49F",
    "E": "\u2130",
    "F": "\u2131",
    "G": "\U0001D4A2",
    "H": "\u210B",
    "I": "\u2110",
    "J": "\U0001D4A5",
    "K": "\U0001D4A6",
    "L": "\u2112",
    "M": "\u2133",
    "N": "\U0001D4A9",
    "O": "\U0001D4AA",
    "P": "\U0001D4AB",
    "Q": "\U0001D4AC",
    "R": "\u211B",
    "S": "\U0001D4AE",
    "T": "\U0001D4AF",
    "U": "\U0001D4B0",
    "V": "\U0001D4B1",
    "W": "\U0001D4B2",
    "X": "\U0001D4B3",
    "Y": "\U0001D4B4",
    "Z": "\U0001D4B5",
}

MATHBB_MAP: dict[str, str] = {
    "R": "\u211D",
    "Z": "\u2124",
    "N": "\u2115",
    "I": "\U0001D540",
    "E": "\U0001D53C",
}

LATEX_SYMBOLS: dict[str, tuple[str, str | None]] = {
    "alpha": ("\u03B1", None),
    "beta": ("\u03B2", None),
    "gamma": ("\u03B3", None),
    "delta": ("\u03B4", None),
    "Delta": ("\u0394", "p"),
    "theta": ("\u03B8", None),
    "lambda": ("\u03BB", None),
    "pi": ("\u03C0", None),
    "sigma": ("\u03C3", None),
    "tau": ("\u03C4", None),
    "le": ("\u2264", "p"),
    "leq": ("\u2264", "p"),
    "ge": ("\u2265", "p"),
    "geq": ("\u2265", "p"),
    "neq": ("\u2260", "p"),
    "approx": ("\u2248", "p"),
    "in": ("\u2208", "p"),
    "notin": ("\u2209", "p"),
    "subseteq": ("\u2286", "p"),
    "subset": ("\u2282", "p"),
    "cup": ("\u222A", "p"),
    "cap": ("\u2229", "p"),
    "land": ("\u2227", "p"),
    "lor": ("\u2228", "p"),
    "forall": ("\u2200", "p"),
    "exists": ("\u2203", "p"),
    "to": ("\u2192", "p"),
    "rightarrow": ("\u2192", "p"),
    "leftarrow": ("\u2190", "p"),
    "prec": ("\u227A", "p"),
    "parallel": ("\u2225", "p"),
    "top": ("\u22A4", "p"),
    "emptyset": ("\u2205", "p"),
    "infty": ("\u221E", "p"),
    "cdot": ("\u22C5", "p"),
    "times": ("\u00D7", "p"),
    "pm": ("\u00B1", "p"),
    "dots": ("\u2026", "p"),
    "ldots": ("\u2026", "p"),
    "gt": (">", "p"),
    "lt": ("<", "p"),
    ",": ("\u2009", "p"),
    ";": ("\u2004", "p"),
    "quad": ("\u2003", "p"),
    "qquad": ("\u2003\u2003", "p"),
    "!": ("", "p"),
    "_": ("_", "p"),
    "{": ("{", "p"),
    "}": ("}", "p"),
    "%": ("%", "p"),
}

BIG_DELIM_CMDS = {"big", "Big", "bigg", "Bigg", "bigl", "bigr", "Bigl", "Bigr"}


class _LatexParser:
    """Recursive-descent parser converting LaTeX math into native Word OMML."""

    def __init__(self, src: str, style: str | None = None) -> None:
        self.src = src.strip()
        self.n = len(self.src)
        self.pos = 0
        self.default_style = style

    def _skip_ws(self) -> None:
        while self.pos < self.n and self.src[self.pos].isspace():
            self.pos += 1

    def _peek(self, s: str) -> bool:
        return self.src.startswith(s, self.pos)

    def _read_braced(self) -> str:
        self._skip_ws()
        if self.pos >= self.n:
            return ""
        if self.src[self.pos] != "{":
            if self.src[self.pos] == "\\":
                cmd = self._read_cmd()
                if self.pos < self.n and self.src[self.pos] == "{":
                    arg = self._read_braced()
                    return f"\\{cmd}{{{arg}}}"
                return f"\\{cmd}"
            ch = self.src[self.pos]
            self.pos += 1
            return ch
        depth = 0
        start = self.pos + 1
        while self.pos < self.n:
            ch = self.src[self.pos]
            if ch == "\\" and self.pos + 1 < self.n:
                self.pos += 2
                continue
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    end = self.pos
                    self.pos += 1
                    return self.src[start:end]
            self.pos += 1
        return self.src[start:]

    def _read_cmd(self) -> str:
        # Assumes self.src[self.pos] == '\\'
        self.pos += 1
        if self.pos >= self.n:
            return ""
        if not self.src[self.pos].isalpha():
            ch = self.src[self.pos]
            self.pos += 1
            return ch
        start = self.pos
        while self.pos < self.n and self.src[self.pos].isalpha():
            self.pos += 1
        return self.src[start:self.pos]

    def _read_delim_char(self) -> str:
        self._skip_ws()
        if self.pos >= self.n:
            return ""
        if self._peek("\\{"):
            self.pos += 2
            return "{"
        if self._peek("\\}"):
            self.pos += 2
            return "}"
        if self._peek("\\|"):
            self.pos += 2
            return "\u2016"
        if self._peek("\\lfloor"):
            self.pos += 7
            return "\u230A"
        if self._peek("\\rfloor"):
            self.pos += 7
            return "\u230B"
        if self._peek("\\lceil"):
            self.pos += 6
            return "\u2308"
        if self._peek("\\rceil"):
            self.pos += 6
            return "\u2309"
        ch = self.src[self.pos]
        self.pos += 1
        return "" if ch == "." else ch

    def parse(self) -> list[OxmlElement]:
        out: list[OxmlElement] = []
        while self.pos < self.n:
            ch = self.src[self.pos]
            if ch.isspace():
                self.pos += 1
                continue

            atom = self._parse_atom()
            if not atom:
                continue

            # Check for attached _sub and/or ^sup in either order
            sub_tex: str | None = None
            sup_tex: str | None = None
            while True:
                self._skip_ws()
                if self.pos < self.n and self.src[self.pos] == "_" and sub_tex is None:
                    self.pos += 1
                    sub_tex = self._read_braced()
                elif self.pos < self.n and self.src[self.pos] == "^" and sup_tex is None:
                    self.pos += 1
                    sup_tex = self._read_braced()
                else:
                    break

            if sub_tex is not None and sup_tex is not None:
                ss = _m_el("sSubSup")
                e_el = _m_el("e")
                for el in atom:
                    e_el.append(el)
                sub_el = _m_el("sub")
                for el in _LatexParser(sub_tex, self.default_style).parse():
                    sub_el.append(el)
                sup_el = _m_el("sup")
                for el in _LatexParser(sup_tex, self.default_style).parse():
                    sup_el.append(el)
                ss.extend([e_el, sub_el, sup_el])
                out.append(ss)
            elif sub_tex is not None:
                ss = _m_el("sSub")
                e_el = _m_el("e")
                for el in atom:
                    e_el.append(el)
                sub_el = _m_el("sub")
                for el in _LatexParser(sub_tex, self.default_style).parse():
                    sub_el.append(el)
                ss.extend([e_el, sub_el])
                out.append(ss)
            elif sup_tex is not None:
                ss = _m_el("sSup")
                e_el = _m_el("e")
                for el in atom:
                    e_el.append(el)
                sup_el = _m_el("sup")
                for el in _LatexParser(sup_tex, self.default_style).parse():
                    sup_el.append(el)
                ss.extend([e_el, sup_el])
                out.append(ss)
            else:
                out.extend(atom)
        return out

    def _parse_atom(self) -> list[OxmlElement]:
        ch = self.src[self.pos]
        if ch == "{":
            inner = self._read_braced()
            return _LatexParser(inner, self.default_style).parse()

        if ch != "\\":
            self.pos += 1
            if ch.isdigit() or ch in "+-=<>()[]|,.:;!?/@*":
                return [_m_run(ch, "p" if self.default_style is None else self.default_style)]
            return [_m_run(ch, self.default_style)]

        cmd = self._read_cmd()

        if cmd in BIG_DELIM_CMDS:
            delim = self._read_delim_char()
            return [_m_run(delim, "p")] if delim else []

        if cmd == "left":
            beg = self._read_delim_char()
            # Scan until matching \right at depth 0
            depth = 1
            start = self.pos
            end = self.n
            end_delim = ""
            while self.pos < self.n:
                if self._peek("\\left"):
                    depth += 1
                    self.pos += 5
                    self._read_delim_char()
                elif self._peek("\\right"):
                    depth -= 1
                    if depth == 0:
                        end = self.pos
                        self.pos += 6
                        end_delim = self._read_delim_char()
                        break
                    self.pos += 6
                    self._read_delim_char()
                else:
                    self.pos += 1
            inner_tex = self.src[start:end]
            d_el = _m_el("d")
            dpr = _m_el("dPr")
            dpr.append(_m_el("begChr", {"val": beg}))
            dpr.append(_m_el("endChr", {"val": end_delim}))
            d_el.append(dpr)
            e_el = _m_el("e")
            for el in _LatexParser(inner_tex, self.default_style).parse():
                e_el.append(el)
            d_el.append(e_el)
            return [d_el]

        if cmd == "begin":
            env = self._read_braced().strip()
            end_tag = f"\\end{{{env}}}"
            idx = self.src.find(end_tag, self.pos)
            if idx == -1:
                body = self.src[self.pos :]
                self.pos = self.n
            else:
                body = self.src[self.pos : idx]
                self.pos = idx + len(end_tag)
            if env == "cases":
                return [self._build_cases(body)]
            return _LatexParser(body, self.default_style).parse()

        if cmd == "frac":
            num_tex = self._read_braced()
            den_tex = self._read_braced()
            f_el = _m_el("f")
            num_el = _m_el("num")
            for el in _LatexParser(num_tex, self.default_style).parse():
                num_el.append(el)
            den_el = _m_el("den")
            for el in _LatexParser(den_tex, self.default_style).parse():
                den_el.append(el)
            f_el.extend([num_el, den_el])
            return [f_el]

        if cmd == "sqrt":
            body_tex = self._read_braced()
            rad = _m_el("rad")
            rpr = _m_el("radPr")
            rpr.append(_m_el("degHide", {"val": "1"}))
            rad.append(rpr)
            rad.append(_m_el("deg"))
            e_el = _m_el("e")
            for el in _LatexParser(body_tex, self.default_style).parse():
                e_el.append(el)
            rad.append(e_el)
            return [rad]

        if cmd in ("hat", "tilde", "bar"):
            acc_char = {"hat": "\u0302", "tilde": "\u0303", "bar": "\u0304"}[cmd]
            body_tex = self._read_braced()
            acc = _m_el("acc")
            apr = _m_el("accPr")
            apr.append(_m_el("chr", {"val": acc_char}))
            acc.append(apr)
            e_el = _m_el("e")
            for el in _LatexParser(body_tex, self.default_style).parse():
                e_el.append(el)
            acc.append(e_el)
            return [acc]

        if cmd in ("text", "mathrm", "operatorname"):
            txt = self._read_braced()
            txt = txt.replace("\\_", "_")
            return [_m_run(txt, "p")]

        if cmd == "mathbf":
            body_tex = self._read_braced()
            return _LatexParser(body_tex, style="b").parse()

        if cmd == "boldsymbol":
            body_tex = self._read_braced()
            return _LatexParser(body_tex, style="bi").parse()

        if cmd == "mathcal":
            txt = self._read_braced().strip()
            mapped = "".join(MATHCAL_MAP.get(c, c) for c in txt)
            return [_m_run(mapped, "p")]

        if cmd == "mathbb":
            txt = self._read_braced().strip()
            mapped = "".join(MATHBB_MAP.get(c, c) for c in txt)
            return [_m_run(mapped, "p")]

        if cmd == "sum":
            sub_tex = None
            sup_tex = None
            while True:
                self._skip_ws()
                if self.pos < self.n and self.src[self.pos] == "_" and sub_tex is None:
                    self.pos += 1
                    sub_tex = self._read_braced()
                elif self.pos < self.n and self.src[self.pos] == "^" and sup_tex is None:
                    self.pos += 1
                    sup_tex = self._read_braced()
                else:
                    break
            e_tex = self._read_braced() if self.pos < self.n else ""
            nary = _m_el("nary")
            npr = _m_el("naryPr")
            npr.append(_m_el("chr", {"val": "\u2211"}))
            npr.append(_m_el("limLoc", {"val": "undOvr"}))
            nary.append(npr)
            sub_el = _m_el("sub")
            if sub_tex:
                for el in _LatexParser(sub_tex, self.default_style).parse():
                    sub_el.append(el)
            sup_el = _m_el("sup")
            if sup_tex:
                for el in _LatexParser(sup_tex, self.default_style).parse():
                    sup_el.append(el)
            e_el = _m_el("e")
            if e_tex:
                for el in _LatexParser(e_tex, self.default_style).parse():
                    e_el.append(el)
            nary.extend([sub_el, sup_el, e_el])
            return [nary]

        if cmd in ("max", "min", "arg"):
            op_label = cmd
            if cmd == "arg":
                self._skip_ws()
                if self._peek("\\max"):
                    self.pos += 4
                    op_label = "arg\u2009max"
                elif self._peek("\\min"):
                    self.pos += 4
                    op_label = "arg\u2009min"
            self._skip_ws()
            if self.pos < self.n and self.src[self.pos] == "_":
                self.pos += 1
                lim_tex = self._read_braced()
                lim_low = _m_el("limLow")
                e_el = _m_el("e")
                e_el.append(_m_run(op_label, "p"))
                lim_el = _m_el("lim")
                for el in _LatexParser(lim_tex, self.default_style).parse():
                    lim_el.append(el)
                lim_low.extend([e_el, lim_el])
                return [lim_low]
            return [_m_run(op_label, "p")]

        if cmd in LATEX_SYMBOLS:
            sym, sty = LATEX_SYMBOLS[cmd]
            return [_m_run(sym, sty if sty is not None else self.default_style)] if sym else []

        return [_m_run(cmd, "p")]

    def _build_cases(self, body: str) -> OxmlElement:
        rows_raw = [r.strip() for r in re.split(r"\\\\(?:\[[^\]]*\])?", body) if r.strip()]
        d_el = _m_el("d")
        dpr = _m_el("dPr")
        dpr.append(_m_el("begChr", {"val": "{"}))
        dpr.append(_m_el("endChr", {"val": ""}))
        d_el.append(dpr)

        e_outer = _m_el("e")
        m_el = _m_el("m")
        mpr = _m_el("mPr")
        mcs = _m_el("mcs")
        mc = _m_el("mc")
        mcpr = _m_el("mcPr")
        mcpr.append(_m_el("count", {"val": "2"}))
        mcpr.append(_m_el("mcJc", {"val": "left"}))
        mc.append(mcpr)
        mcs.append(mc)
        mpr.append(mcs)
        m_el.append(mpr)

        for row_str in rows_raw:
            parts = row_str.split("&", 1)
            col1 = parts[0].strip()
            col2 = parts[1].strip() if len(parts) > 1 else ""
            mr = _m_el("mr")
            for col_tex in (col1, col2):
                ce = _m_el("e")
                for el in _LatexParser(col_tex, self.default_style).parse():
                    ce.append(el)
                mr.append(ce)
            m_el.append(mr)

        e_outer.append(m_el)
        d_el.append(e_outer)
        return d_el


def build_omath(latex: str, display: bool = False) -> OxmlElement:
    omath = _m_el("oMath")
    for el in _LatexParser(latex).parse():
        omath.append(el)
    if display:
        para = _m_el("oMathPara")
        para.append(omath)
        return para
    return omath


# ---------------------------------------------------------------------------
# Document Styling, Tables, Figures, and Rich Text Helpers
# ---------------------------------------------------------------------------

def set_run_font(run: Any, size_pt: float = 12.0, bold: bool = False, italic: bool = False, color: RGBColor | None = None) -> None:
    run.font.name = "Times New Roman"
    run.font.size = Pt(size_pt)
    run.bold = bold
    run.italic = italic
    if color is not None:
        run.font.color.rgb = color
    rpr = run._r.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    rfonts.set(qn("w:ascii"), "Times New Roman")
    rfonts.set(qn("w:hAnsi"), "Times New Roman")
    rfonts.set(qn("w:cs"), "Times New Roman")
    rfonts.set(qn("w:eastAsia"), "Times New Roman")


TOKEN_RE = re.compile(
    r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`|\$[^$]+\$)"
)


def append_rich_text(p: Any, text: str, size_pt: float = 12.0, base_bold: bool = False, base_italic: bool = False) -> None:
    """Parse **bold**, *italic*, `code`, and inline $LaTeX$ into Word runs & OMML."""
    pos = 0
    for m in TOKEN_RE.finditer(text):
        if m.start() > pos:
            r = p.add_run(text[pos : m.start()])
            set_run_font(r, size_pt=size_pt, bold=base_bold, italic=base_italic)
        tok = m.group(0)
        if tok.startswith("**") and tok.endswith("**"):
            inner = tok[2:-2]
            if "$" in inner:
                append_rich_text(p, inner, size_pt=size_pt, base_bold=True, base_italic=base_italic)
            else:
                r = p.add_run(inner)
                set_run_font(r, size_pt=size_pt, bold=True, italic=base_italic)
        elif tok.startswith("*") and tok.endswith("*"):
            inner = tok[1:-1]
            if "$" in inner:
                append_rich_text(p, inner, size_pt=size_pt, base_bold=base_bold, base_italic=True)
            else:
                r = p.add_run(inner)
                set_run_font(r, size_pt=size_pt, bold=base_bold, italic=True)
        elif tok.startswith("`") and tok.endswith("`"):
            r = p.add_run(tok[1:-1])
            set_run_font(r, size_pt=size_pt, bold=base_bold, italic=base_italic)
        elif tok.startswith("$") and tok.endswith("$"):
            omath = build_omath(tok[1:-1], display=False)
            p._p.append(omath)
        pos = m.end()

    if pos < len(text):
        r = p.add_run(text[pos:])
        set_run_font(r, size_pt=size_pt, bold=base_bold, italic=base_italic)


def add_body_paragraph(doc: Document, text: str, first_line_indent: bool = True, space_after_pt: float = 4.0) -> Any:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    pf = p.paragraph_format
    pf.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
    pf.space_before = Pt(0)
    pf.space_after = Pt(space_after_pt)
    pf.first_line_indent = Inches(0.5) if first_line_indent else Inches(0.0)
    append_rich_text(p, text, size_pt=12.0)
    return p


def add_list_item(doc: Document, text: str, prefix: str = "\u2022 ", indent_in: float = 0.35) -> Any:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    pf = p.paragraph_format
    pf.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
    pf.space_before = Pt(0)
    pf.space_after = Pt(3.0)
    pf.left_indent = Inches(indent_in)
    pf.first_line_indent = Inches(-0.18)
    r_pre = p.add_run(prefix)
    set_run_font(r_pre, size_pt=12.0, bold=prefix[0].isdigit())
    append_rich_text(p, text, size_pt=12.0)
    return p


def add_display_equation(doc: Document, latex: str, eq_number: str | None = None) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pf = p.paragraph_format
    pf.line_spacing_rule = WD_LINE_SPACING.SINGLE
    pf.space_before = Pt(6)
    pf.space_after = Pt(6)
    pf.first_line_indent = Inches(0)
    p._p.append(build_omath(latex, display=True))
    if eq_number:
        r_num = p.add_run(f"    ({eq_number})")
        set_run_font(r_num, size_pt=12.0)


def add_section_heading(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    pf = p.paragraph_format
    pf.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
    pf.space_before = Pt(14)
    pf.space_after = Pt(6)
    pf.first_line_indent = Inches(0)
    pf.keep_with_next = True
    r = p.add_run(text)
    set_run_font(r, size_pt=14.0, bold=True)


def add_subsection_heading(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    pf = p.paragraph_format
    pf.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
    pf.space_before = Pt(10)
    pf.space_after = Pt(4)
    pf.first_line_indent = Inches(0)
    pf.keep_with_next = True
    r = p.add_run(text)
    set_run_font(r, size_pt=12.0, bold=True)


def add_subsubsection_heading(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    pf = p.paragraph_format
    pf.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
    pf.space_before = Pt(8)
    pf.space_after = Pt(3)
    pf.first_line_indent = Inches(0)
    pf.keep_with_next = True
    r = p.add_run(text)
    set_run_font(r, size_pt=12.0, bold=True, italic=True)


def add_page_number_footer(section: Any) -> None:
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pf = p.paragraph_format
    pf.first_line_indent = Inches(0)
    r1 = p.add_run()
    set_run_font(r1, size_pt=11.0)
    fld_begin = parse_xml(r'<w:fldChar %s w:fldCharType="begin"/>' % nsdecls("w"))
    instr = parse_xml(r'<w:instrText %s xml:space="preserve"> PAGE </w:instrText>' % nsdecls("w"))
    fld_sep = parse_xml(r'<w:fldChar %s w:fldCharType="separate"/>' % nsdecls("w"))
    fld_end = parse_xml(r'<w:fldChar %s w:fldCharType="end"/>' % nsdecls("w"))
    r1._r.append(fld_begin)
    r1._r.append(instr)
    r1._r.append(fld_sep)
    r1._r.append(fld_end)


def set_cell_shading(cell: Any, fill_hex: str) -> None:
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shd)


def set_cell_margins(cell: Any, top: int = 60, bottom: int = 60, left: int = 80, right: int = 80) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_mar = OxmlElement("w:tcMar")
    for side, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tc_mar.append(node)
    tc_pr.append(tc_mar)


def set_booktabs_borders(table: Any) -> None:
    tbl_pr = table._tbl.tblPr
    borders = parse_xml(
        f"""
        <w:tblBorders {nsdecls("w")}>
            <w:top w:val="single" w:sz="10" w:space="0" w:color="000000"/>
            <w:bottom w:val="single" w:sz="10" w:space="0" w:color="000000"/>
            <w:insideH w:val="single" w:sz="4" w:space="0" w:color="D0D0D0"/>
            <w:left w:val="none"/>
            <w:right w:val="none"/>
            <w:insideV w:val="none"/>
        </w:tblBorders>
        """
    )
    tbl_pr.append(borders)


def add_academic_table(
    doc: Document,
    caption: str,
    headers: list[str],
    rows: list[list[str]],
    col_widths_cm: list[float],
    alignments: list[WD_ALIGN_PARAGRAPH],
    font_size_pt: float = 9.5,
    keep_all_rows_together: bool = True,
) -> None:
    cap_p = doc.add_paragraph()
    cap_p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    cpf = cap_p.paragraph_format
    cpf.line_spacing_rule = WD_LINE_SPACING.SINGLE
    cpf.space_before = Pt(10)
    cpf.space_after = Pt(4)
    cpf.first_line_indent = Inches(0)
    cpf.keep_with_next = True
    append_rich_text(cap_p, caption, size_pt=10.5, base_bold=True)

    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    set_booktabs_borders(table)

    # Header row
    hdr_row = table.rows[0]
    hdr_trPr = hdr_row._tr.get_or_add_trPr()
    hdr_trPr.append(OxmlElement("w:tblHeader"))
    hdr_trPr.append(OxmlElement("w:cantSplit"))

    for c_idx, h_text in enumerate(headers):
        cell = hdr_row.cells[c_idx]
        cell.width = Cm(col_widths_cm[c_idx])
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        set_cell_shading(cell, "ECEFF4")
        set_cell_margins(cell, top=75, bottom=75, left=65, right=65)
        cp = cell.paragraphs[0]
        cp.alignment = alignments[c_idx]
        cp.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
        cp.paragraph_format.space_before = Pt(0)
        cp.paragraph_format.space_after = Pt(0)
        cp.paragraph_format.first_line_indent = Inches(0)
        if keep_all_rows_together:
            cp.paragraph_format.keep_with_next = True
        append_rich_text(cp, h_text, size_pt=font_size_pt, base_bold=True)

    # Data rows
    for r_idx, row_data in enumerate(rows):
        row = table.rows[r_idx + 1]
        trPr = row._tr.get_or_add_trPr()
        trPr.append(OxmlElement("w:cantSplit"))
        bg = "F8FAFC" if r_idx % 2 == 1 else None
        is_last = r_idx == len(rows) - 1

        for c_idx, val in enumerate(row_data):
            cell = row.cells[c_idx]
            cell.width = Cm(col_widths_cm[c_idx])
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            if bg:
                set_cell_shading(cell, bg)
            set_cell_margins(cell, top=55, bottom=55, left=65, right=65)
            cp = cell.paragraphs[0]
            cp.alignment = alignments[c_idx]
            cp.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
            cp.paragraph_format.space_before = Pt(0)
            cp.paragraph_format.space_after = Pt(0)
            cp.paragraph_format.first_line_indent = Inches(0)
            if keep_all_rows_together and not is_last:
                cp.paragraph_format.keep_with_next = True
            append_rich_text(cp, val, size_pt=font_size_pt)

    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_before = Pt(0)
    spacer.paragraph_format.space_after = Pt(4)
    spacer.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE


def add_algorithm_block(doc: Document, title: str, lines: list[tuple[int, str]]) -> None:
    """Render Algorithm 1 as a bordered, non-splitting pseudocode block."""
    table = doc.add_table(rows=2, cols=1)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False

    tbl_pr = table._tbl.tblPr
    tbl_pr.append(
        parse_xml(
            f"""
            <w:tblBorders {nsdecls("w")}>
                <w:top w:val="single" w:sz="12" w:space="0" w:color="000000"/>
                <w:bottom w:val="single" w:sz="12" w:space="0" w:color="000000"/>
                <w:insideH w:val="single" w:sz="6" w:space="0" w:color="000000"/>
                <w:left w:val="none"/>
                <w:right w:val="none"/>
            </w:tblBorders>
            """
        )
    )

    # Row 0: Algorithm Title
    r0 = table.rows[0]
    r0._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
    c0 = r0.cells[0]
    c0.width = Cm(15.92)
    set_cell_shading(c0, "F2F4F8")
    set_cell_margins(c0, top=70, bottom=70, left=100, right=100)
    p0 = c0.paragraphs[0]
    p0.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p0.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
    p0.paragraph_format.space_before = Pt(0)
    p0.paragraph_format.space_after = Pt(0)
    p0.paragraph_format.first_line_indent = Inches(0)
    p0.paragraph_format.keep_with_next = True
    append_rich_text(p0, title, size_pt=11.0, base_bold=True)

    # Row 1: Algorithm Body
    r1 = table.rows[1]
    r1._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
    c1 = r1.cells[0]
    c1.width = Cm(15.92)
    set_cell_margins(c1, top=80, bottom=80, left=100, right=100)

    for idx, (indent_lvl, line_text) in enumerate(lines):
        lp = c1.paragraphs[0] if idx == 0 else c1.add_paragraph()
        lp.alignment = WD_ALIGN_PARAGRAPH.LEFT
        lpf = lp.paragraph_format
        lpf.line_spacing_rule = WD_LINE_SPACING.MULTIPLE
        lpf.line_spacing = 1.25
        lpf.space_before = Pt(1.5)
        lpf.space_after = Pt(1.5)
        lpf.left_indent = Inches(0.25 * indent_lvl)
        lpf.first_line_indent = Inches(0)
        if idx < len(lines) - 1:
            lpf.keep_with_next = True
        append_rich_text(lp, line_text, size_pt=10.5)

    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_before = Pt(0)
    spacer.paragraph_format.space_after = Pt(4)
    spacer.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE


def add_figure_block(doc: Document, filename: str, caption: str, width_inches: float = 6.0) -> None:
    img_path = FIG_DIR / filename
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pf = p_img.paragraph_format
    pf.line_spacing_rule = WD_LINE_SPACING.SINGLE
    pf.space_before = Pt(8)
    pf.space_after = Pt(4)
    pf.first_line_indent = Inches(0)
    pf.keep_with_next = True

    if img_path.exists():
        run_img = p_img.add_run()
        run_img.add_picture(str(img_path), width=Inches(width_inches))
    else:
        r_miss = p_img.add_run(f"[Figure file not found at {img_path}]")
        set_run_font(r_miss, size_pt=10.5, italic=True)

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    cpf = p_cap.paragraph_format
    cpf.line_spacing_rule = WD_LINE_SPACING.SINGLE
    cpf.space_before = Pt(0)
    cpf.space_after = Pt(8)
    cpf.first_line_indent = Inches(0)
    append_rich_text(p_cap, caption, size_pt=10.5)


# ---------------------------------------------------------------------------
# Complete Paper Content Assembly
# ---------------------------------------------------------------------------

def build_document() -> None:
    doc = Document()

    # Configure A4 page size and 2.54 cm margins on all sides
    section = doc.sections[0]
    section.orientation = WD_ORIENT.PORTRAIT
    section.page_width = Mm(210)
    section.page_height = Mm(297)
    section.top_margin = Cm(2.54)
    section.bottom_margin = Cm(2.54)
    section.left_margin = Cm(2.54)
    section.right_margin = Cm(2.54)
    add_page_number_footer(section)

    # Set Normal style to Times New Roman 12 pt, 1.5 spacing, Justified
    normal_style = doc.styles["Normal"]
    normal_style.font.name = "Times New Roman"
    normal_style.font.size = Pt(12)
    normal_rpr = normal_style.element.get_or_add_rPr()
    normal_rfonts = normal_rpr.find(qn("w:rFonts"))
    if normal_rfonts is None:
        normal_rfonts = OxmlElement("w:rFonts")
        normal_rpr.insert(0, normal_rfonts)
    normal_rfonts.set(qn("w:ascii"), "Times New Roman")
    normal_rfonts.set(qn("w:hAnsi"), "Times New Roman")
    normal_rfonts.set(qn("w:cs"), "Times New Roman")
    normal_rfonts.set(qn("w:eastAsia"), "Times New Roman")

    # Main Title (16 pt, bold, centered)
    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
    p_title.paragraph_format.space_before = Pt(0)
    p_title.paragraph_format.space_after = Pt(14)
    p_title.paragraph_format.first_line_indent = Inches(0)
    r_title = p_title.add_run(
        "Semantic-Aware Tunable Consistency in Distributed NoSQL Databases for AI Workloads"
    )
    set_run_font(r_title, size_pt=16.0, bold=True)

    # Abstract
    add_section_heading(doc, "Abstract")
    add_body_paragraph(
        doc,
        "Retrieval-Augmented Generation (RAG) and enterprise AI assistants increasingly rely on distributed, "
        "vector-capable NoSQL databases that expose per-query tunable consistency levels (`Eventually`, `Session`, "
        "`Bounded`, and `Strong`). Selecting a single static consistency level across heterogeneous AI workloads "
        "creates a fundamental operational dilemma: enforcing `Strong` consistency across all queries inflates tail "
        "retrieval latency under concurrent writes—while still failing to prevent stale authorization leaks when "
        "access control lists (ACLs) are revoked in external identity providers—whereas relaxing consistency to "
        "`Bounded` or `Eventually` risks injecting outdated facts, deleted records, or unauthorized context into "
        "Large Language Model (LLM) prompts. We present a semantic-aware hybrid consistency control framework for "
        "distributed AI retrieval pipelines. Our architecture classifies incoming requests and their document "
        "dependencies into four ascending sensitivity tiers ($C_0$–$C_3$) under a *strictest-dependency-wins* "
        "composition rule, combining three synergistic layers: (1) a deterministic **Safety Rule Engine** that prunes "
        "inadmissible consistency levels prior to retrieval and escalates security-sensitive or revocation-involved "
        "queries to $C_3$ (`Strong`); (2) a constrained **Disjoint LinUCB** contextual bandit with rank-1 "
        "Sherman–Morrison inverse covariance updates that learns online to select the lowest-latency admissible "
        "consistency level for the current workload context; and (3) an authoritative **Post-Retrieval Validator** "
        "that verifies ACL permissions, monotonic document versions, deletion flags, and SHA-256 embedding hashes "
        "against a low-latency metadata registry prior to LLM context assembly. We evaluate the framework through "
        "both controlled Common Random Numbers (CRN) distributed simulations and a live concurrent prototype built "
        "on **Milvus 3.0.7** with 384-dimensional `all-MiniLM-L6-v2` neural embeddings across 1,800 live queries "
        "per policy under sustained write contention ($10$ and $25\\text{ writes/s}$). Across all live trials, our "
        "hybrid controller achieves zero ACL security breaches, zero version/hash integrity breaches, and zero hard "
        "freshness aborts while reducing mean retrieval latency by $52.1\\%$–$59.4\\%$ and P95 latency by over "
        "$91\\%$ compared to static rule-based mapping.",
        first_line_indent=False,
    )

    # Section 1
    add_section_heading(doc, "1. Introduction")
    add_body_paragraph(
        doc,
        "Modern enterprise AI applications—spanning conversational copilots, automated compliance auditors, "
        "real-time commerce assistants, and operational decision-support agents—depend on Retrieval-Augmented "
        "Generation (RAG) to ground Large Language Model (LLM) outputs in proprietary, continuously evolving "
        "knowledge bases. To support low-latency approximate nearest neighbor (ANN) search alongside scalar metadata "
        "filtering at scale, production RAG stacks increasingly deploy distributed vector-enabled NoSQL databases "
        "such as Milvus, Qdrant, Weaviate, and Cassandra/Dynamo-style hybrid stores. Following the PACELC principle, "
        "these systems expose per-query **tunable consistency** knobs—typically spanning `Eventually`, `Session`, "
        "`Bounded` (bounded staleness), and `Strong` (linearizable/quorum snapshot) reads—allowing clients to trade "
        "replication synchronization delay against data freshness on individual requests.",
    )
    add_body_paragraph(
        doc,
        "Despite the availability of per-query consistency controls, real-world RAG pipelines commonly default to "
        "a static, workload-agnostic configuration—either locking every query to `Strong` consistency or leaving "
        "the database at its default `Bounded`/`Eventually` setting. Neither static extreme is well suited for "
        "heterogeneous enterprise AI workloads:",
    )
    add_list_item(
        doc,
        "**The Cost and Incompleteness of Uniform `Strong` Consistency:** Forcing `Strong` consistency on static "
        "background documentation or archival knowledge ($C_0$) pays unnecessary synchronization and `timetick` "
        "barrier overhead on every retrieval. More critically, database-level `Strong` consistency only serializes "
        "storage mutations *inside* the vector database; when user permissions are revoked in an external Identity "
        "Provider (IdP) or authoritative ACL service, a `Strong` vector search still returns chunks whose "
        "authorization was revoked milliseconds earlier unless paired with authoritative post-retrieval verification.",
        prefix="1. ",
    )
    add_list_item(
        doc,
        "**The Hallucination and Compliance Risk of Uniform Weak Consistency:** Conversely, serving dynamic "
        "operational data ($C_2$, such as live inventory, pricing, or incident status) or access-controlled "
        "records ($C_3$) under `Eventually` or `Bounded` consistency exposes the LLM to replication visibility lag. "
        "Retrieving superseded document versions, logically deleted chunks, or stale embeddings silently corrupts "
        "grounded generation—producing confident yet factually obsolete or unauthorized responses that cannot be "
        "retracted once emitted to end users.",
        prefix="2. ",
    )
    add_list_item(
        doc,
        "**The Pitfalls of Static Heuristics and Unconstrained Learning:** Rule-only mappings that assign a fixed "
        "consistency level per document class (e.g., mapping internal documentation $C_1$ statically to `Session`) "
        "fail to adapt to fluctuating write contention and can trigger severe tail-latency spikes when session-level "
        "`guarantee_timestamp` barriers collide with frequent writes. Meanwhile, unconstrained reinforcement "
        "learning or contextual bandits explore unsafe arms (`Eventually` or `Session`) on security-critical or "
        "hard-freshness queries, causing unacceptable safety violations during online learning.",
        prefix="3. ",
    )
    add_body_paragraph(
        doc,
        "To resolve these tensions, we propose a **semantic-aware hybrid consistency control framework** that "
        "decouples *hard safety and freshness invariants* from *online latency–quality optimization*. Rather than "
        "treating consistency tuning as either a rigid rule table or an unconstrained bandit problem, our "
        "architecture introduces a four-tier semantic sensitivity taxonomy ($C_0$–$C_3$) governed by a "
        "*strictest-dependency-wins* composition law, enforced across three coordinated stages: a pre-retrieval "
        "**Safety Rule Engine**, a constrained **Disjoint LinUCB** contextual bandit, and an authoritative "
        "**Post-Retrieval Validator**.",
    )

    add_subsection_heading(doc, "Summary of Contributions")
    add_list_item(
        doc,
        "**Semantic Sensitivity Taxonomy and Dependency Composition:** We formalize a four-level sensitivity model "
        "($C_0$–$C_3$) with monotonically tightening freshness budgets ($B_{C_0} \\ge B_{C_1} \\ge B_{C_2} \\gt "
        "B_{C_3} = 0$) and a *strictest-dependency-wins* composition rule that elevates a query's effective class "
        "to match its most sensitive dependency and escalates security- or revocation-sensitive requests to $C_3$ "
        "(`Strong`).",
    )
    add_list_item(
        doc,
        "**Safety-Constrained Contextual Bandit Control:** We formulate online consistency selection as a constrained "
        "contextual bandit (`HybridRuleLinUCB`) in which the Safety Rule Engine restricts the admissible action set "
        "$\\mathcal{A}_{\\text{safe}}(c_t) \\subseteq \\mathcal{A}$ before a 12-dimensional Disjoint LinUCB "
        "agent—updated via exact rank-1 Sherman–Morrison inverse covariance updates—selects the optimal consistency "
        "level balancing end-to-end latency SLOs, freshness budgets, and retrieval quality ($\\text{Recall}@K$ and "
        "$\\text{NDCG}@K$).",
    )
    add_list_item(
        doc,
        "**Authoritative Post-Retrieval Validation Gate:** We design a lightweight verification layer backed by a "
        "transactional authoritative metadata/ACL registry that filters unauthorized, version-stale, deleted, and "
        "embedding-hash-mismatched candidates prior to LLM prompt construction, preventing external IdP revocation "
        "leaks even when the underlying vector store executes at `Strong` consistency.",
    )
    add_list_item(
        doc,
        "**Dual-Phase Simulation and Live Milvus 3.0.7 Evaluation:** We validate our approach across both a Common "
        "Random Numbers (CRN) distributed simulation suite (9 policies, sensitivity sweeps over update intensity "
        "$\\lambda_u$ and exploration parameter $\\alpha$) and a live concurrent prototype on **Milvus 3.0.7** "
        "(`PyMilvus 3.0.4`) using 384-dimensional `sentence-transformers/all-MiniLM-L6-v2` embeddings across 1,800 "
        "live queries per policy under process-isolated concurrent writes ($10$ and $25\\text{ writes/s}$). Across "
        "all live trials, `HybridRuleLinUCB` records zero ACL breaches, zero integrity breaches, and zero hard "
        "freshness aborts while cutting mean retrieval latency by $52.1\\%$–$59.4\\%$ and P95 latency by over "
        "$91\\%$ relative to static `RuleOnly` control.",
    )
    add_body_paragraph(
        doc,
        "**Artifact Availability:** The complete Phase 1 CRN simulator, live Milvus 3.0.7 prototype, "
        "80-document enterprise corpus, benchmark datasets, and figure-reproduction scripts are publicly "
        "available at https://github.com/aliJahromi1/semantic-tunable-consistency-rag.",
        first_line_indent=False,
    )
    # Section 2
    add_section_heading(doc, "2. System Model and Problem Formalization")
    add_subsection_heading(doc, "2.1 Distributed Vector-Enabled RAG Architecture")
    add_body_paragraph(
        doc,
        "We consider a distributed RAG serving pipeline composed of four interacting subsystems:",
    )
    add_list_item(
        doc,
        "**Ingestion and Dense Embedding Pipeline:** Source documents $d \\in \\mathcal{D}$ are segmented into "
        "chunks $(d, k)$ and mapped to $L_2$-normalized dense vectors $\\mathbf{v}_{d,k}^{(v)} = "
        "f_{\\text{emb}}(\\text{text}_{d,k}^{(v)}) \\in \\mathbb{R}^m$ using a neural encoder $f_{\\text{emb}}$ "
        "(e.g., `all-MiniLM-L6-v2` with $m = 384$) at monotonic document version $v \\in \\mathbb{Z}^+$. Each chunk "
        "carries a cryptographic integrity digest:",
        prefix="1. ",
    )
    add_display_equation(
        doc,
        r"h_{d,k}^{(v)} = \text{SHA-256}\!\left(\text{model\_id} \,\|\, v \,\|\, \text{text}_{d,k}^{(v)}\right)",
        eq_number="1",
    )
    add_body_paragraph(
        doc,
        "binding the vector embedding to its exact source text, version, and encoder identity.",
        first_line_indent=False,
    )
    add_list_item(
        doc,
        "**Distributed Vector NoSQL Store ($\\mathcal{S}_{\\text{vec}}$):** Chunks and scalar metadata fields "
        "(`doc_id`, `chunk_id`, `version`, `semantic_class`, `is_published`, `is_deleted`, `embedding_hash`, "
        "`published_ts`) are stored in a distributed vector database indexed via Hierarchical Navigable Small World "
        "(HNSW) graphs under cosine similarity. Write nodes append mutations to a write-ahead log / message broker "
        "and asynchronously flush segments to object storage, while stateless or sharded query nodes serve top-$K$ "
        "ANN searches parameterized by a per-query consistency level $a_t \\in \\mathcal{A}$.",
        prefix="2. ",
    )
    add_list_item(
        doc,
        "**Authoritative Metadata and ACL Registry ($\\mathcal{R}_{\\text{auth}}$):** Because identity providers and "
        "transactional business systems commit permission revocations, version updates, and deletions outside the "
        "vector index's replication path, the architecture maintains a low-latency authoritative state store "
        "$\\mathcal{R}_{\\text{auth}}$ (implemented via SQLite in Write-Ahead Logging mode in our prototype) "
        "recording ground-truth tuples $\\big(v^{\\text{auth}}(d),\\, \\text{pub}(d),\\, \\text{del}(d),\\, "
        "h^{\\text{auth}}(d),\\, \\text{ACL}(d, u)\\big)$ for every document $d$ and principal $u$.",
        prefix="3. ",
    )
    add_list_item(
        doc,
        "**Consistency Controller and LLM Context Assembler:** At discrete query step $t \\in \\{1, \\dots, T\\}$, "
        "user $u_t$ submits a semantic retrieval request $r_t$ with query text $q_t$ and candidate dependency scope "
        "$\\mathcal{D}_t \\subseteq \\mathcal{D}$. The controller selects $a_t \\in \\mathcal{A}$, executes top-$K$ "
        "search on $\\mathcal{S}_{\\text{vec}}$ to obtain raw hits $\\mathcal{K}_t(a_t)$, validates candidates "
        "against $\\mathcal{R}_{\\text{auth}}$ to produce an admissible subset $\\mathcal{K}^+_t \\subseteq "
        "\\mathcal{K}_t(a_t)$, and forwards $\\mathcal{K}^+_t$ to the LLM generator (or aborts with an explicit "
        "freshness/authorization error if hard constraints cannot be satisfied).",
        prefix="4. ",
    )

    add_subsection_heading(doc, "2.2 Tunable Consistency Action Space and Visibility Lag")
    add_body_paragraph(
        doc,
        "We model the database's per-query consistency interface as an ordered action set:",
    )
    add_display_equation(
        doc,
        r"\mathcal{A} = \big\{\text{Eventually},\; \text{Session},\; \text{Bounded},\; \text{Strong}\big\}",
        eq_number="2",
    )
    add_body_paragraph(
        doc,
        "ordered from weakest to strongest read guarantee ($\\text{Eventually} \\prec_{\\text{cons}} "
        "\\text{Session} \\prec_{\\text{cons}} \\text{Bounded} \\prec_{\\text{cons}} \\text{Strong}$). Let "
        "$\\tau^{\\text{auth}}_t(d)$ denote the wall-clock timestamp of the latest committed mutation to document "
        "$d$ in $\\mathcal{R}_{\\text{auth}}$ at or before query arrival time $t$, and let "
        "$\\tau^{\\text{vis}}_t(d, a_t)$ denote the timestamp of the version of $d$ visible to the serving query "
        "node under consistency policy $a_t$:",
        first_line_indent=False,
    )
    add_list_item(
        doc,
        "**`Strong`:** Enforces a synchronization barrier up to the global current timestamp ($t$), ensuring "
        "$\\tau^{\\text{vis}}_t(d, \\text{Strong}) = \\tau^{\\text{auth}}_t(d)$ for all mutations committed in "
        "$\\mathcal{S}_{\\text{vec}}$ prior to query initiation, at the cost of waiting for pending `timetick` / "
        "consensus propagation.",
    )
    add_list_item(
        doc,
        "**`Bounded`:** Permits reads against a snapshot whose lag relative to $t$ is bounded by a "
        "server-configured staleness window $W_{\\text{grace}}$ (e.g., `gracefulTime` $= 500\\text{ ms}$ in Milvus), "
        "yielding $t - \\tau^{\\text{vis}}_t(d, \\text{Bounded}) \\le W_{\\text{grace}}$ while avoiding global "
        "synchronization barriers when replication lag lies within $W_{\\text{grace}}$.",
    )
    add_list_item(
        doc,
        "**`Session`:** Enforces Read-Your-Own-Writes (RYOW) monotonicity for mutations issued within the same "
        "client session $\\sigma(u_t)$ via a session-scoped `guarantee_timestamp`, while allowing concurrent "
        "mutations from external writers to exhibit asynchronous visibility lag.",
    )
    add_list_item(
        doc,
        "**`Eventually`:** Executes immediately against the query node's local in-memory segment view without "
        "synchronization barriers, minimizing retrieval latency $L_{\\text{ret}}(t)$ while exposing the query to "
        "the full replication visibility lag.",
    )
    add_body_paragraph(
        doc,
        "For any retrieved hit $(d, k) \\in \\mathcal{K}_t(a_t)$ with visible version $v^{\\text{vis}}_{d,k} \\lt "
        "v^{\\text{auth}}_t(d)$ on a non-historical query, the document-level visibility staleness is "
        "$\\Delta_t(d, a_t) = \\max\\!\\big(0,\\, t - \\tau^{\\text{auth}}_t(d)\\big)$. The residual staleness "
        "experienced by query $t$ is defined as:",
    )
    add_display_equation(
        doc,
        r"S_t(a_t) = \max_{(d,k) \in \mathcal{K}_t(a_t)} \Delta_t(d, a_t)",
        eq_number="3",
    )
    add_body_paragraph(
        doc,
        "with $S_t(a_t) = 0$ whenever all returned chunks match their latest authoritative versions.",
        first_line_indent=False,
    )

    add_subsection_heading(doc, "2.3 Semantic Sensitivity Taxonomy and Dependency Composition")
    add_body_paragraph(
        doc,
        "To align database consistency semantics with application-level risk, we partition AI retrieval workloads "
        "into four totally ordered sensitivity classes $\\mathcal{C} = \\{C_0, C_1, C_2, C_3\\}$ with $C_0 \\prec "
        "C_1 \\prec C_2 \\prec C_3$, summarized in Table I.",
    )

    add_academic_table(
        doc,
        caption="Table I: Semantic Sensitivity Taxonomy, Freshness Budgets, and Admissible Consistency Levels",
        headers=[
            "Semantic Class",
            "Workload Archetype",
            "Freshness Budget $B_c$",
            "Admissible Consistency $\\mathcal{A}_{\\text{safe}}(c)$",
            "Primary Invariant",
        ],
        rows=[
            [
                "**$C_0$ (Archival / Static)**",
                "Textbooks, reference specs, historical snapshots (`intent = historical`)",
                "$B_{C_0}$ (e.g., $2000\\text{ ms}$)",
                "$\\{\\text{Eventually}, \\text{Session}, \\text{Bounded}, \\text{Strong}\\}$",
                "Minimal latency; version-pinned or slowly changing",
            ],
            [
                "**$C_1$ (Internal Docs)**",
                "Engineering runbooks, SOPs, collaborative internal wikis",
                "$B_{C_1} \\le B_{C_0}$ (e.g., $1000\\text{ ms}$)",
                "$\\{\\text{Session}, \\text{Bounded}, \\text{Strong}\\}$",
                "Session RYOW monotonicity & periodic freshness",
            ],
            [
                "**$C_2$ (Operational State)**",
                "Live pricing, inventory counts, telemetry, incident status",
                "$B_{C_2} \\le B_{C_1}$ (e.g., $500\\text{ ms}$)",
                "$\\{\\text{Bounded}, \\text{Strong}\\}$",
                "Hard real-time freshness bound $S_t \\le B_{C_2}$",
            ],
            [
                "**$C_3$ (Security & ACL)**",
                "Confidential HR/finance records, compliance logs, revoked ACLs",
                "$B_{C_3} = 0\\text{ ms}$",
                "$\\{\\text{Strong}\\}$",
                "Zero unauthorized exposure & zero staleness",
            ],
        ],
        col_widths_cm=[3.1, 3.6, 2.7, 3.5, 3.02],
        alignments=[
            WD_ALIGN_PARAGRAPH.LEFT,
            WD_ALIGN_PARAGRAPH.LEFT,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.LEFT,
        ],
        font_size_pt=9.0,
        keep_all_rows_together=True,
    )

    add_body_paragraph(
        doc,
        "Each request $r_t$ carries structured intent attributes—query intent $\\text{intent}(r_t) \\in "
        "\\{\\text{general}, \\text{latest}, \\text{historical}\\}$, authorization requirement "
        "$\\mathbb{I}_{\\text{auth}}(r_t) \\in \\{0,1\\}$, revocation sensitivity $\\mathbb{I}_{\\text{rev}}(r_t) "
        "\\in \\{0,1\\}$, and a hard freshness flag $\\mathbb{I}_{\\text{hard}}(r_t) \\in \\{0,1\\}$—inducing a "
        "request-level baseline class $c_{\\text{req}}(r_t) \\in \\mathcal{C}$. Similarly, each dependency $d \\in "
        "\\mathcal{D}_t$ carries intrinsic metadata flags (`is_security_sensitive`, `is_frequently_updated`, "
        "`is_periodically_updated`, `is_time_critical`) inducing a document class $c_{\\text{doc}}(d) \\in "
        "\\mathcal{C}$.",
    )
    add_body_paragraph(
        doc,
        "**Definition 1 (Strictest-Dependency-Wins Composition).** *Given a retrieval request $r_t$ and non-empty "
        "dependency set $\\mathcal{D}_t$, the effective semantic sensitivity class $c_t \\in \\mathcal{C}$ is "
        "governed by the lattice join (maximum) across the request and all dependent documents, subject to "
        "unconditional security escalation:*",
    )
    add_display_equation(
        doc,
        r"c_t = \begin{cases} C_3, & \text{if } \mathbb{I}_{\text{auth}}(r_t) = 1 \;\lor\; \mathbb{I}_{\text{rev}}(r_t) = 1 \;\lor\; \exists d \in \mathcal{D}_t : c_{\text{doc}}(d) = C_3, \\[4pt] \max_{\prec}\!\Big(\{c_{\text{req}}(r_t)\} \cup \{c_{\text{doc}}(d) : d \in \mathcal{D}_t\}\Big), & \text{otherwise.} \end{cases}",
        eq_number="4",
    )
    add_body_paragraph(
        doc,
        "When $\\text{intent}(r_t) = \\text{historical}$ with an explicit target version $v_{\\text{req}}$ and no "
        "security/revocation flags, the query targets an immutable snapshot and is assigned $c_t = C_0$ with zero "
        "staleness penalty provided $v^{\\text{vis}}_{d,k} = v_{\\text{req}}$.",
    )

    add_subsection_heading(doc, "2.4 Constrained Multi-Objective Optimization Formulation")
    add_body_paragraph(
        doc,
        "At each step $t$, executing consistency policy $a_t$ and post-retrieval validation yields an end-to-end "
        "retrieval-and-validation latency $L_t = L_{\\text{ret}}(t, a_t) + L_{\\text{val}}(t)$, residual staleness "
        "$S_t(a_t)$, and validated candidate set $\\mathcal{K}^+_t$. Let $\\mathcal{G}_t \\subseteq \\mathcal{D}$ "
        "denote the ground-truth relevant documents for query $q_t$. Post-validation retrieval quality "
        "$Q_{\\text{RAG}}(\\mathcal{K}^+_t) \\in [0, 1]$ combines rank-aware and set-based retrieval effectiveness "
        "over the surviving top-$K$ candidates:",
    )
    add_display_equation(
        doc,
        r"Q_{\text{RAG}}(\mathcal{K}^+_t) = \frac{1}{2}\,\text{Recall}@K(\mathcal{K}^+_t, \mathcal{G}_t) + \frac{1}{2}\,\text{NDCG}@K(\mathcal{K}^+_t, \mathcal{G}_t)",
        eq_number="5",
    )
    add_body_paragraph(
        doc,
        "where any candidate rejected by the validator (due to unauthorized ACL, stale version, deletion, or "
        "embedding hash mismatch) contributes zero relevance, directly penalizing consistency choices that cause "
        "valid documents to be filtered out without replacement.",
        first_line_indent=False,
    )
    add_body_paragraph(
        doc,
        "We define three normalized utility components in $[0, 1]$:",
    )
    add_list_item(
        doc,
        "**Latency SLO Utility:** $U_{\\text{lat}}(L_t) = \\exp\\!\\left(-L_t / L_{\\text{SLO}}\\right)$, where "
        "$L_{\\text{SLO}}$ is the target retrieval latency service-level objective.",
        prefix="1. ",
    )
    add_list_item(
        doc,
        "**Freshness Utility:** For non-historical queries with budget $B_{c_t} \\gt 0$, "
        "$U_{\\text{fresh}}(S_t, B_{c_t}) = \\max\\!\\big(0,\\, 1 - S_t / B_{c_t}\\big)$; for $B_{c_t} = 0$ "
        "($C_3$), $U_{\\text{fresh}}(S_t, 0) = \\mathbb{I}[S_t = 0]$; and for historical snapshot queries, "
        "$U_{\\text{fresh}} = 1$.",
        prefix="2. ",
    )
    add_list_item(
        doc,
        "**RAG Grounding Quality:** $U_{\\text{qual}}(t) = Q_{\\text{RAG}}(\\mathcal{K}^+_t)$.",
        prefix="3. ",
    )
    add_body_paragraph(
        doc,
        "Let $\\mathcal{V}_{\\text{sec}}(t) \\in \\{0,1\\}$ indicate whether any unauthorized chunk reaches the "
        "LLM context, $\\mathcal{V}_{\\text{int}}(t) \\in \\{0,1\\}$ indicate whether any version-invalid, "
        "deleted, or hash-corrupted chunk reaches the LLM context, and $\\mathcal{V}_{\\text{fresh}}(t) = "
        "\\mathbb{I}_{\\text{hard}}(r_t) \\cdot \\mathbb{I}[S_t(a_t) \\gt B_{c_t}]$ indicate a hard freshness budget "
        "violation. The step-$t$ scalar reward $R_t$ is:",
    )
    add_display_equation(
        doc,
        r"R_t = \begin{cases} -1.0, & \text{if } \mathcal{V}_{\text{sec}}(t) = 1 \;\lor\; \mathcal{V}_{\text{int}}(t) = 1 \;\lor\; \mathcal{V}_{\text{fresh}}(t) = 1, \\[4pt] w_{\text{lat}}\,U_{\text{lat}}(L_t) + w_{\text{fresh}}\,U_{\text{fresh}}(S_t, B_{c_t}) + w_{\text{qual}}\,U_{\text{qual}}(t), & \text{otherwise,} \end{cases}",
        eq_number="6",
    )
    add_body_paragraph(
        doc,
        "with non-negative weights $w_{\\text{lat}} + w_{\\text{fresh}} + w_{\\text{qual}} = 1$ (defaulting to "
        "$(0.25, 0.30, 0.45)$).",
        first_line_indent=False,
    )
    add_body_paragraph(
        doc,
        "**Problem Statement (Constrained Online Consistency Control).** *Design an online decision policy "
        "$\\pi: \\mathcal{X}_t \\to \\mathcal{A}$ that observes contextual features $\\mathbf{x}_t \\in "
        "\\mathbb{R}^d$ at each query arrival $t = 1, \\dots, T$ and selects $a_t = \\pi(\\mathbf{x}_t)$ to "
        "maximize cumulative expected utility:*",
    )
    add_display_equation(
        doc,
        r"\max_{\pi} \;\mathbb{E}\!\left[\sum_{t=1}^{T} R_t\big(a_t\big)\right] \quad \text{subject to} \quad a_t \in \mathcal{A}_{\text{safe}}(c_t), \;\; \mathcal{V}_{\text{sec}}(t) = 0, \;\; \mathcal{V}_{\text{int}}(t) = 0, \;\; \mathcal{V}_{\text{fresh}}(t) = 0 \;\;\forall t \in \{1, \dots, T\}.",
        eq_number="7",
    )
    add_body_paragraph(
        doc,
        "Because safety and freshness invariants are enforced structurally—via pre-retrieval action masking "
        "$\\mathcal{A}_{\\text{safe}}(c_t)$ and post-retrieval authoritative filtering—the online learning "
        "algorithm can explore and adapt within $\\mathcal{A}_{\\text{safe}}(c_t)$ without risking unauthorized "
        "or corrupted context exposure.",
    )

    # Section 3
    add_section_heading(doc, "3. Hybrid Semantic-Aware Consistency Control Architecture")
    add_subsection_heading(doc, "3.1 End-to-End Request Lifecycle")
    add_body_paragraph(
        doc,
        "To reconcile strict enterprise safety invariants with low-latency vector retrieval, our architecture "
        "separates *hard policy enforcement* from *adaptive performance optimization* across three sequential "
        "control stages:",
    )
    add_list_item(
        doc,
        "**Stage 1 — Pre-Retrieval Policy Resolution (`SafetyRuleEngine`):** Upon receiving request $r_t$ and its "
        "candidate document dependencies $\\mathcal{D}_t$, the deterministic rule engine resolves the effective "
        "semantic sensitivity class $c_t \\in \\{C_0, C_1, C_2, C_3\\}$, retrieves the corresponding freshness "
        "budget $B_{c_t}$, and prunes the database consistency action space to an admissible subset "
        "$\\mathcal{A}_{\\text{safe}}(c_t) \\subseteq \\mathcal{A}$.",
        prefix="1. ",
    )
    add_list_item(
        doc,
        "**Stage 2 — Context-Aware Consistency Selection (`DisjointLinUCB`):** A contextual feature extractor "
        "constructs a normalized state vector $\\mathbf{x}_t \\in \\mathbb{R}^{12}$ encoding the resolved semantic "
        "class, query intent, workload update intensity, exponentially smoothed staleness telemetry, and freshness "
        "budget tightness. The constrained Disjoint LinUCB controller selects $a_t \\in "
        "\\mathcal{A}_{\\text{safe}}(c_t)$ maximizing its upper confidence bound and dispatches top-$K$ ANN search "
        "to $\\mathcal{S}_{\\text{vec}}$ with `consistency_level` $= a_t$.",
        prefix="2. ",
    )
    add_list_item(
        doc,
        "**Stage 3 — Authoritative Verification and Online Learning (`PostRetrievalValidator`):** Before any "
        "retrieved chunk enters the LLM prompt, the validator cross-checks each hit $(d, k) \\in "
        "\\mathcal{K}_t(a_t)$ against the authoritative metadata and ACL registry $\\mathcal{R}_{\\text{auth}}$, "
        "enforces hard freshness bounds, computes the realized scalar reward $R_t$, updates the selected arm's "
        "inverse covariance matrix via a rank-1 Sherman–Morrison step, and refreshes the online staleness "
        "estimators.",
        prefix="3. ",
    )

    add_subsection_heading(doc, "3.2 Deterministic Pre-Retrieval Safety Rule Engine")
    add_body_paragraph(
        doc,
        "The `SafetyRuleEngine` acts as a non-bypassable policy guard prior to vector index execution. Rather "
        "than relying on statistical learning to discover security or freshness boundaries through trial and error, "
        "the engine encodes domain invariants directly into the feasible action set "
        "$\\mathcal{A}_{\\text{safe}}(c_t)$.",
    )
    add_body_paragraph(
        doc,
        "First, each dependency $d \\in \\mathcal{D}_t$ is mapped to an intrinsic sensitivity class "
        "$c_{\\text{doc}}(d)$ based on its metadata flags: security-sensitive documents map to $C_3$, frequently "
        "updated or time-critical operational documents map to $C_2$, periodically updated internal documents map "
        "to $C_1$, and static archival documents map to $C_0$. Similarly, the request $r_t$ induces a baseline "
        "class $c_{\\text{req}}(r_t)$, escalating to $C_3$ whenever $\\mathbb{I}_{\\text{auth}}(r_t) = 1$ or "
        "$\\mathbb{I}_{\\text{rev}}(r_t) = 1$, to $C_2$ when $\\text{intent}(r_t) = \\text{latest}$ or "
        "$\\mathbb{I}_{\\text{hard}}(r_t) = 1$, and defaulting to $C_0$ for general or pinned historical queries. "
        "Applying Definition 1 (*strictest-dependency-wins*), the engine computes $c_t$ and maps it to both an "
        "admissible action set $\\mathcal{A}_{\\text{safe}}(c_t)$ and a static baseline fallback "
        "$a_{\\text{def}}(c_t)$:",
    )
    add_display_equation(
        doc,
        r"\mathcal{A}_{\text{safe}}(c_t) = \begin{cases} \{\text{Eventually},\; \text{Session},\; \text{Bounded},\; \text{Strong}\}, & c_t = C_0 \quad (a_{\text{def}} = \text{Eventually}), \\ \{\text{Session},\; \text{Bounded},\; \text{Strong}\}, & c_t = C_1 \quad (a_{\text{def}} = \text{Session}), \\ \{\text{Bounded},\; \text{Strong}\}, & c_t = C_2 \quad (a_{\text{def}} = \text{Bounded}), \\ \{\text{Strong}\}, & c_t = C_3 \quad (a_{\text{def}} = \text{Strong}). \end{cases}",
        eq_number="8",
    )
    add_body_paragraph(
        doc,
        "This structural action masking provides two formal properties by construction:",
        first_line_indent=False,
    )
    add_list_item(
        doc,
        "**Security Monotonicity:** Any request touching confidential records or involving access revocation is "
        "restricted to the singleton set $\\mathcal{A}_{\\text{safe}}(C_3) = \\{\\text{Strong}\\}$, preventing the "
        "bandit from selecting relaxed consistency on security-sensitive reads.",
    )
    add_list_item(
        doc,
        "**Bounded Staleness Eligibility:** Dynamic operational queries ($C_2$) exclude `Eventually` and "
        "`Session` reads, restricting execution to consistency modes (`Bounded` or `Strong`) capable of honoring "
        "tight freshness budgets $B_{C_2}$.",
    )

    add_subsection_heading(doc, "3.3 Context Feature Representation and Safety-Constrained Disjoint LinUCB")
    add_body_paragraph(
        doc,
        "Within the admissible action set $\\mathcal{A}_{\\text{safe}}(c_t)$, the optimal consistency choice "
        "depends on time-varying system conditions—such as write contention, `Session` barrier overhead, and HNSW "
        "query latency—that static rules cannot observe. We formulate adaptive selection as a safety-constrained "
        "contextual bandit using **Disjoint LinUCB**.",
    )

    add_subsubsection_heading(doc, "Context Feature Engineering ($\\mathbf{x}_t \\in \\mathbb{R}^{12}$)")
    add_body_paragraph(
        doc,
        "At query step $t$, the feature extractor constructs a bounded $12$-dimensional context vector "
        "$\\mathbf{x}_t \\in [0, 1]^{12}$:",
        first_line_indent=False,
    )
    add_display_equation(
        doc,
        r"\mathbf{x}_t = \Big[\, 1,\;\; \mathbb{I}_{C_0},\; \mathbb{I}_{C_1},\; \mathbb{I}_{C_2},\; \mathbb{I}_{C_3},\;\; \mathbb{I}_{\text{latest}},\; \mathbb{I}_{\text{hist}},\;\; \tilde{\lambda}_u,\;\; \tilde{S}_{\text{glob}, t},\;\; \tilde{S}_{\text{sess}, t},\;\; \tilde{B}_{c_t},\;\; \mathbb{I}_{\text{hard}}(r_t) \,\Big]^\top",
        eq_number="9",
    )
    add_body_paragraph(doc, "where:", first_line_indent=False)
    add_list_item(doc, "$1$ is an intercept bias term;")
    add_list_item(doc, "$(\\mathbb{I}_{C_0}, \\dots, \\mathbb{I}_{C_3})$ is the one-hot encoding of the resolved semantic class $c_t$;")
    add_list_item(doc, "$(\\mathbb{I}_{\\text{latest}}, \\mathbb{I}_{\\text{hist}})$ encodes the request intent (`latest` or `historical`, with `general` as the zero reference);")
    add_list_item(doc, "$\\tilde{\\lambda}_u \\in [0, 1]$ is the normalized workload write intensity hint;")
    add_list_item(
        doc,
        "$\\tilde{S}_{\\text{glob}, t} = \\min\\!\\big(1,\\, \\hat{S}_{\\text{glob}, t} / S_{\\text{norm}}\\big)$ "
        "and $\\tilde{S}_{\\text{sess}, t} = \\min\\!\\big(1,\\, \\hat{S}_{\\text{sess}, t} / "
        "S_{\\text{norm}}\\big)$ are normalized exponential moving averages (EMAs) of observed global and session "
        "visibility lag (with normalization scale $S_{\\text{norm}} = 250\\text{ ms}$);",
    )
    add_list_item(
        doc,
        "$\\tilde{B}_{c_t} = \\min\\!\\big(1,\\, B_{c_t} / B_{\\text{norm}}\\big)$ is the normalized freshness "
        "budget (with $B_{\\text{norm}} = 500\\text{ ms}$);",
    )
    add_list_item(
        doc,
        "$\\mathbb{I}_{\\text{hard}}(r_t) \\in \\{0, 1\\}$ indicates whether exceeding $B_{c_t}$ triggers a hard "
        "query abort.",
    )

    add_subsubsection_heading(doc, "Action Selection and Safe Cold-Start Exploration")
    add_body_paragraph(
        doc,
        "For each consistency arm $a \\in \\mathcal{A}$, the bandit maintains a ridge-regularized inverse design "
        "matrix $\\mathbf{A}_a^{-1} \\in \\mathbb{R}^{d \\times d}$ (initialized to $\\lambda^{-1}\\mathbf{I}_d$ "
        "with $\\lambda = 1.0$), a reward-weighted feature vector $\\mathbf{b}_a \\in \\mathbb{R}^d$ (initialized "
        "to $\\mathbf{0}_d$), and an execution counter $n_a \\in \\mathbb{Z}_{\\ge 0}$. The linear reward parameter "
        "estimate for arm $a$ is $\\hat{\\boldsymbol{\\theta}}_a = \\mathbf{A}_a^{-1}\\mathbf{b}_a$.",
    )
    add_body_paragraph(
        doc,
        "In early query steps, a shared intercept feature across arms can cause cold-start starvation if initial "
        "queries are restricted to $C_3$ or $C_2$ and inflate the UCB score of `Strong` or `Bounded` before "
        "weaker admissible arms are sampled on $C_0$ or $C_1$ queries. To ensure grounded empirical calibration "
        "without violating safety constraints, we introduce a safe warm-up threshold $m_{\\min} \\ge 0$ "
        "(`min_pulls_per_arm`): whenever $\\exists a \\in \\mathcal{A}_{\\text{safe}}(c_t)$ such that $n_a \\lt "
        "m_{\\min}$, the controller selects the first under-sampled arm *exclusively within* "
        "$\\mathcal{A}_{\\text{safe}}(c_t)$. Once all admissible arms meet $n_a \\ge m_{\\min}$, the controller "
        "selects:",
    )
    add_display_equation(
        doc,
        r"a_t = \arg\max_{a \in \mathcal{A}_{\text{safe}}(c_t)} \left(\hat{\boldsymbol{\theta}}_a^\top \mathbf{x}_t + \alpha \sqrt{\mathbf{x}_t^\top \mathbf{A}_a^{-1}\mathbf{x}_t}\right)",
        eq_number="10",
    )
    add_body_paragraph(
        doc,
        "where $\\alpha \\ge 0$ governs the exploration–exploitation trade-off. Because maximization and warm-up "
        "both operate strictly over $\\mathcal{A}_{\\text{safe}}(c_t)$, even an adversarially biased bandit model "
        "cannot select an inadmissible consistency level.",
        first_line_indent=False,
    )

    add_subsubsection_heading(doc, "Exact Rank-1 Sherman–Morrison Covariance Update")
    add_body_paragraph(
        doc,
        "After executing retrieval and post-retrieval validation, the controller observes scalar reward $R_t \\in "
        "[-1, 1]$ and updates arm $a_t$ incrementally without recomputing matrix inverses from scratch. Defining "
        "$\\mathbf{u}_t = \\mathbf{A}_{a_t}^{-1}\\mathbf{x}_t$ and scalar denominator $\\gamma_t = 1 + "
        "\\mathbf{x}_t^\top \\mathbf{u}_t$, the Sherman–Morrison identity yields the exact rank-1 inverse update:",
    )
    add_display_equation(
        doc,
        r"\mathbf{A}_{a_t}^{-1} \leftarrow \mathbf{A}_{a_t}^{-1} - \frac{\mathbf{u}_t \mathbf{u}_t^\top}{\gamma_t}, \qquad \mathbf{b}_{a_t} \leftarrow \mathbf{b}_{a_t} + R_t \mathbf{x}_t, \qquad n_{a_t} \leftarrow n_{a_t} + 1.",
        eq_number="11",
    )
    add_body_paragraph(
        doc,
        "Simultaneously, the controller updates its online staleness telemetry EMAs with smoothing factor "
        "$\\beta = 0.3$:",
        first_line_indent=False,
    )
    add_display_equation(
        doc,
        r"\hat{S}_{\text{glob}, t+1} = (1 - \beta)\hat{S}_{\text{glob}, t} + \beta S_t(a_t), \qquad \hat{S}_{\text{sess}, t+1} = (1 - \beta)\hat{S}_{\text{sess}, t} + \beta \big(0.5\,S_t(a_t)\big).",
        eq_number="12",
    )

    add_algorithm_block(
        doc,
        title="Algorithm 1: Constrained Hybrid Semantic Consistency Control (`HybridRuleLinUCB`)",
        lines=[
            (0, "**Input:** Request $r_t$, dependencies $\\mathcal{D}_t$, user $u_t$, top-$K$, exploration $\\alpha$, warm-up $m_{\\min}$, EMA rate $\\beta$."),
            (0, "**State:** Bandit parameters $\\{(\\mathbf{A}_a^{-1}, \\mathbf{b}_a, n_a)\\}_{a \\in \\mathcal{A}}$ initialized to $(\\lambda^{-1}\\mathbf{I}_{12}, \\mathbf{0}_{12}, 0)$; EMAs $\\hat{S}_{\\text{glob}, 1} = \\hat{S}_{\\text{sess}, 1} = 0$."),
            (0, "**1. Pre-Retrieval Safety Pruning:**"),
            (1, "Resolve $c_t \\leftarrow \\text{SafetyRuleEngine.resolve}(r_t, \\mathcal{D}_t)$ via Definition 1."),
            (1, "Obtain admissible consistency actions $\\mathcal{A}_{\\text{safe}}(c_t)$ and freshness budget $B_{c_t}$."),
            (0, "**2. Context Extraction & Constrained Selection:**"),
            (1, "Construct $\\mathbf{x}_t \\in \\mathbb{R}^{12}$ from $(c_t, r_t, \\tilde{\\lambda}_u, \\hat{S}_{\\text{glob}, t}, \\hat{S}_{\\text{sess}, t}, B_{c_t})$."),
            (1, "**if** $\\exists a \\in \\mathcal{A}_{\\text{safe}}(c_t)$ such that $n_a \\lt m_{\\min}$ **then**"),
            (2, "Select $a_t$ as the first under-sampled arm in $\\mathcal{A}_{\\text{safe}}(c_t)$."),
            (1, "**else**"),
            (2, "For each $a \\in \\mathcal{A}_{\\text{safe}}(c_t)$, compute $\\hat{\\boldsymbol{\\theta}}_a = \\mathbf{A}_a^{-1}\\mathbf{b}_a$."),
            (2, "Select $a_t = \\arg\\max_{a \\in \\mathcal{A}_{\\text{safe}}(c_t)} \\big(\\hat{\\boldsymbol{\\theta}}_a^\top \\mathbf{x}_t + \\alpha\\sqrt{\\mathbf{x}_t^\top \\mathbf{A}_a^{-1}\\mathbf{x}_t}\\big)$."),
            (1, "**end if**"),
            (0, "**3. Vector Retrieval & Authoritative Validation:**"),
            (1, "Execute $\\mathcal{K}_t(a_t) \\leftarrow \\mathcal{S}_{\\text{vec}}.\\text{search}(\\mathbf{q}_t, K, \\text{consistency\\_level}=a_t)$."),
            (1, "Validate $\\mathcal{K}_t(a_t)$ against $\\mathcal{R}_{\\text{auth}}$ via `PostRetrievalValidator` to obtain $\\mathcal{K}^+_t$, $S_t(a_t)$, and $(\\mathcal{V}_{\\text{sec}}, \\mathcal{V}_{\\text{int}}, \\mathcal{V}_{\\text{fresh}})$."),
            (0, "**4. Reward Evaluation & Rank-1 Sherman–Morrison Update:**"),
            (1, "Compute $R_t$ from end-to-end latency $L_t$, staleness $S_t(a_t)$, and post-validation quality $Q_{\\text{RAG}}(\\mathcal{K}^+_t)$."),
            (1, "Update $\\mathbf{A}_{a_t}^{-1} \\leftarrow \\mathbf{A}_{a_t}^{-1} - \\frac{(\\mathbf{A}_{a_t}^{-1}\\mathbf{x}_t)(\\mathbf{A}_{a_t}^{-1}\\mathbf{x}_t)^\top}{1 + \\mathbf{x}_t^\top \\mathbf{A}_{a_t}^{-1}\\mathbf{x}_t}$, $\\mathbf{b}_{a_t} \\leftarrow \\mathbf{b}_{a_t} + R_t\\mathbf{x}_t$, $n_{a_t} \\leftarrow n_{a_t} + 1$, and EMAs $\\hat{S}_{\\text{glob}, t+1}, \\hat{S}_{\\text{sess}, t+1}$."),
            (0, "**Output:** Validated context $\\mathcal{K}^+_t$ (or controlled abort if $\\mathcal{V}_{\\text{fresh}}(t) = 1$)."),
        ],
    )

    add_subsection_heading(doc, "3.4 Authoritative Post-Retrieval Validation Gate")
    add_body_paragraph(
        doc,
        "A central systems insight of our architecture is that **database-level `Strong` consistency is necessary "
        "but insufficient for end-to-end RAG safety**. When an enterprise Identity Provider revokes a user's "
        "document permission or a transactional service marks a record deleted, asynchronous synchronization into "
        "the vector index creates a vulnerability window during which even a `Strong` vector search returns "
        "unauthorized or obsolete chunks.",
    )
    add_body_paragraph(
        doc,
        "To close this gap, the `PostRetrievalValidator` intercepts the raw top-$K$ hits $\\mathcal{K}_t(a_t)$ "
        "and evaluates four authoritative predicates per candidate $(d, k)$ against $\\mathcal{R}_{\\text{auth}}$ "
        "prior to LLM prompt assembly:",
    )
    add_list_item(
        doc,
        "**Authoritative Access Control ($\\text{Auth}(d, u_t)$):** Queries $\\mathcal{R}_{\\text{auth}}$ for the "
        "current permission tuple $\\text{ACL}(d, u_t)$. For $C_3$ documents, the registry enforces a "
        "*deny-by-default* policy, permitting access only when an explicit active authorization entry "
        "($\\text{authorized} = 1$) exists for principal $u_t$.",
        prefix="1. ",
    )
    add_list_item(
        doc,
        "**Lifecycle and Publication State ($\\text{Live}(d, k)$):** Verifies that the chunk is published and not "
        "logically deleted in both the retrieved payload and the authoritative registry:",
        prefix="2. ",
    )
    add_display_equation(
        doc,
        r"\text{Live}(d, k) = \mathbb{I}\!\big[\text{pub}_{d,k} = 1 \;\land\; \text{pub}^{\text{auth}}(d) = 1 \;\land\; \text{del}_{d,k} = 0 \;\land\; \text{del}^{\text{auth}}(d) = 0\big].",
        eq_number="13",
    )
    add_list_item(
        doc,
        "**Monotonic Version Consistency ($\\text{Ver}(d, k)$):** Ensures that non-historical queries only consume "
        "the latest committed document version ($v^{\\text{vis}}_{d,k} = v^{\\text{auth}}(d)$), while pinned "
        "historical queries match their requested snapshot version ($v^{\\text{vis}}_{d,k} = v_{\\text{req}}$). "
        "Any version lag $v^{\\text{vis}}_{d,k} \\lt v^{\\text{auth}}(d)$ updates the query's residual staleness "
        "$S_t(a_t) = \\max\\big(S_t(a_t),\\, t - \\tau^{\\text{auth}}_t(d)\\big)$.",
        prefix="3. ",
    )
    add_list_item(
        doc,
        "**Cryptographic Embedding Integrity ($\\text{Hash}(d, k)$):** Recomputes the SHA-256 digest over the "
        "returned chunk text, version, and active encoder identifier and verifies exact equality against both "
        "the stored vector metadata and $\\mathcal{R}_{\\text{auth}}$:",
        prefix="4. ",
    )
    add_display_equation(
        doc,
        r"\text{Hash}(d, k) = \mathbb{I}\!\Big[\text{SHA-256}(\text{model\_id} \,\|\, v^{\text{vis}}_{d,k} \,\|\, \text{text}_{d,k}) = h^{\text{vis}}_{d,k} = h^{\text{auth}}(d)\Big]",
        eq_number="14",
    )
    add_body_paragraph(
        doc,
        "(with the $h^{\\text{auth}}(d)$ equality relaxed only for pinned historical snapshots). This detects "
        "stale embeddings, silent payload corruption, or mixed-encoder index drift.",
        first_line_indent=False,
    )
    add_body_paragraph(
        doc,
        "Any candidate failing any of the four predicates is filtered out before prompt construction, preventing "
        "unauthorized or corrupted text from reaching the LLM ($\\mathcal{V}_{\\text{sec}}(t) = 0$, "
        "$\\mathcal{V}_{\\text{int}}(t) = 0$). Finally, if the request specifies a hard freshness constraint "
        "($\\mathbb{I}_{\\text{hard}}(r_t) = 1$) and the observed residual staleness exceeds the class budget "
        "($S_t(a_t) \\gt B_{c_t}$), the validator sets $\\mathcal{V}_{\\text{fresh}}(t) = 1$ and aborts context "
        "emission ($\\mathcal{K}^+_t = \\emptyset$), returning an explicit freshness-violation signal rather "
        "than allowing the LLM to hallucinate over stale operational state.",
    )

    add_subsection_heading(doc, "3.5 Computational Complexity and Systems Overhead")
    add_body_paragraph(
        doc,
        "The control plane introduces negligible runtime overhead relative to neural query encoding and "
        "distributed HNSW search:",
    )
    add_list_item(
        doc,
        "**Rule Resolution:** Evaluating `SafetyRuleEngine` scales linearly with the number of candidate document "
        "dependencies, $\\mathcal{O}(|\\mathcal{D}_t|)$, requiring only scalar flag comparisons.",
    )
    add_list_item(
        doc,
        "**Bandit Selection and Update:** Scoring up to $|\\mathcal{A}| = 4$ arms and performing one rank-1 "
        "Sherman–Morrison covariance update requires $\\mathcal{O}(|\\mathcal{A}| d^2)$ floating-point "
        "operations. For $d = 12$, each query step performs fewer than $600$ multiply-add operations (under "
        "$0.02\\text{ ms}$ in Python).",
    )
    add_list_item(
        doc,
        "**Authoritative Validation:** Checking top-$K$ candidates ($K = 5$) against an indexed SQLite WAL "
        "registry requires $K$ primary-key lookups and SHA-256 checks, completing in under $0.3\\text{ ms}$ "
        "end-to-end while insulating the LLM from both database replication lag and external ACL revocation races.",
    )

    # Section 4
    add_section_heading(doc, "4. Experimental Setup")
    add_subsection_heading(doc, "4.1 Dual-Phase Evaluation Methodology")
    add_body_paragraph(
        doc,
        "Evaluating consistency control for distributed AI retrieval requires capturing both wide-area "
        "multi-node replication dynamics and authentic vector index behavior under concurrent mutations. Relying "
        "solely on analytical simulation risks overlooking real `timetick` synchronization barriers and HNSW index "
        "mechanics, whereas evaluating solely on a local single-host container masks cross-node consensus "
        "round-trip times (RTTs). We therefore adopt a complementary **two-phase evaluation methodology**:",
    )
    add_list_item(
        doc,
        "**Phase 1 — Common Random Numbers (CRN) Distributed Cluster Simulation:** Models a multi-node replicated "
        "vector store where `Strong` reads incur cross-node quorum coordination delay, `Bounded` reads enforce a "
        "bounded staleness window, `Session` reads wait only for session-local writes, and `Eventually` reads "
        "return immediately from local replicas. Using Common Random Numbers across identical request and mutation "
        "streams enables low-variance ablation comparisons and multi-dimensional sensitivity sweeps over workload "
        "update intensity ($\\lambda_u$), LinUCB exploration ($\\alpha$), and reward weightings.",
        prefix="1. ",
    )
    add_list_item(
        doc,
        "**Phase 2-B — Live Concurrent Prototype on Milvus 3.0.7:** Implements the complete control plane "
        "(`SafetyRuleEngine`, `DisjointLinUCB`, `PostRetrievalValidator`, and `AuthoritativeRegistry`) against a "
        "live containerized **Milvus 3.0.7** vector database (`PyMilvus 3.0.4`, Python 3.12) using "
        "384-dimensional neural embeddings (`sentence-transformers/all-MiniLM-L6-v2`) under sustained, "
        "process-isolated concurrent write contention.",
        prefix="2. ",
    )

    add_subsection_heading(doc, "4.2 Phase 1 Distributed Simulation and Sensitivity Sweeps")
    add_body_paragraph(
        doc,
        "In Phase 1, synthetic enterprise RAG workloads are generated across semantic tiers $C_0$–$C_3$ with "
        "correlated document mutations, ACL revocations, and mixed query intents (`general`, `latest`, and "
        "`historical`). Every baseline policy is evaluated over the exact same CRN event sequence so differences "
        "in latency, residual staleness, candidate anomalies, and hybrid reward reflect policy behavior rather "
        "than stochastic arrival noise. Beyond the primary multi-seed benchmark, we conduct two systematic "
        "sensitivity sweeps:",
    )
    add_list_item(
        doc,
        "**Workload Update Intensity Sweep ($\\lambda_u$):** Varies the background mutation arrival rate from low "
        "contention to heavy write bursts to measure how static and adaptive policies degrade as replication "
        "visibility lag grows.",
    )
    add_list_item(
        doc,
        "**Exploration Coefficient Sweep ($\\alpha$):** Varies the LinUCB confidence width $\\alpha$ to evaluate "
        "convergence stability and sensitivity to exploration hyperparameter tuning.",
    )

    add_subsection_heading(doc, "4.3 Phase 2-B Live Milvus 3.0.7 Prototype and Neural Corpus")
    add_subsubsection_heading(doc, "System Stack and Server Configuration")
    add_body_paragraph(
        doc,
        "The live prototype runs on a containerized **Milvus 3.0.7** standalone stack backed by `etcd` for cluster "
        "metadata coordination and `MinIO` for object storage, configured via `user.yaml` with `gracefulTime: "
        "500 ms` to bound staleness on `Bounded` reads. Vector collections store 11 typed fields (`chunk_pk`, "
        "`doc_id`, `chunk_id`, `version`, `semantic_class`, `content_text`, `is_published`, `is_deleted`, "
        "`embedding_hash`, `published_ts_ms`, and a 384-dimensional `FLOAT_VECTOR`) indexed with an HNSW graph "
        "(`metric_type = COSINE`, $M = 16$, `efConstruction` $= 128$). The authoritative metadata and ACL store "
        "$\\mathcal{R}_{\\text{auth}}$ is implemented in SQLite configured in Write-Ahead Logging (`WAL`) mode "
        "(`busy_timeout = 10000 ms`) with an atomic monotonic `version_counters` table.",
    )

    add_subsubsection_heading(doc, "Enterprise Corpus and Neural Embedding Baseline")
    add_body_paragraph(
        doc,
        "We construct a 40-topic, 80-document English enterprise corpus evenly partitioned across the four "
        "semantic sensitivity classes (10 topics $\\times$ 2 complementary chunks per class):",
    )
    add_list_item(
        doc,
        "**$C_0$ (Archival Technical Reference):** Distributed consensus (Raft), LSM-tree storage engines, HNSW "
        "indexing, QUIC/HTTP3, transformer attention, SQLite WAL, CAP/PACELC, Linux namespaces, gRPC, and MVCC.",
    )
    add_list_item(
        doc,
        "**$C_1$ (Internal Engineering Documentation):** Kubernetes HPA runbooks, staging backup policies, CI/CD "
        "release gates, API deprecation guides, OpenTelemetry logging standards, feature-flag lifecycles, incident "
        "postmortem SOPs, onboarding checklists, schema migration rules, and Milvus index maintenance guidelines.",
    )
    add_list_item(
        doc,
        "**$C_2$ (Real-Time Operational State):** Live GPU server pricing/inventory, cloud spot capacity, payment "
        "gateway health, cold-chain warehouse telemetry, FX treasury quotes, flash-sale promo quotas, API gateway "
        "RPM metering, air-cargo transit delays, Priority-1 support backlog, and datacenter electricity tariffs.",
    )
    add_list_item(
        doc,
        "**$C_3$ (Security-Sensitive & Access-Controlled):** Executive compensation schedules, pre-earnings Q4 "
        "financial forecasts, SOC2 Type II audit remediation, embargoed zero-day CVE advisories, PII KMS key "
        "rotation, M&A due diligence dossiers, whistleblower protocols, IAM break-glass policies, legal litigation "
        "holds, and international payroll exceptions.",
    )
    add_body_paragraph(
        doc,
        "Each topic includes two distinct natural-language query formulations (80 query variants total) and "
        "deterministic realistic revision templates. Using `sentence-transformers/all-MiniLM-L6-v2` ($m = 384$), "
        "standalone semantic retrieval over the 80-document corpus achieves a baseline $\\text{Recall}@5 = 0.9563$. "
        "During live benchmarking, query embedding time is measured separately from Milvus search latency "
        "(averaging $13.27\\text{ ms}$ at $10\\text{ writes/s}$ and $14.58\\text{ ms}$ at $25\\text{ writes/s}$) so "
        "database consistency overhead is isolated cleanly from neural encoder inference.",
    )

    add_subsubsection_heading(doc, "Process-Isolated Concurrent Mutation Protocol")
    add_body_paragraph(
        doc,
        "During initial profiling of `PyMilvus 3.0.4`, we observed that `pymilvus.client.ts_utils` stores "
        "per-collection write timestamps in a process-wide singleton (`GlobalCache.collection_ts`). Running a "
        "background writer thread inside the reader's Python process pollutes the reader's session timestamp cache "
        "and triggers unintended ~`200 ms` `Session` waits even on queries without session-local writes. To "
        "preserve authentic Read-Your-Own-Writes isolation, our benchmark executes the concurrent mutation worker "
        "in a dedicated spawned OS process (`multiprocessing.Process` with `spawn`).",
    )
    add_body_paragraph(
        doc,
        "For each document mutation, the writer process first issues `upsert` to Milvus and commits the updated "
        "version and SHA-256 hash to the SQLite `AuthoritativeRegistry` immediately upon Milvus acknowledgment, "
        "isolating genuine internal Milvus visibility lag. For $C_3$ documents, $45\\%$ of background events "
        "toggle user authorization in $\\mathcal{R}_{\\text{auth}}$ independently of Milvus to simulate external "
        "IdP ACL revocations. Each workload schedule comprises $300$ queries distributed as $20\\%\\; C_0$, "
        "$35\\%\\; C_1$ (with $35\\%$ issuing a session-local write on the reader client prior to querying), "
        "$30\\%\\; C_2$ (with hard freshness constraints), and $15\\%\\; C_3$ (with $30\\%$ flagged for revocation "
        "sensitivity).",
    )

    add_subsubsection_heading(doc, "Controller Hyperparameters and Execution Scale")
    add_body_paragraph(
        doc,
        "Freshness budgets are set to $B_{C_0} = 2000\\text{ ms}$, $B_{C_1} = 1000\\text{ ms}$, $B_{C_2} = "
        "500\\text{ ms}$ (aligned with Milvus's `gracefulTime`), and $B_{C_3} = 0\\text{ ms}$, with latency SLO "
        "$L_{\\text{SLO}} = 15\\text{ ms}$, top-$K = 5$, reward weights $(0.25, 0.30, 0.45)$, exploration width "
        "$\\alpha = 0.5$, and safe cold-start warm-up $m_{\\min} = 1$. Every policy is evaluated across **3 random "
        "seeds (`42, 43, 44`) $\\times$ 300 queries** at two sustained mutation rates (**$10\\text{ writes/s}$** "
        "and **$25\\text{ writes/s}$**), totaling **1,800 live Milvus queries per policy** (16,200 live queries "
        "across all nine policies).",
    )

    add_subsection_heading(doc, "4.4 Evaluated Policies and Ablation Baselines")
    add_body_paragraph(
        doc,
        "We compare nine consistency control configurations spanning static extremes, partial ablations, and our "
        "full hybrid controller:",
    )
    policies_list = [
        "**`Strong`:** Static `Strong` consistency without post-retrieval validation.",
        "**`Strong+Validator`:** Static `Strong` consistency paired with `PostRetrievalValidator` (upper-bound safety baseline).",
        "**`Bounded`:** Static `Bounded` consistency (`gracefulTime = 500 ms`) without post-retrieval validation.",
        "**`Session`:** Static `Session` consistency without post-retrieval validation.",
        "**`Eventually`:** Static `Eventually` consistency without post-retrieval validation.",
        "**`UnconstrainedLinUCB`:** Disjoint LinUCB selecting freely across all four consistency levels without `SafetyRuleEngine` action masking or `PostRetrievalValidator`.",
        "**`UnconstrainedLinUCB+Validator`:** Disjoint LinUCB without `SafetyRuleEngine` masking, paired with `PostRetrievalValidator` (isolates the value of pre-retrieval rule pruning).",
        "**`RuleOnly`:** Deterministic mapping from `SafetyRuleEngine` ($C_0 \\to \\text{Eventually}$, $C_1 \\to \\text{Session}$, $C_2 \\to \\text{Bounded}$, $C_3 \\to \\text{Strong}$) paired with `PostRetrievalValidator` (isolates the value of online bandit adaptation).",
        "**`HybridRuleLinUCB` (Proposed):** Full three-stage architecture combining `SafetyRuleEngine` action masking, constrained `DisjointLinUCB`, and `PostRetrievalValidator`.",
    ]
    for idx, p_desc in enumerate(policies_list, start=1):
        add_list_item(doc, p_desc, prefix=f"{idx}. ")

    # Section 5
    add_section_heading(doc, "5. Experimental Results and Ablation Analysis")
    add_subsection_heading(doc, "5.1 Phase 1 Distributed Simulation and Ablation Trade-offs")
    add_body_paragraph(
        doc,
        "Figure 1 illustrates the latency–reward Pareto frontier and cumulative safety violations across all nine "
        "policies in the Phase 1 distributed cluster simulation.",
    )
    add_list_item(
        doc,
        "**Pareto Efficiency (Figure 1a):** Uniform weak policies (`Eventually` and `Bounded`) achieve the lowest "
        "mean retrieval latencies but suffer heavy reward degradation due to stale operational reads and "
        "unmitigated security leaks. Conversely, `Strong+Validator` eliminates safety breaches at the expense of "
        "consistently higher multi-node synchronization latency. `HybridRuleLinUCB` occupies the upper-left Pareto "
        "frontier, achieving the highest mean hybrid reward $R_t$ while substantially reducing mean end-to-end "
        "latency compared to `Strong+Validator` and static `RuleOnly`.",
    )
    add_list_item(
        doc,
        "**Necessity of Both Control Layers (Figure 1b):** The ablation breakdown confirms that neither safety "
        "layer is redundant. Removing `PostRetrievalValidator` (`Strong`, `Bounded`, `Session`, `Eventually`, and "
        "`UnconstrainedLinUCB`) exposes the LLM to ACL security breaches and version/hash integrity violations "
        "whenever external permissions or document revisions change asynchronously. Removing pre-retrieval "
        "`SafetyRuleEngine` masking (`UnconstrainedLinUCB+Validator`) allows the bandit to explore `Eventually` or "
        "`Session` on $C_2$ operational queries, triggering hard freshness budget aborts during online learning. "
        "Only `Strong+Validator`, `RuleOnly`, and `HybridRuleLinUCB` maintain zero security breaches, zero "
        "integrity breaches, and zero hard freshness violations across the simulation.",
    )
    add_figure_block(
        doc,
        "fig1_phase1_ablation_tradeoff.png",
        "**Figure 1:** Phase 1 Common Random Numbers (CRN) distributed cluster simulation results: (a) mean "
        "end-to-end retrieval latency versus mean hybrid reward $R_t$ Pareto frontier across all nine policies, "
        "and (b) cumulative ACL security breaches, version/hash integrity breaches, and hard freshness aborts.",
    )

    add_subsection_heading(doc, "5.2 Phase 1 Sensitivity Analysis")
    add_body_paragraph(
        doc,
        "Figure 2 examines the robustness of `HybridRuleLinUCB` under varying workload dynamics and hyperparameter "
        "choices in Phase 1:",
    )
    add_list_item(
        doc,
        "**Sensitivity to Workload Update Intensity $\\lambda_u$ (Figure 2a):** As mutation intensity $\\lambda_u$ "
        "increases, unconstrained and weakly consistent baselines experience rapid reward collapse because "
        "replication lag exceeds freshness budgets on $C_2$ queries. In contrast, `HybridRuleLinUCB` adapts its "
        "online policy mix—shifting $C_0$, $C_1$, and $C_2$ traffic toward stronger consistency levels as observed "
        "staleness telemetry $\\hat{S}_{\\text{glob}, t}$ rises—preserving high reward across the entire contention "
        "spectrum.",
    )
    add_list_item(
        doc,
        "**Sensitivity to Exploration Parameter $\\alpha$ (Figure 2b):** Across exploration widths $\\alpha$, "
        "`HybridRuleLinUCB` maintains stable mean reward with tight inter-seed variance. Because `SafetyRuleEngine` "
        "restricts exploration to $\\mathcal{A}_{\\text{safe}}(c_t)$ and `PostRetrievalValidator` filters any "
        "residual lag before LLM consumption, higher $\\alpha$ values broaden exploration within safe bounds "
        "without inducing safety penalties.",
    )
    add_figure_block(
        doc,
        "fig2_phase1_sensitivity_sweeps.png",
        "**Figure 2:** Phase 1 sensitivity analysis across (a) workload update intensity $\\lambda_u$ and (b) "
        "LinUCB exploration parameter $\\alpha$, illustrating stable convergence and contention-aware reward "
        "preservation under safety-constrained contextual bandit control.",
    )

    add_subsection_heading(doc, "5.3 Live Milvus 3.0.7 Empirical Performance")
    add_body_paragraph(
        doc,
        "Table II reports the multi-seed empirical results (`mean ± std` across 3 seeds $\\times$ 300 queries) on "
        "live **Milvus 3.0.7** with 384-dimensional `all-MiniLM-L6-v2` embeddings, alongside visual comparisons in "
        "Figure 3 and Figure 4.",
    )

    add_academic_table(
        doc,
        caption="Table II: Multi-Seed Empirical Performance on Live Milvus 3.0.7 (`all-MiniLM-L6-v2`, 384-dim, $K=5$)",
        headers=[
            "Policy",
            "Rate",
            "Ret. Lat. ($\\text{ms}$)",
            "P95 ($\\text{ms}$)",
            "$\\text{Rec}@5$",
            "$Q_{\\text{RAG}}$",
            "ACL Br.",
            "Int. Br.",
            "Aborts",
            "Reward $R_t$",
        ],
        rows=[
            ["`Strong`", "$10/\\text{s}$", "$5.22 \\pm 0.45$", "$8.18$", "$0.873$", "$0.867$", "$78$", "$3$", "$81$", "$0.7326 \\pm 0.1404$"],
            ["`Strong+Validator`", "$10/\\text{s}$", "$5.37 \\pm 0.43$", "$8.12$", "$0.945$", "$0.940$", "$0$", "$0$", "$0$", "$0.8988 \\pm 0.0042$"],
            ["`Bounded`", "$10/\\text{s}$", "$3.83 \\pm 0.29$", "$4.35$", "$0.668$", "$0.664$", "$72$", "$211$", "$267$", "$0.3476 \\pm 0.1555$"],
            ["`Session`", "$10/\\text{s}$", "$17.03 \\pm 1.06$", "$120.54$", "$0.760$", "$0.754$", "$134$", "$62$", "$193$", "$0.4930 \\pm 0.1420$"],
            ["`Eventually`", "$10/\\text{s}$", "$3.74 \\pm 0.12$", "$4.23$", "$0.675$", "$0.671$", "$72$", "$202$", "$259$", "$0.3650 \\pm 0.1552$"],
            ["`UnconstrainedLinUCB`", "$10/\\text{s}$", "$4.90 \\pm 0.24$", "$7.99$", "$0.858$", "$0.852$", "$79$", "$17$", "$95$", "$0.7075 \\pm 0.1372$"],
            ["`UnconstrainedLinUCB+Val`", "$10/\\text{s}$", "$8.13 \\pm 0.84$", "$9.32$", "$0.917$", "$0.914$", "$0$", "$0$", "$2$", "$0.8840 \\pm 0.0123$"],
            ["`RuleOnly`", "$10/\\text{s}$", "$18.89 \\pm 1.34$", "$127.03$", "$0.927$", "$0.924$", "$0$", "$0$", "$0$", "$0.8754 \\pm 0.0081$"],
            ["**`HybridRuleLinUCB` (Ours)**", "$10/\\text{s}$", "**$7.66 \\pm 0.71$**", "**$8.65$**", "**$0.927$**", "**$0.923$**", "**$0$**", "**$0$**", "**$0$**", "**$0.8896 \\pm 0.0081$**"],
            ["`Strong`", "$25/\\text{s}$", "$5.79 \\pm 0.37$", "$8.36$", "$0.804$", "$0.799$", "$150$", "$2$", "$152$", "$0.5826 \\pm 0.1753$"],
            ["`Strong+Validator`", "$25/\\text{s}$", "$5.80 \\pm 0.57$", "$8.31$", "$0.936$", "$0.932$", "$0$", "$0$", "$0$", "$0.8907 \\pm 0.0098$"],
            ["`Bounded`", "$25/\\text{s}$", "$3.66 \\pm 0.02$", "$4.09$", "$0.554$", "$0.550$", "$141$", "$276$", "$384$", "$0.1039 \\pm 0.1395$"],
            ["`Session`", "$25/\\text{s}$", "$17.48 \\pm 0.81$", "$116.76$", "$0.671$", "$0.667$", "$182$", "$110$", "$277$", "$0.3147 \\pm 0.1263$"],
            ["`Eventually`", "$25/\\text{s}$", "$3.72 \\pm 0.06$", "$4.21$", "$0.571$", "$0.567$", "$140$", "$262$", "$366$", "$0.1410 \\pm 0.1640$"],
            ["`UnconstrainedLinUCB`", "$25/\\text{s}$", "$6.32 \\pm 1.36$", "$8.42$", "$0.788$", "$0.783$", "$151$", "$19$", "$167$", "$0.5533 \\pm 0.1601$"],
            ["`UnconstrainedLinUCB+Val`", "$25/\\text{s}$", "$8.65 \\pm 0.20$", "$11.71$", "$0.894$", "$0.895$", "$0$", "$0$", "$3$", "$0.8708 \\pm 0.0082$"],
            ["`RuleOnly`", "$25/\\text{s}$", "$17.83 \\pm 1.50$", "$118.97$", "$0.900$", "$0.900$", "$0$", "$0$", "$1$", "$0.8629 \\pm 0.0111$"],
            ["**`HybridRuleLinUCB` (Ours)**", "$25/\\text{s}$", "**$8.54 \\pm 0.40$**", "**$9.67$**", "**$0.913$**", "**$0.912$**", "**$0$**", "**$0$**", "**$0$**", "**$0.8803 \\pm 0.0084$**"],
        ],
        col_widths_cm=[3.25, 0.95, 2.05, 1.25, 1.15, 1.15, 1.05, 1.05, 1.02, 3.00],
        alignments=[
            WD_ALIGN_PARAGRAPH.LEFT,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.RIGHT,
            WD_ALIGN_PARAGRAPH.RIGHT,
            WD_ALIGN_PARAGRAPH.RIGHT,
            WD_ALIGN_PARAGRAPH.RIGHT,
            WD_ALIGN_PARAGRAPH.RIGHT,
            WD_ALIGN_PARAGRAPH.RIGHT,
            WD_ALIGN_PARAGRAPH.CENTER,
        ],
        font_size_pt=8.0,
        keep_all_rows_together=False,
    )

    add_body_paragraph(
        doc,
        "Key empirical findings from Table II, Figure 3, and Figure 4 include:",
    )
    add_list_item(
        doc,
        "**Zero Safety or Freshness Incidents Across 1,800 Live Queries (Figure 4b):** `HybridRuleLinUCB` "
        "recorded **0 ACL security breaches, 0 version/hash integrity breaches, and 0 hard freshness aborts** "
        "across all 1,800 live Milvus queries ($10/\\text{s}$ and $25/\\text{s}$ combined). By contrast, "
        "unvalidated `Strong` suffered $78$ ACL breaches at $10/\\text{s}$ and $150$ ACL breaches at "
        "$25/\\text{s}$—confirming on a live database that storage-level linearizability alone cannot prevent "
        "authorization leaks from external IdP revocations. Meanwhile, `UnconstrainedLinUCB+Validator` incurred $5$ "
        "hard freshness aborts ($2$ at $10/\\text{s}$, $3$ at $25/\\text{s}$) due to lacking pre-retrieval "
        "`SafetyRuleEngine` masking, and `RuleOnly` incurred $1$ hard abort at $25/\\text{s}$ when `Bounded` "
        "staleness exceeded $B_{C_2} = 500\\text{ ms}$ under heavy write bursts.",
        prefix="1. ",
    )
    add_list_item(
        doc,
        "**Dramatic Tail-Latency Reduction Over Static Rules (Figure 3a):** Static `RuleOnly` maps every $C_1$ "
        "request to `Session`, causing queries immediately following a session-local write to block on Milvus's "
        "~`200 ms` `timetick` barrier. Consequently, `RuleOnly` suffered mean retrieval latencies of "
        "$18.89\\text{ ms}$ ($10/\\text{s}$) and $17.83\\text{ ms}$ ($25/\\text{s}$) and P95 tail latencies of "
        "$127.03\\text{ ms}$ and $118.97\\text{ ms}$. `HybridRuleLinUCB` learned to avoid high-latency `Session` "
        "barriers on $C_1$ queries, reducing mean retrieval latency by **$59.4\\%$** ($7.66\\text{ ms}$ vs. "
        "$18.89\\text{ ms}$) at $10/\\text{s}$ and **$52.1\\%$** ($8.54\\text{ ms}$ vs. $17.83\\text{ ms}$) at "
        "$25/\\text{s}$, while slashing P95 tail latency by **$93.2\\%$** ($8.65\\text{ ms}$) and **$91.9\\%$** "
        "($9.67\\text{ ms}$), respectively.",
        prefix="2. ",
    )
    add_list_item(
        doc,
        "**High Semantic Retrieval Quality (Figure 4a):** Unvalidated `Bounded` and `Eventually` lost "
        "substantial retrieval accuracy under concurrent updates ($\\text{Recall}@5$ dropping to $0.554$ and "
        "$0.571$ at $25/\\text{s}$). `HybridRuleLinUCB` preserved semantic $\\text{Recall}@5 = 0.927$ at "
        "$10/\\text{s}$ and $0.913$ at $25/\\text{s}$ (outperforming `RuleOnly`'s $0.900$ and "
        "`UnconstrainedLinUCB+Validator`'s $0.894$ at $25/\\text{s}$), while post-retrieval validation added under "
        "$0.3\\text{ ms}$ overhead.",
        prefix="3. ",
    )

    add_figure_block(
        doc,
        "fig3_milvus_live_latency_reward.png",
        "**Figure 3:** Empirical multi-seed evaluation on live Milvus 3.0.7 (`all-MiniLM-L6-v2`, 384-dim) at "
        "$10$ and $25\\text{ writes/s}$: (a) mean and P95 retrieval latency (log scale), and (b) mean hybrid "
        "reward $R_t$ ($\\text{mean} \\pm \\text{std}$ across 3 seeds).",
    )
    add_figure_block(
        doc,
        "fig4_milvus_live_quality_safety.png",
        "**Figure 4:** Live Milvus 3.0.7 retrieval quality and safety verification: (a) semantic "
        "$\\text{Recall}@5$ under concurrent mutations, and (b) cumulative ACL security breaches, version/hash "
        "integrity breaches, and freshness aborts across all 1,800 live queries per policy.",
    )

    add_subsection_heading(doc, "5.4 Online Context Adaptation and Convergence")
    add_body_paragraph(
        doc,
        "Figure 5 and Figure 6 illustrate how the constrained contextual bandit learns and adapts online on live "
        "Milvus 3.0.7:",
    )
    add_list_item(
        doc,
        "**Class-Stratified Policy Allocation (Figure 5a):** Across $C_3$ queries, `HybridRuleLinUCB` allocated "
        "$100\\%$ of executions to `Strong` as enforced by `SafetyRuleEngine`. On $C_2$ queries, the controller "
        "split selections between `Bounded` and `Strong`, shifting toward `Strong` when observed staleness rose. "
        "On $C_1$ and $C_0$ queries, the bandit actively rejected `Session` (under $15\\%$ share) in favor of "
        "`Bounded` and `Strong` once it observed the ~`120 ms` `Session` synchronization penalty.",
    )
    add_list_item(
        doc,
        "**Contention-Aware Adaptation (Figure 5b):** When background write contention increased from "
        "$10\\text{ writes/s}$ to $25\\text{ writes/s}$, `HybridRuleLinUCB` automatically increased its overall "
        "`Strong` selection share from $50.9\\%$ ($458/900$ pulls) to $55.9\\%$ ($503/900$ pulls) while reducing "
        "`Bounded` selections from $33.9\\%$ ($305/900$) to $29.2\\%$ ($263/900$), compensating for higher mutation "
        "pressure without manual threshold retuning.",
    )
    add_list_item(
        doc,
        "**Online Convergence Trajectory (Figure 6):** At $25\\text{ writes/s}$, `HybridRuleLinUCB` stabilized "
        "within the first ~30 query steps after completing safe cold-start exploration ($m_{\\min} = 1$), "
        "converging rapidly to a rolling mean reward of $\\approx 0.88$ and consistently outperforming `RuleOnly`, "
        "`UnconstrainedLinUCB`, and static `Bounded` baselines throughout the remainder of the trace.",
    )
    add_figure_block(
        doc,
        "fig5_milvus_arm_adaptation.png",
        "**Figure 5:** Online consistency adaptation of `HybridRuleLinUCB` on live Milvus 3.0.7: (a) selected "
        "consistency distribution stratified by semantic sensitivity class $C_0$–$C_3$, and (b) overall shift "
        "toward `Strong` consistency when write contention increases from $10$ to $25\\text{ writes/s}$.",
    )
    add_figure_block(
        doc,
        "fig6_online_convergence_curve.png",
        "**Figure 6:** Rolling 25-query mean hybrid reward trajectory on live Milvus 3.0.7 at $25\\text{ writes/s}$ "
        "(averaged across 3 random seeds), demonstrating rapid convergence after safe warm-up ($m_{\\min} = 1$).",
    )

    # Section 6
    add_section_heading(doc, "6. Discussion, Related Work, and Conclusion")
    add_subsection_heading(doc, "6.1 Architectural Insights and Deployment Trade-offs")
    add_body_paragraph(
        doc,
        "Comparing our Phase 1 distributed cluster simulations with Phase 2-B live Milvus measurements surfaces "
        "three practical insights for systems engineers deploying RAG pipelines:",
    )
    add_list_item(
        doc,
        "**Single-Node Container vs. Multi-Node Distributed Cluster Dynamics:** On a single-host containerized "
        "Milvus instance (Table II), inter-node network consensus RTT is absent, so `Strong+Validator` exhibits "
        "very low mean retrieval latency ($5.37$–$5.80\\text{ ms}$) and edges out `HybridRuleLinUCB` ($0.8988$ "
        "vs. $0.8896$ reward at $10/\\text{s}$) because `HybridRuleLinUCB` incurs occasional `Session` barrier "
        "latencies during safe exploration and $C_1$ routing. In contrast, in geo-replicated or multi-shard "
        "clusters modeled in Phase 1 (Figure 1a), `Strong` quorum synchronization adds tens of milliseconds of "
        "network delay per query, making `HybridRuleLinUCB` superior in both latency and reward. Combining "
        "`SafetyRuleEngine` and `PostRetrievalValidator` thus provides a unified control plane that degrades "
        "gracefully to near-`Strong` performance on local deployments while unlocking substantial latency savings "
        "on distributed clusters.",
        prefix="1. ",
    )
    add_list_item(
        doc,
        "**Process-Level Session Timestamp Caching in Vector SDKs:** Our experimental isolation of `PyMilvus` "
        "`GlobalCache.collection_ts` highlights an important systems pitfall: multi-threaded application servers "
        "sharing a single SDK process across multiple tenants or background ingestion workers can inadvertently "
        "couple independent user sessions, inflating `Session` read latencies. Isolating ingestion workers or "
        "scoping session tokens per user prevents cross-tenant `guarantee_timestamp` contention.",
        prefix="2. ",
    )
    add_list_item(
        doc,
        "**Decoupling Neural Embedding Latency from Consistency Control:** With `all-MiniLM-L6-v2` on CPU, query "
        "encoding requires ~$13.3$–$14.6\\text{ ms}$, which is comparable to or larger than local HNSW search "
        "($3.7$–$8.5\\text{ ms}$). Reporting embedding and database retrieval latencies separately prevents neural "
        "inference time from masking database synchronization bottlenecks, particularly as hardware acceleration or "
        "quantized encoders push embedding latency below $2\\text{ ms}$.",
        prefix="3. ",
    )

    add_subsection_heading(doc, "6.2 Related Work")
    add_list_item(
        doc,
        "**Tunable Consistency in Distributed NoSQL Stores:** Following the CAP and PACELC formulations [1, 2], "
        "Dynamo-style and column-family stores introduced quorum-tunable consistency [3], while systems such as "
        "Pileus [4] and TACT [5] allowed applications to declare latency–staleness utility targets. Modern vector "
        "databases including Milvus [6] expose per-query consistency levels (`Strong`, `Bounded`, `Session`, "
        "`Eventually`), yet leave policy selection entirely to manual application configuration.",
    )
    add_list_item(
        doc,
        "**Contextual Bandits for Database and Systems Tuning:** Disjoint LinUCB [7] has been widely applied to "
        "online personalization and systems configuration due to its closed-form ridge regression updates and "
        "logarithmic regret bounds. Unlike unconstrained bandit controllers that risk exploring unsafe actions "
        "during cold start, our framework pairs action-set masking (`SafetyRuleEngine`) with post-retrieval "
        "verification so safety invariants hold at every step $t \\ge 1$.",
    )
    add_list_item(
        doc,
        "**Freshness and Access Control in RAG Systems:** Standard RAG architectures [8] focus on dense retrieval "
        "recall over static corpora, typically relying on HNSW indexing [9] and compact sentence encoders [10]. "
        "Recent enterprise deployments emphasize document-level ACL enforcement and dynamic knowledge updates; our "
        "work bridges distributed systems consistency theory with RAG grounding by formalizing "
        "*strictest-dependency-wins* sensitivity composition and authoritative post-retrieval verification.",
    )

    add_subsection_heading(doc, "6.3 Conclusion and Future Work")
    add_body_paragraph(
        doc,
        "We presented a semantic-aware tunable consistency control framework for distributed NoSQL vector "
        "databases serving enterprise AI and RAG workloads. By organizing requests and document dependencies into "
        "four sensitivity classes ($C_0$–$C_3$) under a *strictest-dependency-wins* composition rule, our "
        "architecture integrates pre-retrieval `SafetyRuleEngine` action pruning, online `DisjointLinUCB` "
        "contextual optimization, and authoritative `PostRetrievalValidator` verification prior to LLM prompt "
        "assembly. Across both Common Random Numbers distributed simulations and 1,800 live concurrent queries per "
        "policy on **Milvus 3.0.7** with 384-dimensional `all-MiniLM-L6-v2` embeddings, `HybridRuleLinUCB` achieved "
        "zero ACL security breaches, zero version/hash integrity breaches, and zero hard freshness aborts while "
        "reducing mean retrieval latency by $52.1\\%$–$59.4\\%$ and P95 tail latency by over $91\\%$ compared to "
        "static rule-based consistency mapping.",
    )
    add_body_paragraph(
        doc,
        "Future work will extend this prototype to multi-node sharded Milvus clusters across availability zones "
        "to quantify cross-datacenter quorum savings, investigate discounted or sliding-window LinUCB formulations "
        "for abrupt diurnal workload shifts, and integrate token-level LLM faithfulness scoring into the online "
        "reward signal.",
    )

    # References
    add_section_heading(doc, "References")
    references = [
        'E. Brewer, "CAP Twelve Years Later: How the \'Rules\' Have Changed," *IEEE Computer*, vol. 45, no. 2, pp. 23–29, 2012.',
        'D. Abadi, "Consistency Tradeoffs in Modern Distributed Database System Design: CAP is Only Part of the Story," *IEEE Computer*, vol. 45, no. 2, pp. 37–42, 2012.',
        'G. DeCandia et al., "Dynamo: Amazon\'s Highly Available Key-Value Store," in *Proc. ACM SOSP*, pp. 205–220, 2007.',
        'D. B. Terry, V. Prabhakaran, R. Kotla, M. Balakrishnan, M. K. Aguilera, and H. Abu-Libdeh, "Consistency-Based Service Level Agreements for Cloud Storage," in *Proc. ACM SOSP*, pp. 309–324, 2013.',
        'H. Yu and A. Vahdat, "Design and Evaluation of a Conit-Based Continuous Consistency Model for Replicated Services," *ACM Trans. Computer Systems (TOCS)*, vol. 20, no. 3, pp. 239–282, 2002.',
        'J. Wang et al., "Milvus: A Purpose-Built Vector Data Management System," in *Proc. ACM SIGMOD*, pp. 2614–2627, 2021.',
        'L. Li, W. Chu, J. Langford, and R. E. Schapire, "A Contextual-Bandit Approach to Personalized News Article Recommendation," in *Proc. WWW*, pp. 661–670, 2010.',
        'P. Lewis et al., "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks," in *Proc. NeurIPS*, pp. 9459–9474, 2020.',
        'Y. A. Malkov and D. A. Yashunin, "Efficient and Robust Approximate Nearest Neighbor Search Using Hierarchical Navigable Small World Graphs," *IEEE Trans. Pattern Analysis and Machine Intelligence (TPAMI)*, vol. 42, no. 4, pp. 824–836, 2020.',
        'W. Wang, F. Wei, L. Dong, H. Bao, N. Yang, and M. Zhou, "MiniLM: Deep Self-Attention Distillation for Task-Agnostic Compression of Pre-Trained Transformers," in *Proc. NeurIPS*, pp. 5776–5788, 2020.',
    ]
    for idx, ref in enumerate(references, start=1):
        add_list_item(doc, ref, prefix=f"[{idx}] ", indent_in=0.40)

    doc.save(str(OUT_DOCX))
    print(f"Successfully generated editable Word document: {OUT_DOCX.resolve()}")


if __name__ == "__main__":
    build_document()