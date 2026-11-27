"""
Renders the paper content (paper/content.py) into
  * paper/SmogWatch_IEEE_paper.pdf  - IEEE-style two-column PDF (ReportLab)
  * paper/SmogWatch_IEEE_paper.tex  - IEEEtran LaTeX source (upload to Overleaf with the figures/ folder)

Content uses tiny inline markup: <b>bold</b>, <i>italic</i>, <sub>x</sub>, <sup>x</sup>.
"""
import re
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (BaseDocTemplate, Frame, FrameBreak, Image, KeepTogether, NextPageTemplate,
                                PageTemplate, Paragraph, Spacer, Table, TableStyle)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

# ---------------------------------------------------------------------------
# Fonts (Times New Roman from Windows, falls back to built-in Times)
# ---------------------------------------------------------------------------
FONT, FONT_B, FONT_I, FONT_BI = "Times-Roman", "Times-Bold", "Times-Italic", "Times-BoldItalic"
_win = Path("C:/Windows/Fonts")
if (_win / "times.ttf").exists():
    pdfmetrics.registerFont(TTFont("TNR", str(_win / "times.ttf")))
    pdfmetrics.registerFont(TTFont("TNR-B", str(_win / "timesbd.ttf")))
    pdfmetrics.registerFont(TTFont("TNR-I", str(_win / "timesi.ttf")))
    pdfmetrics.registerFont(TTFont("TNR-BI", str(_win / "timesbi.ttf")))
    from reportlab.pdfbase.pdfmetrics import registerFontFamily
    registerFontFamily("TNR", normal="TNR", bold="TNR-B", italic="TNR-I", boldItalic="TNR-BI")
    FONT, FONT_B, FONT_I, FONT_BI = "TNR", "TNR-B", "TNR-I", "TNR-BI"

PAGE_W, PAGE_H = letter
MARGIN_X, MARGIN_TOP, MARGIN_BOT = 0.62 * inch, 0.75 * inch, 0.9 * inch
GAP = 0.25 * inch
COL_W = (PAGE_W - 2 * MARGIN_X - GAP) / 2
FULL_W = PAGE_W - 2 * MARGIN_X

S = {
    "title": ParagraphStyle("title", fontName=FONT, fontSize=22, leading=26, alignment=TA_CENTER, spaceAfter=10),
    "author": ParagraphStyle("author", fontName=FONT, fontSize=10, leading=12.5, alignment=TA_CENTER, spaceAfter=10),
    "abstract": ParagraphStyle("abstract", fontName=FONT_B, fontSize=9, leading=10.6, alignment=TA_JUSTIFY, spaceAfter=5),
    "body": ParagraphStyle("body", fontName=FONT, fontSize=10, leading=11.8, alignment=TA_JUSTIFY,
                           firstLineIndent=12, spaceAfter=2),
    "h1": ParagraphStyle("h1", fontName=FONT, fontSize=10, leading=12, alignment=TA_CENTER, spaceBefore=8, spaceAfter=4,
                         keepWithNext=1),
    "h2": ParagraphStyle("h2", fontName=FONT_I, fontSize=10, leading=12, alignment=TA_LEFT, spaceBefore=5, spaceAfter=2,
                         keepWithNext=1),
    "caption": ParagraphStyle("caption", fontName=FONT, fontSize=8, leading=9.4, alignment=TA_JUSTIFY, spaceAfter=7),
    "tcaption": ParagraphStyle("tcaption", fontName=FONT, fontSize=8, leading=9.4, alignment=TA_CENTER, spaceAfter=3,
                               spaceBefore=4),
    "cell": ParagraphStyle("cell", fontName=FONT, fontSize=7.2, leading=8.4, alignment=TA_CENTER),
    "cellL": ParagraphStyle("cellL", fontName=FONT, fontSize=7.2, leading=8.4, alignment=TA_LEFT),
    "ref": ParagraphStyle("ref", fontName=FONT, fontSize=8, leading=9.4, alignment=TA_JUSTIFY, leftIndent=16,
                          firstLineIndent=-16, spaceAfter=2),
    "eq": ParagraphStyle("eq", fontName=FONT_I, fontSize=10, leading=13, alignment=TA_CENTER, spaceBefore=3, spaceAfter=3),
    "bullet": ParagraphStyle("bullet", fontName=FONT, fontSize=10, leading=11.8, alignment=TA_JUSTIFY, leftIndent=12,
                             bulletIndent=2, spaceAfter=1),
}

ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII"]


def _rl(text):
    """Inline markup -> ReportLab paragraph markup."""
    t = resolve(text).replace("&", "&amp;").replace("&amp;lt;", "&lt;")
    t = re.sub(r"<(?!/?(b|i|sub|sup)>)", "&lt;", t)
    # Times New Roman has real subscript glyphs (₂), so keep them; size explicit <sub> tags sensibly
    t = t.replace("<sub>", '<sub rise="2" size="7">').replace("<sup>", '<super rise="3" size="7">').replace("</sup>", "</super>")
    if FONT == "Times-Roman":     # built-in Times lacks the glyph
        t = t.replace("₂", '<sub rise="2" size="7">2</sub>')
    return t


# ---------------------------------------------------------------------------
# Automatic cross-references:  @fig:<figure file stem>  and  @tab:<table key>
# ---------------------------------------------------------------------------
REFS = {}


def collect_refs(body):
    REFS.clear()
    nf = nt = 0
    for block in body:
        if block[0] == "fig":
            nf += 1
            REFS["@fig:" + Path(block[1]).stem] = f"Fig. {nf}"
        elif block[0] == "table":
            nt += 1
            key = block[5] if len(block) > 5 else None
            if key:
                REFS["@tab:" + key] = f"Table {ROMAN[nt - 1]}"


CITE = re.compile(r"\[(\d+(?:,\s*\d+)*)\]")


def renumber_citations(c):
    """IEEE style: number references in order of first citation in the text."""
    order = []

    def texts():
        yield c["abstract"]
        for block in c["body"]:
            if block[0] in ("p", "h1", "h2"):
                yield block[1]
            elif block[0] == "bullets":
                yield from block[1]
            elif block[0] == "fig":
                yield block[2]
            elif block[0] == "table":
                yield block[1]
                for row in block[3]:
                    yield from (str(x) for x in row)

    for t in texts():
        for m in CITE.finditer(t):
            for n in m.group(1).split(","):
                n = int(n)
                if n not in order:
                    order.append(n)
    unused = [i for i in range(1, len(c["references"]) + 1) if i not in order]
    if unused:
        print("WARNING: references never cited:", unused)
    order += unused
    new = {old: i + 1 for i, old in enumerate(order)}

    def fix(t):
        return CITE.sub(lambda m: "[" + "], [".join(str(new[int(n)]) for n in sorted(
            m.group(1).split(","), key=lambda n: new[int(n)])) + "]", t)

    c["abstract"] = fix(c["abstract"])
    body = []
    for block in c["body"]:
        b = list(block)
        if b[0] in ("p", "h1", "h2"):
            b[1] = fix(b[1])
        elif b[0] == "bullets":
            b[1] = [fix(x) for x in b[1]]
        elif b[0] == "fig":
            b[2] = fix(b[2])
        elif b[0] == "table":
            b[1] = fix(b[1])
            b[3] = [[fix(str(x)) for x in row] for row in b[3]]
        body.append(tuple(b))
    c["body"] = body
    c["references"] = [c["references"][old - 1] for old in order]


def resolve(text):
    for k in sorted(REFS, key=len, reverse=True):
        text = text.replace(k, REFS[k])
    missing = re.findall(r"@(?:fig|tab):\w+", text)
    if missing:
        raise KeyError(f"Unknown cross-reference(s): {missing}")
    return text


# ---------------------------------------------------------------------------
# PDF
# ---------------------------------------------------------------------------
def build_pdf(doc_content, out_path):
    first = PageTemplate(id="first", frames=[
        Frame(MARGIN_X, PAGE_H - MARGIN_TOP - 2.05 * inch, FULL_W, 2.05 * inch, id="head", showBoundary=0,
              leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0),
        Frame(MARGIN_X, MARGIN_BOT, COL_W, PAGE_H - MARGIN_TOP - MARGIN_BOT - 2.1 * inch, id="c1",
              leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0),
        Frame(MARGIN_X + COL_W + GAP, MARGIN_BOT, COL_W, PAGE_H - MARGIN_TOP - MARGIN_BOT - 2.1 * inch, id="c2",
              leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)], onPage=_page_number)
    later = PageTemplate(id="later", frames=[
        Frame(MARGIN_X, MARGIN_BOT, COL_W, PAGE_H - MARGIN_TOP - MARGIN_BOT, id="l1",
              leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0),
        Frame(MARGIN_X + COL_W + GAP, MARGIN_BOT, COL_W, PAGE_H - MARGIN_TOP - MARGIN_BOT, id="l2",
              leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)], onPage=_page_number)
    doc = BaseDocTemplate(str(out_path), pagesize=letter, pageTemplates=[first, later],
                          title=doc_content["title"], author=", ".join(a["name"] for a in doc_content["authors"]))

    story = [Paragraph(_rl(doc_content["title"]), S["title"])]
    auth = "<br/>".join(f"<b>{a['name']}</b>" for a in doc_content["authors"])
    story += [Paragraph(auth + "<br/>" + _rl(doc_content["affiliation"]), S["author"]),
              FrameBreak(), NextPageTemplate("later")]
    story.append(Paragraph("<i>Abstract</i>—" + _rl(doc_content["abstract"]), S["abstract"]))
    story.append(Paragraph("<i>Index Terms</i>—" + _rl(doc_content["keywords"]), S["abstract"]))

    sec, sub, fig_n, tab_n = 0, 0, 0, 0
    for block in doc_content["body"]:
        kind = block[0]
        if kind == "h1":
            sec += 1; sub = 0
            story.append(Paragraph(f"{ROMAN[sec - 1]}. {block[1].upper()}", S["h1"]))
        elif kind == "h2":
            sub += 1
            story.append(Paragraph(f"{chr(64 + sub)}. {_rl(block[1])}", S["h2"]))
        elif kind == "p":
            story.append(Paragraph(_rl(block[1]), S["body"]))
        elif kind == "bullets":
            for item in block[1]:
                story.append(Paragraph(_rl(item), S["bullet"], bulletText="•"))
        elif kind == "eq":
            story.append(Paragraph(_rl(block[1]) + f"&nbsp;&nbsp;&nbsp;&nbsp;({block[3]})", S["eq"]))
        elif kind == "fig":
            fig_n += 1
            _, path, caption = block[:3]
            img = Image(str(ROOT / path))
            ratio = img.imageHeight / img.imageWidth
            w = COL_W
            img.drawWidth, img.drawHeight = w, w * ratio
            story.append(KeepTogether([Spacer(1, 3), img,
                                       Paragraph(f"Fig. {fig_n}. " + _rl(caption), S["caption"])]))
        elif kind == "table":
            tab_n += 1
            _, caption, header, rows = block[:4]
            data = [[Paragraph(f"<b>{_rl(h)}</b>", S["cell"]) for h in header]]
            for r in rows:
                data.append([Paragraph(_rl(str(c)), S["cellL"] if j == 0 else S["cell"]) for j, c in enumerate(r)])
            widths = block[4] if len(block) > 4 and block[4] else None
            if widths:
                widths = [COL_W * w for w in widths]
            t = Table(data, colWidths=widths, repeatRows=1)
            t.setStyle(TableStyle([
                ("LINEABOVE", (0, 0), (-1, 0), 0.8, colors.black), ("LINEBELOW", (0, 0), (-1, 0), 0.5, colors.black),
                ("LINEBELOW", (0, -1), (-1, -1), 0.8, colors.black), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 1.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5),
                ("LEFTPADDING", (0, 0), (-1, -1), 2), ("RIGHTPADDING", (0, 0), (-1, -1), 2)]))
            cap = _rl(caption).upper().replace("ΜMOL", "µmol").replace("MMOL", "µmol")   # keep the unit readable
            story.append(KeepTogether([Paragraph(f"TABLE {ROMAN[tab_n - 1]}<br/>{cap}", S["tcaption"]),
                                       t, Spacer(1, 6)]))
    story.append(Paragraph("REFERENCES", S["h1"]))
    for i, ref in enumerate(doc_content["references"], 1):
        story.append(Paragraph(f"[{i}]&nbsp;&nbsp;" + _rl(ref), S["ref"]))
    doc.build(story)


def _page_number(canvas, doc):
    canvas.saveState()
    canvas.setFont(FONT, 8)
    canvas.drawCentredString(PAGE_W / 2, 0.5 * inch, str(doc.page))
    canvas.restoreState()


# ---------------------------------------------------------------------------
# LaTeX
# ---------------------------------------------------------------------------
_TEX_MAP = {"NO₂": "NO$_2$", "CO₂": "CO$_2$", "µ": r"$\mu$", "²": "$^2$", "³": "$^3$", "≤": r"$\leq$", "≥": r"$\geq$",
            "×": r"$\times$", "−": "$-$", "–": "--", "—": "---", "→": r"$\rightarrow$", "Σ": r"$\Sigma$",
            "ρ": r"$\rho$", "θ": r"$\theta$", "±": r"$\pm$", "°": r"$^\circ$", "≈": r"$\approx$", "₂": "$_2$",
            "’": "'", "‘": "`", "“": "``", "”": "''", "Δ": r"$\Delta$", "α": r"$\alpha$", "H₀": "H$_0$", "β": r"$\beta$", "ñ": r"\~{n}"}


def _tex(text):
    t = resolve(text)
    for ch in ("\\",):
        t = t.replace(ch, r"\textbackslash{}")
    for ch in ("%", "&", "#", "_", "$"):
        t = t.replace(ch, "\\" + ch)
    for k in sorted(_TEX_MAP, key=len, reverse=True):
        t = t.replace(k, _TEX_MAP[k])
    t = re.sub(r"<b>(.*?)</b>", r"\\textbf{\1}", t)
    t = re.sub(r"<i>(.*?)</i>", r"\\textit{\1}", t)
    t = re.sub(r"<sub>(.*?)</sub>", r"$_{\\text{\1}}$", t)
    t = re.sub(r"<sup>(.*?)</sup>", r"$^{\\text{\1}}$", t)
    # citations: [3] or [3, 4] -> \cite{ref3,ref4}
    t = re.sub(r"\[(\d+(?:,\s*\d+)*)\]",
               lambda m: r"\cite{" + ",".join(f"ref{n.strip()}" for n in m.group(1).split(",")) + "}", t)
    t = t.replace("<", r"$<$").replace(">", r"$>$")
    return t


def build_tex(c, out_path):
    L = [r"\documentclass[conference]{IEEEtran}", r"\usepackage[utf8]{inputenc}",
         r"\usepackage{graphicx,amsmath,booktabs,cite,url,amsfonts}",
         r"\graphicspath{{../figures/}}", r"\begin{document}",
         r"\title{" + _tex(c["title"]) + "}", r"\author{" + r" \and ".join(
             r"\IEEEauthorblockN{" + _tex(a["name"]) + r"}\IEEEauthorblockA{" + _tex(c["affiliation"]) + "}"
             for a in c["authors"]) + "}", r"\maketitle",
         r"\begin{abstract}" + _tex(c["abstract"]) + r"\end{abstract}",
         r"\begin{IEEEkeywords}" + _tex(c["keywords"]) + r"\end{IEEEkeywords}"]
    fig_n = 0
    for block in c["body"]:
        kind = block[0]
        if kind == "h1":
            L.append(r"\section{" + _tex(block[1]) + "}")
        elif kind == "h2":
            L.append(r"\subsection{" + _tex(block[1]) + "}")
        elif kind == "p":
            L.append(_tex(block[1]) + "\n")
        elif kind == "bullets":
            L.append(r"\begin{itemize}" + "".join(r"\item " + _tex(i) for i in block[1]) + r"\end{itemize}")
        elif kind == "eq":
            L.append(r"\begin{equation}" + block[2] + r"\end{equation}")
        elif kind == "fig":
            fig_n += 1
            name = Path(block[1]).name
            L.append(r"\begin{figure}[!t]\centering\includegraphics[width=\columnwidth]{" + name + r"}\caption{"
                     + _tex(block[2]) + r"}\end{figure}")
        elif kind == "table":
            _, caption, header, rows = block[:4]
            cols = "l" + "c" * (len(header) - 1)
            body = " \\\\\n".join(" & ".join(_tex(str(x)) for x in r) for r in rows)
            L.append(r"\begin{table}[!t]\caption{" + _tex(caption) + r"}\centering\scriptsize\setlength{\tabcolsep}{2.5pt}"
                     r"\begin{tabular}{" + cols + r"}\toprule " + " & ".join(_tex(h) for h in header) +
                     r" \\ \midrule " + body + r" \\ \bottomrule\end{tabular}\end{table}")
    L.append(r"\begin{thebibliography}{99}")
    for i, ref in enumerate(c["references"], 1):
        L.append(r"\bibitem{ref" + str(i) + "} " + _tex(ref))
    L += [r"\end{thebibliography}", r"\end{document}"]
    Path(out_path).write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    import importlib.util
    spec = importlib.util.spec_from_file_location("content", HERE / "content.py")
    content = importlib.util.module_from_spec(spec); spec.loader.exec_module(content)
    c = content.build()
    renumber_citations(c)
    collect_refs(c["body"])
    build_pdf(c, HERE / "SmogWatch_IEEE_paper.pdf")
    build_tex(c, HERE / "SmogWatch_IEEE_paper.tex")
    print("Wrote paper/SmogWatch_IEEE_paper.pdf and .tex")
