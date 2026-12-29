"""Assemble the reply letter in TRAI's format; export to text and Word."""
from __future__ import annotations

import io
import re

from docx import Document
from docx.enum.section import WD_ORIENT  # noqa: F401  (kept for future landscape annexures)
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT, WD_COLOR_INDEX
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

PH = "[●]"

TEXT = {
    "en": {
        "to": "To,", "applicant": "[Name and address of the applicant — as per RTI portal]",
        "sub": "Sub.: Supply of information under the provisions of the RTI Act, 2005.", "dear": "Sir,",
        "online": "Please refer to your RTI application dated {app_date} filed online on the RTI portal vide Reg. No. {reg}, "
                  "for providing information under the provisions of the RTI Act 2005. In this context, the following is furnished: -",
        "offline": "Please refer to your offline RTI application dated {app_date} received in TRAI on dated [●] (Dy. No. [●]), "
                   "for providing information under the provisions of the RTI Act 2005. In this context, the following is furnished: -",
        "sno": "S.No.", "reply": "Reply", "closing": "Yours faithfully,", "cpio": "Central Public Information Officer",
        "fno": "F.No.", "dated": "Dated:",
    },
    "hi": {
        "to": "सेवा में,", "applicant": "[आवेदक का नाम व पता — आरटीआई पोर्टल के अनुसार]",
        "sub": "विषय: सूचना का अधिकार अधिनियम, 2005 के प्रावधानों के तहत सूचना की आपूर्ति।", "dear": "महोदय,",
        "online": "कृपया ऑनलाइन आरटीआई पोर्टल के माध्यम से भादूविप्रा में प्राप्त आपके आवेदन पत्र दिनांक {app_date}, पंजीकरण संख्या {reg}, "
                  "का अवलोकन करें। आपने अपने आरटीआई पत्र में सूचना का अधिकार अधिनियम, 2005 के प्रावधानों के तहत जानकारी मांगी है। "
                  "इस संबंध में आपको सूचित किया जाता है: -",
        "offline": "कृपया आपके ऑफलाइन आरटीआई आवेदन पत्र दिनांक {app_date}, जो भादूविप्रा में दिनांक [●] को प्राप्त हुआ (डायरी सं. [●]), का अवलोकन करें। "
                   "इस संबंध में आपको सूचित किया जाता है: -",
        "sno": "क्र. सं.", "reply": "उत्तर", "closing": "भवदीय,", "cpio": "केंद्रीय जन सूचना अधिकारी",
        "fno": "फ. संख्या", "dated": "दिनांक:",
    },
}


def _app_date(state: dict) -> str:
    d = (state.get("letter") or {}).get("app_date") or (state.get("meta") or {}).get("date_received", "")
    return d.replace("/", ".") if d else PH


def build_letter(state: dict) -> dict:
    """Structured letter: header lines, intro, rows [(no, text)], appellate row, closing."""
    lang = state.get("reply_language") or "en"
    t = TEXT.get(lang, TEXT["en"])
    lt = state.get("letter") or {}
    meta = state.get("meta") or {}
    offline = str(lt.get("offline", "")).lower() in ("1", "true", "yes")       # paper application, chosen by the CPIO
    intro_t = t["offline"] if offline else t["online"]
    intro = intro_t.format(app_date=_app_date(state), reg=lt.get("reg_no") or meta.get("reg_no") or PH)
    rows = [(str(i["no"]), i["reply"].strip() or PH) for i in state.get("items", [])]
    if state.get("appellate"):
        rows.append((str(len(rows) + 1), state["appellate"]))
    return {
        "lang": lang, "t": t,
        "fno": lt.get("file_no") or PH, "date": lt.get("date") or PH,
        "to": lt.get("applicant") or t["applicant"],
        "intro": intro, "rows": rows,
        "cpio_name": lt.get("cpio_name") or PH,
    }


def to_text(state: dict) -> str:
    L = build_letter(state)
    t = L["t"]
    out = ["भारतीय दूरसंचार विनियामक प्राधिकरण", "Telecom Regulatory Authority of India", "[भारत सरकार / Government of India]", "",
           f"{t['fno']} {L['fno']}    {t['dated']} {L['date']}", "", t["to"], L["to"], "", t["sub"], "", t["dear"], "", L["intro"], "",
           f"{t['sno']}\t{t['reply']}"]
    for no, txt in L["rows"]:
        out += [f"{no}.\t{txt}", ""]
    out += [t["closing"], "", f"({L['cpio_name']})", t["cpio"]]
    return "\n".join(out).strip() + "\n"


NAVY = "1F3864"
TINT = "EEF2F9"
GREY = "BFC7D5"
LATIN_FONT, INDIC_FONT = "Calibri", "Mangal"
ADDRESS = "World Trade Centre, Tower-F, Nauroji Nagar, New Delhi – 110029"
_TOKEN = re.compile(r"(\[●\]|https?://[^\s<>\"“”]+)")


# ----------------------------------------------------------------- low-level docx helpers
def _fonts(run, size=None, bold=None, italic=None, color=None):
    run.font.name = LATIN_FONT
    rpr = run._element.get_or_add_rPr()
    rf = rpr.find(qn("w:rFonts"))
    if rf is None:
        rf = OxmlElement("w:rFonts")
        rpr.append(rf)
    for attr, font in (("w:ascii", LATIN_FONT), ("w:hAnsi", LATIN_FONT), ("w:cs", INDIC_FONT), ("w:eastAsia", INDIC_FONT)):
        rf.set(qn(attr), font)                      # Devanagari renders with Mangal, Latin with Calibri
    if size:
        run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic
    if color:
        run.font.color.rgb = RGBColor.from_string(color)
    return run


def _shade(cell, fill):
    tcpr = cell._element.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    tcpr.append(shd)


def _cell_margins(cell, top=70, bottom=70, left=110, right=110):
    tcpr = cell._element.get_or_add_tcPr()
    mar = OxmlElement("w:tcMar")
    for k, v in (("top", top), ("left", left), ("bottom", bottom), ("right", right)):
        e = OxmlElement(f"w:{k}")
        e.set(qn("w:w"), str(v))
        e.set(qn("w:type"), "dxa")
        mar.append(e)
    tcpr.append(mar)


def _table_borders(table, color=GREY, size=6):
    tblpr = table._element.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        e = OxmlElement(f"w:{edge}")
        e.set(qn("w:val"), "single")
        e.set(qn("w:sz"), str(size))
        e.set(qn("w:space"), "0")
        e.set(qn("w:color"), color)
        borders.append(e)
    tblpr.append(borders)


def _para_border(par, edge="bottom", color=NAVY, size=12, space=4):
    ppr = par._p.get_or_add_pPr()
    b = OxmlElement("w:pBdr")
    e = OxmlElement(f"w:{edge}")
    e.set(qn("w:val"), "single")
    e.set(qn("w:sz"), str(size))
    e.set(qn("w:space"), str(space))
    e.set(qn("w:color"), color)
    b.append(e)
    ppr.append(b)


def _repeat_header(row):
    trpr = row._tr.get_or_add_trPr()
    e = OxmlElement("w:tblHeader")
    e.set(qn("w:val"), "true")
    trpr.append(e)


def _hyperlink(par, url, size):
    rid = par.part.relate_to(url, "http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink", is_external=True)
    h = OxmlElement("w:hyperlink")
    h.set(qn("r:id"), rid)
    r = OxmlElement("w:r")
    rpr = OxmlElement("w:rPr")
    for tag, attrs in (("w:color", {"w:val": "0563C1"}), ("w:u", {"w:val": "single"}), ("w:sz", {"w:val": str(int(size * 2))})):
        el = OxmlElement(tag)
        for k, v in attrs.items():
            el.set(qn(k), v)
        rpr.append(el)
    r.append(rpr)
    t = OxmlElement("w:t")
    t.text = url
    r.append(t)
    h.append(r)
    par._p.append(h)


def _field(par, instr, size=9):
    """Insert a Word field (PAGE / NUMPAGES)."""
    for kind in ("begin", None, "separate", "text", "end"):
        r = par.add_run()
        _fonts(r, size=size, color="666666")
        if kind in ("begin", "separate", "end"):
            c = OxmlElement("w:fldChar")
            c.set(qn("w:fldCharType"), kind)
            r._r.append(c)
        elif kind is None:
            i = OxmlElement("w:instrText")
            i.set(qn("xml:space"), "preserve")
            i.text = f" {instr} "
            r._r.append(i)
        else:
            r.add_text("1")


def _rich(par, text, size=11, bold=False, italic=False):
    """Write text; links become clickable and unfilled [●] blanks are highlighted for the CPIO."""
    for part in _TOKEN.split(text):
        if not part:
            continue
        if part == "[●]":
            r = _fonts(par.add_run(part), size=size, bold=True)
            r.font.highlight_color = WD_COLOR_INDEX.YELLOW
        elif part.startswith("http"):
            url = re.sub(r"[.,;:)]+$", "", part)
            _hyperlink(par, url, size)
            tail = part[len(url):]
            if tail:
                _fonts(par.add_run(tail), size=size)
        else:
            _fonts(par.add_run(part), size=size, bold=bold, italic=italic)


def _par(container, text="", *, size=11, bold=False, italic=False, align=None, before=0, after=6, keep_next=False, line=1.15):
    p = container.add_paragraph()
    pf = p.paragraph_format
    pf.space_before, pf.space_after, pf.line_spacing = Pt(before), Pt(after), line
    pf.keep_with_next = keep_next
    if align is not None:
        p.alignment = align
    if text:
        _rich(p, text, size, bold, italic)
    return p


def to_docx(state: dict) -> bytes:
    L = build_letter(state)
    t = L["t"]
    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21), Cm(29.7)
    sec.left_margin = sec.right_margin = Cm(2.2)
    sec.top_margin, sec.bottom_margin = Cm(1.8), Cm(2.0)
    sec.header_distance, sec.footer_distance = Cm(0.8), Cm(0.9)
    normal = doc.styles["Normal"]
    normal.font.name, normal.font.size = LATIN_FONT, Pt(11)
    doc.core_properties.title = "Reply under the RTI Act, 2005 (DRAFT)"
    doc.core_properties.author = "Telecom Regulatory Authority of India"

    # --- header: draft marker while blanks remain
    blanks = sum(r.count(PH) for _, r in L["rows"]) + sum(1 for v in (L["fno"], L["date"], L["cpio_name"]) if v == PH)
    hp = sec.header.paragraphs[0]
    hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    if blanks:
        _fonts(hp.add_run(f"DRAFT — {blanks} blank{'s' if blanks > 1 else ''} [●] to be completed by the CPIO before issue"), size=8.5, bold=True, color="C00000")

    # --- footer: address + page x of y
    fp = sec.footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    _para_border(fp, "top", GREY, 6, 6)
    _fonts(fp.add_run(ADDRESS + "\n"), size=8.5, color="666666")
    _fonts(fp.add_run("Page "), size=9, color="666666")
    _field(fp, "PAGE")
    _fonts(fp.add_run(" of "), size=9, color="666666")
    _field(fp, "NUMPAGES")

    # --- letterhead
    _par(doc, "भारतीय दूरसंचार विनियामक प्राधिकरण", size=16, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, after=0).runs[0].font.color.rgb = RGBColor.from_string(NAVY)
    _par(doc, "TELECOM REGULATORY AUTHORITY OF INDIA", size=14, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, after=0).runs[0].font.color.rgb = RGBColor.from_string(NAVY)
    rule = _par(doc, "[भारत सरकार / Government of India]", size=10, italic=True, align=WD_ALIGN_PARAGRAPH.CENTER, after=10)
    _para_border(rule, "bottom", NAVY, 18, 6)

    # --- F.No. (left) and date (right) on one line
    ref = _par(doc, "", after=8, before=2)
    ref.paragraph_format.tab_stops.add_tab_stop(Cm(16.6), WD_TAB_ALIGNMENT.RIGHT)
    _fonts(ref.add_run(f"{t['fno']} "), size=11, bold=True)
    _rich(ref, L["fno"], 11)
    _fonts(ref.add_run("\t"), size=11)
    _fonts(ref.add_run(f"{t['dated']} "), size=11, bold=True)
    _rich(ref, L["date"], 11)

    # --- addressee, subject, salutation
    _par(doc, t["to"], bold=True, after=0)
    for line in L["to"].split("\n"):
        _par(doc, line, after=0).paragraph_format.left_indent = Cm(0.8)
    sub = _par(doc, "", before=10, after=8, keep_next=True)
    head, _, rest = t["sub"].partition(" ")
    _fonts(sub.add_run(head + " "), size=11, bold=True)
    r = _fonts(sub.add_run(rest), size=11, bold=True)
    r.underline = True
    _par(doc, t["dear"], after=6)
    _par(doc, L["intro"], align=WD_ALIGN_PARAGRAPH.JUSTIFY, after=8)

    # --- reply table
    table = doc.add_table(rows=1, cols=2)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    _table_borders(table)
    widths = (Cm(1.7), Cm(14.9))
    hdr = table.rows[0]
    _repeat_header(hdr)
    for cell, w, label in zip(hdr.cells, widths, (t["sno"], t["reply"])):
        cell.width = w
        _shade(cell, NAVY)
        _cell_margins(cell, 80, 80)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        _fonts(p.add_run(label), size=11, bold=True, color="FFFFFF")
    for n, (no, txt) in enumerate(L["rows"]):
        cells = table.add_row().cells
        for cell, w in zip(cells, widths):
            cell.width = w
            _cell_margins(cell)
            if n % 2:
                _shade(cell, TINT)
        np_ = cells[0].paragraphs[0]
        np_.alignment = WD_ALIGN_PARAGRAPH.CENTER
        _fonts(np_.add_run(f"{no}."), size=11, bold=True, color=NAVY)
        chunks = [c.strip() for c in re.split(r"\n\s*\n|\n", txt) if c.strip()]
        for i, chunk in enumerate(chunks):
            p = cells[1].paragraphs[0] if i == 0 else cells[1].add_paragraph()
            p.paragraph_format.space_after = Pt(4 if i < len(chunks) - 1 else 0)
            p.paragraph_format.line_spacing = 1.15
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            _rich(p, chunk, 11)

    # --- closing
    _par(doc, "", after=4)
    _par(doc, t["closing"], before=8, after=34, keep_next=True)
    _par(doc, f"({L['cpio_name']})", bold=True, after=0, keep_next=True)
    _par(doc, t["cpio"], after=0)
    _par(doc, "Telecom Regulatory Authority of India", after=0, size=10)

    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()
