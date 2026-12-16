"""
Plain-text extraction from .docx files, covering every place Word stores visible text.

python-docx's `Document.paragraphs` / `Document.tables` only return TOP-LEVEL body paragraphs and
tables. Resumes very often keep the candidate's name, email, phone and location somewhere else:
  - the page header / footer (word/header1.xml, word/footer1.xml, ...)
  - text boxes and shapes (w:txbxContent inside w:drawing / w:pict)
  - content controls (w:sdt) used by Word resume templates
  - tables nested inside table cells (two-column layouts)
This module walks the WordprocessingML tree of every one of those parts, in reading order:
headers -> body -> footers.
"""
from typing import Iterable, Iterator, List, Optional

from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.oxml import parse_xml

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
MC = "{http://schemas.openxmlformats.org/markup-compatibility/2006}"
R_ID = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"

# Elements whose text is not visible in the document (deleted revisions, field codes, properties).
_SKIP = {W + "del", W + "moveFrom", W + "delText", W + "delInstrText", W + "instrText",
         W + "pPr", W + "rPr", W + "sectPr", W + "sdtPr", W + "sdtEndPr", MC + "Fallback"}
# Block-level wrappers whose children are paragraphs / tables.
_BLOCK_WRAPPERS = {W + "sdt", W + "sdtContent", W + "customXml", W + "ins", W + "moveTo", W + "smartTag"}


def _choice(alternate) -> Optional[object]:
    """mc:AlternateContent holds the same content twice (mc:Choice + mc:Fallback): read it once."""
    for child in alternate:
        if child.tag == MC + "Choice":
            return child
    for child in alternate:
        if child.tag == MC + "Fallback":
            return child
    return None


def _inline(el, out: List[str], boxes: list) -> None:
    """Collects the visible text of a paragraph's content. Text boxes are collected separately."""
    for child in el:
        tag = child.tag
        if not isinstance(tag, str) or tag in _SKIP:
            continue  # comments / processing instructions, or invisible content
        if tag == W + "t":
            out.append(child.text or "")
        elif tag in (W + "tab", W + "ptab"):
            out.append("\t")
        elif tag in (W + "br", W + "cr"):
            out.append("\n")
        elif tag == W + "noBreakHyphen":
            out.append("-")
        elif tag == W + "txbxContent":
            boxes.append(child)  # a text box has its own paragraphs: emitted after this paragraph
        elif tag == MC + "AlternateContent":
            chosen = _choice(child)
            if chosen is not None:
                _inline(chosen, out, boxes)
        else:
            # w:r, w:hyperlink, w:fldSimple, w:ins, w:smartTag, w:sdt, w:drawing, w:pict, v:shape, ...
            _inline(child, out, boxes)


def _paragraph(p) -> Iterator[str]:
    out: List[str] = []
    boxes: list = []
    _inline(p, out, boxes)
    text = "".join(out).strip()
    if text:
        yield text
    for box in boxes:
        yield from blocks(box)


def _children(el, wanted: str) -> Iterator[object]:
    """Direct children with tag `wanted`, looking through sdt / customXml wrappers."""
    for child in el:
        if child.tag == wanted:
            yield child
        elif child.tag in _BLOCK_WRAPPERS:
            yield from _children(child, wanted)
        elif child.tag == MC + "AlternateContent":
            chosen = _choice(child)
            if chosen is not None:
                yield from _children(chosen, wanted)


def _table(tbl) -> Iterator[str]:
    for row in _children(tbl, W + "tr"):
        cells = []
        for cell in _children(row, W + "tc"):
            text = "\n".join(blocks(cell)).strip()
            if text:  # vertically merged continuation cells are empty in the XML
                cells.append(text)
        if cells:
            yield " | ".join(cells)


def blocks(container) -> Iterator[str]:
    """Text blocks (paragraphs and table rows) of a body / header / footer / cell / text box, in order."""
    for child in container:
        tag = child.tag
        if tag == W + "p":
            yield from _paragraph(child)
        elif tag == W + "tbl":
            yield from _table(child)
        elif tag in _BLOCK_WRAPPERS:
            yield from blocks(child)
        elif tag == MC + "AlternateContent":
            chosen = _choice(child)
            if chosen is not None:
                yield from blocks(chosen)


def _part_element(part):
    element = getattr(part, "element", None)
    return element if element is not None else parse_xml(part.blob)


def _header_footer_parts(document, reltype: str) -> List[object]:
    """Header or footer parts, in the order the document's sections reference them (each once)."""
    rels = document.part.rels
    ordered, seen = [], set()
    for sect_pr in document.element.body.iter(W + "sectPr"):
        for ref in sect_pr:
            r_id = ref.get(R_ID)
            rel = rels.get(r_id) if r_id else None
            if rel is not None and rel.reltype == reltype and not rel.is_external and r_id not in seen:
                seen.add(r_id)
                ordered.append(rel.target_part)
    # Parts related to the document but not referenced by any section (unusual, still visible text)
    for r_id, rel in rels.items():
        if rel.reltype == reltype and not rel.is_external and r_id not in seen:
            seen.add(r_id)
            ordered.append(rel.target_part)
    return ordered


def docx_text_blocks(document) -> List[str]:
    """
    Every visible text block of a python-docx Document: headers, body, footers.
    Identical header/footer blocks (first-page and default header repeating the same contact line)
    are kept once.
    """
    result: List[str] = []
    seen_hf = set()

    def add_header_footer(parts: Iterable[object]):
        for part in parts:
            try:
                element = _part_element(part)
            except Exception:
                continue  # a damaged header must not lose the rest of the resume
            for block in blocks(element):
                if block not in seen_hf:
                    seen_hf.add(block)
                    result.append(block)

    add_header_footer(_header_footer_parts(document, RT.HEADER))
    result.extend(blocks(document.element.body))
    add_header_footer(_header_footer_parts(document, RT.FOOTER))
    return result
