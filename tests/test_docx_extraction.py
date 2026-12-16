"""DOCX text extraction: every place Word keeps visible text must reach the resume parser."""
import io
import os
import shutil
import tempfile
import unittest

import pymupdf as fitz
from docx import Document
from docx.oxml import parse_xml

from recruiter.utils.converter import convert_to_pdf
from recruiter.utils.extractor import extract_text_from_file

NS = (
    'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
    'xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006" '
    'xmlns:wps="http://schemas.microsoft.com/office/word/2010/wordprocessingShape" '
    'xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing" '
    'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
    'xmlns:v="urn:schemas-microsoft-com:vml" '
    'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"'
)

BODY = "Professional Summary\nRegistered nurse with ten years of patient care experience in ICU settings."


def _save(doc: Document) -> bytes:
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def _append_body_xml(doc: Document, xml: str) -> None:
    body = doc.element.body
    body.insert(len(body) - 1, parse_xml(xml))  # before the final sectPr


async def _extract(data: bytes) -> str:
    return await extract_text_from_file(file_content=data, filename="resume.docx")


class DocxExtractionTests(unittest.IsolatedAsyncioTestCase):
    async def test_contact_details_in_header_with_tabs(self):
        doc = Document()
        header = doc.sections[0].header
        header.paragraphs[0].text = "Jane Example\tjane.example@example.com\t(555) 010-2030"
        header.add_paragraph("Springfield, IL")
        doc.add_paragraph(BODY)

        text = await _extract(_save(doc))

        self.assertIn("Jane Example", text)
        self.assertIn("jane.example@example.com", text)
        self.assertIn("(555) 010-2030", text)
        self.assertIn("Springfield, IL", text)
        self.assertIn("patient care", text)
        # Header comes first, like on the page
        self.assertLess(text.index("Jane Example"), text.index("Professional Summary"))

    async def test_first_page_header_and_footer(self):
        doc = Document()
        section = doc.sections[0]
        section.different_first_page_header_footer = True
        section.first_page_header.paragraphs[0].text = "John Sample | john.sample@example.org"
        section.header.paragraphs[0].text = "John Sample | john.sample@example.org"  # same line repeated
        section.footer.paragraphs[0].text = "Portfolio: example.org/john"
        doc.add_paragraph(BODY)

        text = await _extract(_save(doc))

        self.assertEqual(text.count("john.sample@example.org"), 1)  # identical header lines kept once
        self.assertIn("Portfolio: example.org/john", text)
        self.assertGreater(text.index("Portfolio"), text.index("Professional Summary"))  # footer last

    async def test_nested_tables_and_document_order(self):
        doc = Document()
        doc.add_paragraph("Before table")
        outer = doc.add_table(rows=1, cols=2)
        outer.cell(0, 0).text = "Contact"
        inner = outer.cell(0, 1).add_table(rows=2, cols=1)
        inner.cell(0, 0).text = "nested.person@example.com"
        inner.cell(1, 0).text = "+1 555 010 9999"
        doc.add_paragraph("After table")

        text = await _extract(_save(doc))

        self.assertIn("nested.person@example.com", text)
        self.assertIn("+1 555 010 9999", text)
        self.assertLess(text.index("Before table"), text.index("Contact"))
        self.assertLess(text.index("Contact"), text.index("After table"))

    async def test_text_box_content_control_hyperlink_and_runs(self):
        doc = Document()
        # Contact block inside a modern text box (with its VML fallback, which must not be read twice)
        _append_body_xml(doc, f"""
<w:p {NS}><w:r><mc:AlternateContent>
  <mc:Choice Requires="wps"><w:drawing><wp:anchor><a:graphic><a:graphicData>
    <wps:wsp><wps:txbx><w:txbxContent>
      <w:p><w:r><w:t>Box Person</w:t></w:r></w:p>
      <w:p><w:r><w:t>box.person@example.net</w:t></w:r></w:p>
    </w:txbxContent></wps:txbx></wps:wsp>
  </a:graphicData></a:graphic></wp:anchor></w:drawing></mc:Choice>
  <mc:Fallback><w:pict><v:shape><v:textbox><w:txbxContent>
      <w:p><w:r><w:t>Box Person</w:t></w:r></w:p>
      <w:p><w:r><w:t>box.person@example.net</w:t></w:r></w:p>
  </w:txbxContent></v:textbox></v:shape></w:pict></mc:Fallback>
</mc:AlternateContent></w:r></w:p>""")
        # Word resume templates put fields in content controls
        _append_body_xml(doc, f"""
<w:sdt {NS}><w:sdtPr><w:alias w:val="Phone"/></w:sdtPr><w:sdtContent>
  <w:p><w:r><w:t>Phone: 555-010-4242</w:t></w:r></w:p>
</w:sdtContent></w:sdt>""")
        # Email split over several runs inside a hyperlink, plus a tracked deletion and a field code
        _append_body_xml(doc, f"""
<w:p {NS}>
  <w:hyperlink r:id="rIdX"><w:r><w:t>split.</w:t></w:r><w:r><w:rPr><w:b/></w:rPr><w:t>runs@</w:t></w:r><w:r><w:t>example.com</w:t></w:r></w:hyperlink>
  <w:del w:id="1" w:author="a"><w:r><w:delText>old@example.com</w:delText></w:r></w:del>
  <w:r><w:instrText xml:space="preserve"> HYPERLINK "mailto:x" </w:instrText></w:r>
</w:p>""")
        doc.add_paragraph(BODY)

        text = await _extract(_save(doc))

        self.assertEqual(text.count("box.person@example.net"), 1)
        self.assertIn("Box Person", text)
        self.assertIn("Phone: 555-010-4242", text)
        self.assertIn("split.runs@example.com", text)
        self.assertNotIn("old@example.com", text)   # deleted revision is not visible text
        self.assertNotIn("HYPERLINK", text)         # field codes are not visible text

    async def test_plain_body_docx_unchanged(self):
        doc = Document()
        doc.add_paragraph("Jane Example")
        doc.add_paragraph("jane.example@example.com")
        doc.add_paragraph(BODY)
        table = doc.add_table(rows=1, cols=2)
        table.cell(0, 0).text = "Python"
        table.cell(0, 1).text = "SQL"

        text = await _extract(_save(doc))

        self.assertEqual(
            text,
            "Jane Example\njane.example@example.com\n" + BODY + "\nPython | SQL",
        )


class PdfAndConversionTests(unittest.IsolatedAsyncioTestCase):
    async def test_pdf_extraction_still_works(self):
        pdf = fitz.open()
        page = pdf.new_page()
        page.insert_text((72, 72), "Jane Example jane.example@example.com")
        page.insert_text((72, 100), "Registered nurse with ten years of patient care experience.")
        data = pdf.tobytes()
        pdf.close()

        text = await extract_text_from_file(file_content=data, filename="resume.pdf")

        self.assertIn("jane.example@example.com", text)
        self.assertIn("patient care", text)

    async def test_docx_to_pdf_keeps_header_contact_details(self):
        doc = Document()
        doc.sections[0].header.paragraphs[0].text = "Jane Example\tjane.example@example.com"
        doc.add_paragraph(BODY)
        tmp = tempfile.mkdtemp()
        try:
            path = os.path.join(tmp, "resume.docx")
            doc.save(path)
            pdf_path, pdf_name = await convert_to_pdf(path, "resume.docx")
            self.assertEqual(pdf_name, "resume.pdf")
            with fitz.open(pdf_path) as pdf:
                pdf_text = "".join(p.get_text() for p in pdf)
            self.assertIn("jane.example@example.com", pdf_text)
            self.assertIn("patient care", pdf_text)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
