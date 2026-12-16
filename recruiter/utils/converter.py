import os
import logging
import asyncio
from PIL import Image
from recruiter.utils.office import convert_office_document

logger = logging.getLogger("converter")

async def convert_to_pdf(file_path: str, filename: str):
    ext = os.path.splitext(filename)[1].lower()
    pdf_ext = ".pdf"
    pdf_path = os.path.splitext(file_path)[0] + pdf_ext
    pdf_filename = os.path.splitext(filename)[0] + pdf_ext

    if ext == pdf_ext:
        return file_path, filename

    if ext in (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff"):
        try:
            img = Image.open(file_path)
            if img.mode in ("RGBA", "LA", "P"):
                img = img.convert("RGB")
            img.save(pdf_path, "PDF", resolution=100.0)
            os.remove(file_path)
            logger.info(f"Converted image {filename} to {pdf_filename}")
            return pdf_path, pdf_filename
        except Exception as e:
            logger.error(f"Image to PDF conversion failed for {filename}: {e}")
            return file_path, filename

    if ext == ".doc":
        pdf_path = await asyncio.to_thread(
            convert_office_document, file_path, os.path.dirname(file_path), "pdf"
        )
        os.remove(file_path)
        logger.info(f"Converted {filename} to {pdf_filename}")
        return pdf_path, pdf_filename

    if ext == ".docx":
        try:
            from docx import Document
            from fpdf import FPDF
            doc = Document(file_path)
            pdf = FPDF()
            pdf.add_page()
            pdf.set_auto_page_break(auto=True, margin=15)
            pdf.set_font("Helvetica", "", 11)
            for para in doc.paragraphs:
                text = para.text.strip()
                if text:
                    safe = text.encode("latin-1", "replace").decode("latin-1")
                    pdf.multi_cell(0, 5, safe, new_x="LMARGIN", new_y="NEXT")
                else:
                    pdf.ln(2)
            for table in doc.tables:
                for row in table.rows:
                    for cell in row.cells:
                        t = cell.text.strip()
                        if t:
                            safe = t.encode("latin-1", "replace").decode("latin-1")
                            pdf.multi_cell(0, 5, safe, new_x="LMARGIN", new_y="NEXT")
            pdf.output(pdf_path)
            if os.path.exists(pdf_path):
                os.remove(file_path)
                logger.info(f"Converted {filename} to {pdf_filename}")
                return pdf_path, pdf_filename
        except Exception as e:
            logger.error(f"DOCX to PDF failed for {filename}: {e}")
            return file_path, filename

    if ext == ".txt":
        from fpdf import FPDF
        from recruiter.utils.extractor import extract_text_from_file

        text = await extract_text_from_file(file_path=file_path, filename=filename)
        pdf = FPDF()
        pdf.add_page()
        pdf.set_auto_page_break(auto=True, margin=15)
        pdf.set_font("Helvetica", "", 11)
        safe_text = text.encode("latin-1", "replace").decode("latin-1")
        pdf.multi_cell(0, 5, safe_text, new_x="LMARGIN", new_y="NEXT")
        pdf.output(pdf_path)
        os.remove(file_path)
        logger.info(f"Converted {filename} to {pdf_filename}")
        return pdf_path, pdf_filename

    return file_path, filename