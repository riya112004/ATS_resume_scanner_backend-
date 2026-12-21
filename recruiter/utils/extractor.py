import asyncio
import os
import io
import tempfile
import pymupdf as fitz
fitz.TOOLS.mupdf_warnings(False)  # suppress MuPDF xref errors
import pytesseract
from PIL import Image
from docx import Document
from recruiter.utils.docx_text import docx_text_blocks
from recruiter.utils.office import convert_office_document
from recruiter.utils.pdf_layout import page_text as layout_page_text
from striprtf.striprtf import rtf_to_text

# Set Tesseract Path for Windows/Linux
if os.name == 'nt': # Windows
    tesseract_path = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
    if os.path.exists(tesseract_path):
        pytesseract.pytesseract.tesseract_cmd = tesseract_path
else: # Linux
    pytesseract.pytesseract.tesseract_cmd = 'tesseract'

async def extract_text_from_file(file_path: str = None, file_content: bytes = None, filename: str = None) -> str:
    """
    Extracts text from a given file path or raw bytes.
    If file_content is provided, it uses that directly.
    """
    if file_path:
        _, ext = os.path.splitext(file_path)
    elif filename:
        _, ext = os.path.splitext(filename)
    else:
        raise ValueError("Either file_path or filename must be provided.")
        
    ext = ext.lower()
    
    if ext == ".pdf":
        text = await extract_text_from_pdf(file_path, file_content)

        if not text or len(text.strip()) < 10:
           print("Normal PDF extraction failed. Attempting OCR...")
           text = await extract_text_with_ocr(file_path, file_content)

        # FINAL VALIDATION AFTER OCR
        if not text or len(text.strip()) < 50:
           raise ValueError(
               "Invalid document. Unable to extract sufficient resume content."
          )
        return text
    elif ext in [".webp", ".png", ".jpg", ".jpeg"]:
        print(f"Image file detected ({ext}). Using OCR directly...")
        return await extract_image_text_with_ocr(file_path, file_content)
    elif ext == ".docx":
        return await extract_text_from_docx(file_path, file_content)
    elif ext == ".doc":
        return await extract_text_from_doc(file_path, file_content)
    elif ext == ".rtf":
        if file_content is None:
            with open(file_path, "rb") as rtf_file:
                file_content = rtf_file.read()
        rtf_content = file_content.decode("latin-1")
        return rtf_to_text(rtf_content, encoding="cp1252", errors="replace").strip()
    elif ext == ".txt":
        if file_content is None:
            with open(file_path, "rb") as text_file:
                file_content = text_file.read()
        if file_content.startswith((b"\xff\xfe", b"\xfe\xff")):
            return file_content.decode("utf-16")
        try:
            return file_content.decode("utf-8-sig")
        except UnicodeDecodeError:
            return file_content.decode("cp1252")
    else:
        raise ValueError(f"Unsupported file format: {ext}")

async def extract_text_from_doc(file_path: str = None, file_content: bytes = None) -> str:
    """Extract text from a legacy Word document using LibreOffice."""
    with tempfile.TemporaryDirectory(prefix="resume-doc-") as temp_dir:
        source_path = file_path
        if file_content is not None:
            source_path = os.path.join(temp_dir, "resume.doc")
            with open(source_path, "wb") as source_file:
                source_file.write(file_content)

        if not source_path:
            raise ValueError("A file path or file content is required for .doc extraction.")

        text_path = await asyncio.to_thread(
            convert_office_document, source_path, temp_dir, "txt:Text"
        )
        with open(text_path, "r", encoding="utf-8-sig", errors="replace") as text_file:
            text = text_file.read().strip()

    if not text:
        raise ValueError("No readable text could be extracted from the .doc file.")
    return text

async def extract_image_text_with_ocr(file_path: str = None, file_content: bytes = None) -> str:
    """Extracts text directly from an image file."""
    try:
        if file_content:
            img = Image.open(io.BytesIO(file_content))
        else:
            img = Image.open(file_path)
        text = pytesseract.image_to_string(img)
        return text.strip()
    except Exception as e:
        print(f"Image OCR Error: {e}")
        raise ValueError(f"OCR failed for image: {str(e)}.")

async def extract_text_from_pdf(file_path: str = None, file_content: bytes = None) -> str:
    text = ""
    doc = None
    try:
        if file_content:
            doc = fitz.open(stream=file_content, filetype="pdf")
        else:
            doc = fitz.open(file_path)
            
        for page in doc:
            # Reading order for multi-column / design-tool PDFs, letter-spaced headings as words.
            # Normally ordered pages come back exactly as page.get_text("text").
            page_text = layout_page_text(page)
            if page_text:
                text += page_text + "\n"
    except Exception as e:
        print(f"PyMuPDF error: {e}")
    finally:
        if doc:
            doc.close()
    return text.strip()

async def extract_text_with_ocr(file_path: str = None, file_content: bytes = None) -> str:
    """Converts PDF pages to images and uses Tesseract to extract text."""
    text = ""
    doc = None
    try:
        if file_content:
            doc = fitz.open(stream=file_content, filetype="pdf")
        else:
            doc = fitz.open(file_path)
        
        for i in range(len(doc)):
            page = doc.load_page(i)
            pix = page.get_pixmap(matrix=fitz.Matrix(300/72, 300/72))
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            page_text = pytesseract.image_to_string(img)
            if page_text:
                text += page_text + "\n"
        
    except Exception as e:
        print(f"OCR Error: {e}")
        raise ValueError(f"OCR failed: {str(e)}")
    finally:
        if doc:
            doc.close()
    return text.strip()

async def extract_text_from_docx(file_path: str = None, file_content: bytes = None) -> str:
    if file_content:
        doc = Document(io.BytesIO(file_content))
    else:
        doc = Document(file_path)
    # Headers, body and footers in reading order, including text boxes, content controls and
    # nested tables (doc.paragraphs / doc.tables only cover the top level of the body).
    return "\n".join(docx_text_blocks(doc))
