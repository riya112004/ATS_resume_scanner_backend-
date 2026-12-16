import os
import tempfile
import unittest

import pymupdf as fitz

from recruiter.utils.converter import convert_to_pdf
from recruiter.utils.extractor import extract_text_from_file


RTF_RESUME = (
    r"{\rtf1\ansi\ansicpg1252 "
    r"Jane Example\par jane.example@example.com\par "
    r"Fran\'e7ois has resume parsing experience.}"
)


class RtfSupportTests(unittest.IsolatedAsyncioTestCase):
    async def test_extracts_rtf_bytes_and_encoded_characters(self):
        text = await extract_text_from_file(
            file_content=RTF_RESUME.encode("ascii"),
            filename="resume.rtf",
        )

        self.assertIn("Jane Example", text)
        self.assertIn("jane.example@example.com", text)
        self.assertIn("François", text)

    async def test_extracts_rtf_file_path(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = os.path.join(temp_dir, "resume.rtf")
            with open(path, "wb") as rtf_file:
                rtf_file.write(RTF_RESUME.encode("ascii"))

            text = await extract_text_from_file(file_path=path)

        self.assertIn("resume parsing experience", text)

    async def test_converts_rtf_upload_to_pdf(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = os.path.join(temp_dir, "resume.rtf")
            with open(path, "wb") as rtf_file:
                rtf_file.write(RTF_RESUME.encode("ascii"))

            pdf_path, pdf_name = await convert_to_pdf(path, "resume.rtf")

            self.assertEqual(pdf_name, "resume.pdf")
            with fitz.open(pdf_path) as pdf:
                pdf_text = "".join(page.get_text() for page in pdf)

        self.assertIn("jane.example@example.com", pdf_text)
        self.assertIn("resume parsing experience", pdf_text)


if __name__ == "__main__":
    unittest.main()
