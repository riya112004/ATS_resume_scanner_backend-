import os
import unittest
from unittest.mock import patch

from recruiter.utils.extractor import extract_text_from_file


class DocParsingTests(unittest.IsolatedAsyncioTestCase):
    async def test_extracts_legacy_doc_bytes_through_office_converter(self):
        def fake_convert(source_path, output_dir, target_format):
            self.assertTrue(os.path.isfile(source_path))
            self.assertEqual(target_format, "txt:Text")
            text_path = os.path.join(output_dir, "resume.txt")
            with open(text_path, "w", encoding="utf-8") as text_file:
                text_file.write("Candidate resume text")
            return text_path

        with patch(
            "recruiter.utils.extractor.convert_office_document",
            side_effect=fake_convert,
        ):
            text = await extract_text_from_file(
                file_content=b"legacy word document",
                filename="resume.doc",
            )

        self.assertEqual(text, "Candidate resume text")

    async def test_reports_missing_libreoffice_for_legacy_doc(self):
        with patch(
            "recruiter.utils.extractor.convert_office_document",
            side_effect=RuntimeError(
                "Legacy .doc files require LibreOffice to be installed on the server."
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, "LibreOffice"):
                await extract_text_from_file(
                    file_content=b"legacy word document",
                    filename="resume.doc",
                )


if __name__ == "__main__":
    unittest.main()
