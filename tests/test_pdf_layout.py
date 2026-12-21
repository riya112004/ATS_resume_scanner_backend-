"""Layout-aware PDF text: reading order for design-tool PDFs, letter-spaced headings, no regressions."""
import unittest

import pymupdf as fitz

from recruiter.services.parser import _TextIndex, _display_name, is_valid_candidate_details
from recruiter.utils.hashing import normalize_phone_number, phone_number_match_pattern
from recruiter.utils.extractor import extract_text_from_file
from recruiter.utils.pdf_layout import page_text, reading_order

LEFT_X, RIGHT_X = 40, 380


def _pdf(draw) -> bytes:
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    draw(page)
    data = doc.tobytes()
    doc.close()
    return data


async def _extract(data: bytes) -> str:
    return await extract_text_from_file(file_content=data, filename="resume.pdf")


def _two_column_resume(page):
    """A design-tool resume: full-width header, left = experience, right = contact + skills.
    Blocks are drawn in scrambled order, as Canva does."""
    left = [
        (200, "PROFESSIONAL EXPERIENCE"),
        (220, "Senior Caregiver, Example Care Home"),
        (236, "Jan 2021 - Present"),
        (252, "Assisted residents with daily living activities"),
        (300, "Caregiver, Sample Health Services"),
        (316, "Mar 2018 - Dec 2020"),
        (332, "Monitored vital signs and kept accurate charts"),
        (400, "CERTIFICATIONS"),
        (420, "CPR and First Aid - 2023"),
    ]
    right = [
        (205, "CONTACT"),
        (227, "(555)-010-2030"),
        (243, "sam.example@example.com"),
        (259, "Springfield, IL"),
        (330, "SKILLS"),
        (350, "Patient care"),
        (366, "Infection control"),
        (382, "Medication reminders"),
    ]
    blocks = [(RIGHT_X, y, t) for y, t in right] + [(LEFT_X, y, t) for y, t in left]
    order = [12, 3, 8, 0, 15, 5, 10, 1, 14, 7, 2, 11, 6, 16, 4, 9, 13]  # scrambled drawing order
    for i in order:
        x, y, t = blocks[i]
        page.insert_text((x, y), t, fontsize=10)
    page.insert_text((150, 90), "S A M   E X A M P L E", fontsize=28)   # decorative, letter-spaced
    page.insert_text((180, 130), "C A R E G I V E R", fontsize=14)


class PdfLayoutTests(unittest.IsolatedAsyncioTestCase):
    async def test_two_column_scrambled_resume_reads_column_by_column(self):
        text = await _extract(_pdf(_two_column_resume))
        lines = [l.strip() for l in text.splitlines() if l.strip()]

        self.assertIn("SAM EXAMPLE", lines)       # letter-spaced name rebuilt as two words
        self.assertIn("CAREGIVER", lines)
        # Contact block stays together and in order
        i = lines.index("CONTACT")
        self.assertEqual(lines[i:i + 4], ["CONTACT", "(555)-010-2030", "sam.example@example.com", "Springfield, IL"])
        # Left column is read top to bottom before the right column (no interleaving)
        left = ["PROFESSIONAL EXPERIENCE", "Senior Caregiver, Example Care Home", "Jan 2021 - Present",
                "Assisted residents with daily living activities", "Caregiver, Sample Health Services",
                "Mar 2018 - Dec 2020", "Monitored vital signs and kept accurate charts",
                "CERTIFICATIONS", "CPR and First Aid - 2023"]
        idx = [lines.index(l) for l in left]
        self.assertEqual(idx, list(range(idx[0], idx[0] + len(left))))
        self.assertLess(lines.index("SAM EXAMPLE"), lines.index("PROFESSIONAL EXPERIENCE"))

    async def test_normally_ordered_pdf_is_unchanged(self):
        def draw(page):
            y = 72
            for line in ["Jane Example", "jane.example@example.com | (555) 010-4242", "Springfield, IL",
                         "EXPERIENCE", "Registered Nurse, Example Hospital", "2019 - Present",
                         "Provided patient care in a 30-bed unit."]:
                page.insert_text((72, y), line, fontsize=11)
                y += 18
        data = _pdf(draw)
        with fitz.open(stream=data, filetype="pdf") as doc:
            expected = doc[0].get_text("text").strip()
        self.assertEqual(await _extract(data), expected)

    async def test_two_column_pdf_in_reading_order_is_unchanged(self):
        """A Word-style two-column export already in reading order must not be touched."""
        def draw(page):
            for k in range(8):
                page.insert_text((LEFT_X, 100 + 16 * k), f"Left column line {k}", fontsize=10)
            for k in range(8):
                page.insert_text((RIGHT_X, 100 + 16 * k), f"Right column line {k}", fontsize=10)
        data = _pdf(draw)
        with fitz.open(stream=data, filetype="pdf") as doc:
            expected = doc[0].get_text("text").strip()
        self.assertEqual(await _extract(data), expected)

    def test_table_rows_stay_rows(self):
        """Label | value rows are read row by row, not all labels then all values."""
        boxes = []
        for k in range(5):
            y = 100 + 20 * k
            boxes.append((300, y, 400, y + 12))   # value cell
            boxes.append((40, y, 120, y + 12))    # label cell
        order = reading_order(boxes)
        self.assertEqual(order, [1, 0, 3, 2, 5, 4, 7, 6, 9, 8])

    def test_page_text_keeps_every_character(self):
        data = _pdf(_two_column_resume)
        with fitz.open(stream=data, filetype="pdf") as doc:
            before = sorted("".join(doc[0].get_text("text").split()))
            after = sorted("".join(page_text(doc[0]).split()))
        self.assertEqual(before, after)


class ParserNameTests(unittest.TestCase):
    def test_candidate_details_require_name_and_email_but_not_phone(self):
        self.assertTrue(
            is_valid_candidate_details(
                "Jamie Rivers",
                "jamie.rivers@example.com",
            )
        )
        self.assertFalse(is_valid_candidate_details("Jamie Rivers", "invalid-email"))
        self.assertFalse(is_valid_candidate_details("Unknown", "jamie.rivers@example.com"))

    def test_phone_duplicate_matching_ignores_formatting(self):
        pattern = phone_number_match_pattern("+1 (555) 010-2030")
        self.assertEqual(normalize_phone_number("+1 (555) 010-2030"), "15550102030")
        self.assertEqual(
            pattern,
            r"^\D*1\D*5\D*5\D*5\D*0\D*1\D*0\D*2\D*0\D*3\D*0\D*$",
        )
        self.assertRegex("+1-555-010-2030", pattern)
        self.assertNotRegex("+1-555-010-2031", pattern)
        self.assertIsNone(normalize_phone_number("123"))

    def test_letter_spaced_name_is_verified(self):
        index = _TextIndex("J A M I E   R I V E R S\nCertified Nurse Aide\njamie@example.com")
        self.assertTrue(index.contains("Jamie Rivers"))
        self.assertFalse(index.contains("Jamie Rivera"))

    def test_regular_verification_unchanged(self):
        index = _TextIndex("Skills: Java, Patient Care")
        self.assertTrue(index.contains("Patient Care"))
        self.assertFalse(index.contains("JavaScript"))

    def test_display_name(self):
        self.assertEqual(_display_name("JAMIE RIVERS"), "Jamie Rivers")
        self.assertEqual(_display_name("MARY-ANNE O'NEIL"), "Mary-Anne O'Neil")
        self.assertEqual(_display_name("J A M I E   R I V E R S"), "Jamie Rivers")
        self.assertEqual(_display_name("Jamie McDonald"), "Jamie McDonald")   # mixed case kept as written
        self.assertIsNone(_display_name(None))


if __name__ == "__main__":
    unittest.main()
