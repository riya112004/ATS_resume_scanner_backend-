"""Regression tests for Boolean/phrase matching issues found by testing against the real resume data."""
import re
import unittest

from recruiter.services.boolean_search import boolean_engine
from recruiter.services.search_cache import SearchResultCache
from recruiter.utils.phrase_match import NormText, clean_term, mongo_word_regex


def _mongo_like(pattern: str, text: str) -> bool:
    """MongoDB's regex engine treats \\s and \\w as ASCII only; emulate that with re.ASCII."""
    return bool(re.search(pattern, text, re.IGNORECASE | re.ASCII))


class MongoPrefilterTests(unittest.TestCase):
    def test_phrase_with_no_break_space_passes_prefilter(self):
        text = "Skills: customer\u00a0service, sales"
        self.assertTrue(_mongo_like(mongo_word_regex("customer service"), text))
        self.assertTrue(boolean_engine.evaluate_query("customer service AND sales", text)["matched"])

    def test_prefilter_still_whole_word(self):
        pattern = mongo_word_regex("patient care")
        self.assertTrue(_mongo_like(pattern, "patient-care and patient care"))
        self.assertFalse(_mongo_like(pattern, "outpatient careers"))

    def test_prefilter_accepts_both_apostrophes(self):
        pattern = mongo_word_regex("alzheimer's care")
        self.assertTrue(_mongo_like(pattern, "Alzheimer’s care"))
        self.assertTrue(_mongo_like(pattern, "Alzheimer's care"))


class ApostropheTests(unittest.TestCase):
    def test_straight_query_matches_curly_resume(self):
        self.assertTrue(boolean_engine.evaluate_query("alzheimer's", "Experienced in Alzheimer’s care")["matched"])

    def test_curly_query_matches_straight_resume(self):
        self.assertTrue(boolean_engine.evaluate_query("alzheimer’s care", "Alzheimer's care unit")["matched"])

    def test_clean_term_and_preprocess_agree(self):
        raw = "  Alzheimer’s   Care  "
        self.assertEqual(clean_term(raw), "alzheimer's care")
        self.assertEqual(NormText.from_collapsed(boolean_engine.preprocess_text(raw)), clean_term(raw))


class SearchResultCacheTests(unittest.TestCase):
    def test_reused_only_while_collection_unchanged(self):
        cache = SearchResultCache(ttl=60)
        cache.put(("q",), (10, "t1"), [{"_id": "a"}])
        self.assertEqual(cache.get(("q",), (10, "t1")), [{"_id": "a"}])
        self.assertIsNone(cache.get(("q",), (11, "t2")))   # a resume was added / changed
        self.assertIsNone(cache.get(("q",), (10, "t1")))   # stale entry was dropped

    def test_expires(self):
        cache = SearchResultCache(ttl=-1)  # every entry is already past its lifetime
        cache.put(("q",), 1, [])
        self.assertIsNone(cache.get(("q",), 1))


if __name__ == "__main__":
    unittest.main()
