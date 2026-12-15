import math
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from recruiter.utils.phrase_match import NormText, clean_term, contains, count, term_regex

# Relative importance of each ranking component (priority order).
# Skills > Job Title > Experience > Other (semantic similarity, location, keyword frequency).
WEIGHTS = {
    "skills": 0.50,
    "title": 0.25,
    "experience": 0.15,
    "other": 0.10,
}

# Match score = share of the recruiter's requirements the resume fulfils (all fulfilled = 100%).
# Each category's weight is split evenly among its requirements, and only categories the recruiter
# actually searched on count. With 5 skills only, each skill is worth 20%.
REQUIREMENT_WEIGHTS = {
    "skill": 0.50,
    "title": 0.25,
    "experience": 0.15,
    "location": 0.10,
}

# Generic words that should not count as a title/keyword match on their own.
GENERIC_TERMS = {"developer", "engineer", "manager", "senior", "junior", "sr", "jr", "lead", "and", "of", "the", "in"}

# Years at which the experience score saturates when no range is requested.
EXPERIENCE_CAP_YEARS = 15.0


_norm = clean_term
_term_regex = term_regex
_contains = contains
_count = count


def _words(phrase: str) -> List[str]:
    return [w for w in re.findall(r"[\w+#.]+", phrase) if w.strip(".")]


@dataclass
class SearchContext:
    """Everything the ranker needs to know about the recruiter's search."""
    target_skills: List[str] = field(default_factory=list)
    title_phrases: List[str] = field(default_factory=list)
    min_experience: Optional[float] = None
    max_experience: Optional[float] = None
    location_parts: List[str] = field(default_factory=list)
    keyword_terms: List[str] = field(default_factory=list)
    # The recruiter's requirements. None = derive from target_skills / title_phrases; "" title = no title requirement.
    requirement_skills: Optional[List[str]] = None
    requirement_title: Optional[str] = None

    def __post_init__(self):
        self.target_skills = list(dict.fromkeys(_norm(s) for s in self.target_skills if _norm(s)))
        self.title_phrases = list(dict.fromkeys(_norm(t) for t in self.title_phrases if _norm(t)))
        self.location_parts = [_norm(p) for p in self.location_parts if _norm(p)]
        self.keyword_terms = list(dict.fromkeys(
            _norm(k) for k in self.keyword_terms if _norm(k) and _norm(k) not in GENERIC_TERMS and len(_norm(k)) > 1
        ))
        if self.requirement_skills is None:
            self.requirement_skills = list(self.target_skills)
        else:
            self.requirement_skills = list(dict.fromkeys(_norm(s) for s in self.requirement_skills if _norm(s)))
        if self.requirement_title is None:
            self.requirement_title = self.title_phrases[0] if len(self.title_phrases) == 1 else ""
        self.requirement_title = _norm(self.requirement_title)

    @property
    def has_requirements(self) -> bool:
        return bool(self.requirement_skills or self.requirement_title or self.location_parts
                    or self.min_experience is not None or self.max_experience is not None)


class RecruiterScoringEngine:
    def __init__(self, weights: Optional[Dict[str, float]] = None):
        self.weights = dict(weights or WEIGHTS)

    async def calculate_vector_score(self, query_embedding: List[float], resume_embedding: List[float]) -> float:
        if not query_embedding or not resume_embedding:
            return 0.0

        a, b = np.array(query_embedding), np.array(resume_embedding)
        denom = np.linalg.norm(a) * np.linalg.norm(b)
        if denom == 0:
            return 0.0
        similarity = np.dot(a, b) / denom
        return float(round(similarity * 100, 2))

    # ---------- Component scores (each returns 0.0 - 1.0) ----------

    def skill_score(self, target_skills: List[str], resume_skills: List[str], raw_text: str):
        """
        Complete phrase first, individual words second. Only whole words count:
        "patient" never matches "outpatient", "care" never matches "career".

        Per requested skill/phrase:
          1.0   exact match with an extracted skill              ("Patient Care")
          0.9   complete phrase inside an extracted skill        ("Patient Care Coordination")
          0.5   complete phrase written in the resume text
          <=0.3 only some/all words found separately in skills   ("Patient Monitoring", "Elderly Care")
          <=0.15 only some/all words found separately in the text
          0.0   not found
        Returns (score, matched_skills, partial_skills). Only complete-phrase matches count as matched.
        """
        if not target_skills:
            return 0.0, [], []

        skills_norm = [_norm(s) for s in resume_skills if _norm(s)]
        skills_blob = " | ".join(skills_norm)  # separator stops a phrase spanning two skills
        raw_norm = _norm(raw_text)

        total, matched, partial = 0.0, [], []
        for ts in target_skills:
            words = _words(ts)
            compact = ts.replace(" ", "") if len(words) > 1 else None  # "patientcare"
            if ts in skills_norm:
                s = 1.0
            elif _contains(ts, skills_blob):
                s = 0.9
            elif _contains(ts, raw_norm) or (compact and (_contains(compact, skills_blob) or _contains(compact, raw_norm))):
                s = 0.5
            elif len(words) > 1:
                in_skills = sum(1 for w in words if _contains(w, skills_blob)) / len(words)
                in_text = sum(1 for w in words if _contains(w, raw_norm)) / len(words)
                s = max(0.3 * in_skills, 0.15 * in_text)
            else:
                s = 0.0

            if s >= 0.5:
                matched.append(ts)
            elif s > 0:
                partial.append(ts)
            total += s
        return total / len(target_skills), matched, partial

    def title_score(self, title_phrases: List[str], resume_title: str, raw_text: str = "") -> float:
        """
          1.0  exact title match
          0.85 complete requested phrase appears in the candidate's title (whole words, in order)
          0.5  complete phrase appears elsewhere in the resume (an earlier role, certifications, ...).
               The parser stores only ONE current title, so this is the only evidence for other roles.
          up to 0.45 only individual words present in the title (whole words only)
        Best score across requested phrases.
        """
        best = self._title_field_score(title_phrases, resume_title)
        if best < 0.5 and raw_text:
            raw_norm = _norm(raw_text)
            if any(_contains(p, raw_norm) for p in title_phrases):
                best = 0.5
        return best

    def _title_field_score(self, title_phrases: List[str], resume_title: str) -> float:
        title = _norm(resume_title)
        if not title_phrases or not title or title in {"unknown", "none", "null", "n/a"}:
            return 0.0

        title_tokens = set(_words(title))
        best = 0.0
        for phrase in title_phrases:
            if title == phrase:
                return 1.0
            if _contains(phrase, title):
                best = max(best, 0.85)
                continue
            tokens = _words(phrase)
            meaningful = [t for t in tokens if t not in GENERIC_TERMS] or tokens
            if not meaningful:
                continue
            overlap = sum(1 for t in meaningful if t in title_tokens) / len(meaningful)
            # Generic words ("developer") add a little only when something meaningful matched too.
            generic_bonus = 0.05 if overlap > 0 and any(t in title_tokens for t in tokens if t in GENERIC_TERMS) else 0.0
            best = max(best, min(0.45, 0.4 * overlap + generic_bonus))
        return best

    def experience_score(self, years, min_exp: Optional[float], max_exp: Optional[float]) -> float:
        """
        With a requested range: 1.0 inside it (slightly favouring the upper end), decaying by distance outside.
        Without a range: more experience scores higher, saturating at EXPERIENCE_CAP_YEARS.
        """
        try:
            years = float(years or 0)
        except (TypeError, ValueError):
            years = 0.0

        if min_exp is None and max_exp is None:
            return min(years, EXPERIENCE_CAP_YEARS) / EXPERIENCE_CAP_YEARS

        lo = min_exp if min_exp is not None else 0.0
        hi = max_exp if max_exp is not None else max(lo, EXPERIENCE_CAP_YEARS)
        if lo <= years <= hi:
            span = hi - lo
            position = (years - lo) / span if span > 0 else 1.0
            return 0.9 + 0.1 * position
        gap = (lo - years) if years < lo else (years - hi)
        return max(0.0, 0.9 - gap / 5.0)

    def keyword_occurrences(self, keyword_terms: List[str], raw_text: str) -> float:
        """
        Complete phrase occurrences count 1.0 each. Words of a multi-word phrase found on their own
        (outside a complete occurrence) count 0.25 each. Whole words only.
        """
        text = _norm(raw_text)
        phrases = sorted((k for k in keyword_terms if len(_words(k)) > 1), key=len, reverse=True)
        singles = [k for k in keyword_terms if len(_words(k)) <= 1]

        total = 0.0
        for p in phrases:
            total += _count(p, text)
            text = _term_regex(p).sub(" ", text)  # don't re-count the phrase's words below
        for s in singles:
            total += _count(s, text)
        loose_words = {w for p in phrases for w in _words(p) if w not in GENERIC_TERMS and len(w) > 1} - set(singles)
        total += 0.25 * sum(_count(w, text) for w in loose_words)
        return total

    def other_score(self, semantic: float, location_parts: List[str], res_data: Dict,
                    keyword_terms: List[str], raw_text: str) -> float:
        """Semantic similarity, location match and (saturating) keyword frequency."""
        parts = [(0.6, max(0.0, min(semantic / 100.0, 1.0)))]

        if location_parts:
            res_loc = {_norm(res_data.get(k)) for k in ("city", "state", "country")}
            parts.append((0.2, 1.0 if any(p in res_loc for p in location_parts) else 0.0))

        if keyword_terms and raw_text:
            occurrences = self.keyword_occurrences(keyword_terms, raw_text)
            # Diminishing returns: keyword stuffing cannot dominate.
            parts.append((0.2, 1.0 - math.exp(-occurrences / 10.0)))

        total_w = sum(w for w, _ in parts)
        return sum(w * s for w, s in parts) / total_w

    # ---------- Combined ----------

    # ---------- Requirement fulfilment ----------

    def term_fulfillment(self, term: str, raw_norm: str, fields_blob: str):
        """
        How well the resume fulfils one searched term (skill / title / boolean keyword).
          1.0  complete phrase present (whole words) - in the text or the extracted fields
          <=0.5 only some/all of its words present separately (partial, never counts as met)
          0.0  missing
        Returns (fulfillment, status, occurrences). occurrences = complete-phrase count in the resume text.
        """
        words = _words(term)
        occurrences = _count(term, raw_norm)
        if len(words) > 1 and not term.endswith("*"):
            occurrences += _count(term.replace(" ", ""), raw_norm)      # "patientcare"
        if occurrences or _contains(term, fields_blob):
            return 1.0, "met", max(occurrences, 1)
        if len(words) > 1:
            in_fields = sum(1 for w in words if _contains(w, fields_blob)) / len(words)
            in_text = sum(1 for w in words if _contains(w, raw_norm)) / len(words)
            partial = max(0.5 * in_fields, 0.25 * in_text)
            if partial > 0:
                return round(partial, 4), "partial", 0
        return 0.0, "missing", 0

    def requirements_for(self, data: Dict, raw_text: str, ctx: SearchContext) -> List[Dict]:
        """One entry per recruiter requirement, with how well this resume fulfils it."""
        raw_norm = _norm(raw_text)
        fields_blob = " | ".join(
            [_norm(x) for x in (data.get("skills") or [])]
            + [_norm(x) for x in (data.get("certifications") or [])]
            + [_norm(data.get("job_title"))]
        )
        reqs = []
        for term in ctx.requirement_skills:
            f, status, occ = self.term_fulfillment(term, raw_norm, fields_blob)
            reqs.append({"type": "skill", "requirement": term, "status": status, "fulfillment": f, "occurrences": occ})
        if ctx.requirement_title:
            f, status, occ = self.term_fulfillment(ctx.requirement_title, raw_norm, fields_blob)
            reqs.append({"type": "title", "requirement": ctx.requirement_title, "status": status, "fulfillment": f, "occurrences": occ})
        if ctx.min_experience is not None or ctx.max_experience is not None:
            try:
                years = float(data.get("experience") or 0)
            except (TypeError, ValueError):
                years = 0.0
            lo = ctx.min_experience if ctx.min_experience is not None else 0.0
            hi = ctx.max_experience if ctx.max_experience is not None else float("inf")
            gap = (lo - years) if years < lo else (years - hi) if years > hi else 0.0
            f = max(0.0, 1.0 - gap / 5.0)
            label = f"{lo:g}-{hi:g} years" if hi != float("inf") else f"{lo:g}+ years"
            reqs.append({"type": "experience", "requirement": label, "status": "met" if f == 1.0 else ("partial" if f > 0 else "missing"),
                         "fulfillment": round(f, 4), "occurrences": 0})
        if ctx.location_parts:
            # Whole-word, like the search filter: "las vegas" is met by "North Las Vegas".
            res_loc = [_norm(data.get(k)) for k in ("city", "state", "country")]
            met = any(_contains(p, loc) for p in ctx.location_parts for loc in res_loc if loc)
            reqs.append({"type": "location", "requirement": ", ".join(ctx.location_parts), "status": "met" if met else "missing",
                         "fulfillment": 1.0 if met else 0.0, "occurrences": 0})
        return reqs

    def coverage(self, reqs: List[Dict]) -> float:
        """Weighted share of requirements fulfilled, 0.0 - 1.0. All fulfilled = exactly 1.0."""
        if not reqs:
            return 0.0
        per_type = {}
        for r in reqs:
            per_type[r["type"]] = per_type.get(r["type"], 0) + 1
        total_w = got = 0.0
        for r in reqs:
            w = REQUIREMENT_WEIGHTS[r["type"]] / per_type[r["type"]]
            total_w += w
            got += w * r["fulfillment"]
        return got / total_w

    def score_candidate(self, res: Dict, raw_text: str, semantic: float, ctx: SearchContext) -> Dict:
        """Computes the weighted match score and writes it (plus a breakdown) onto `res`."""
        data = res.get("extracted_data", {}) or {}
        raw_text = NormText.of(raw_text)  # normalise the resume text once, reused by every component

        skills, matched_skills, partial_skills = self.skill_score(ctx.target_skills, data.get("skills", []) or [], raw_text)
        title = self.title_score(ctx.title_phrases, data.get("job_title", ""), raw_text) if ctx.title_phrases else None
        components = {
            "skills": skills if ctx.target_skills else None,
            "title": title,
            "experience": self.experience_score(data.get("experience", 0), ctx.min_experience, ctx.max_experience),
            "other": self.other_score(semantic, ctx.location_parts, data, ctx.keyword_terms, raw_text),
        }

        # Only components the recruiter actually searched on share the weight.
        active = {k: v for k, v in components.items() if v is not None}
        total_w = sum(self.weights[k] for k in active)
        weighted = sum(self.weights[k] * v for k, v in active.items()) / total_w if total_w else 0.0

        # Relevance: how strong the match is (where the phrase sits, experience, semantic). Used to order ties.
        res["relevance_score"] = round(weighted * 100, 2)

        # Match score: how many of the recruiter's requirements the resume fulfils. All fulfilled = 100%.
        reqs = self.requirements_for(data, raw_text, ctx)
        res["requirements"] = reqs
        res["requirements_met"] = f'{sum(1 for r in reqs if r["status"] == "met")}/{len(reqs)}'
        # Complete-phrase occurrences of every searched keyword in the resume, per keyword
        # (each keyword counted once even if it is both a skill and the title).
        keyword_counts: Dict[str, int] = {}
        for r in reqs:
            if r["type"] in ("skill", "title") and r["requirement"] not in keyword_counts:
                keyword_counts[r["requirement"]] = r["occurrences"]
        res["keyword_counts"] = keyword_counts
        res["keyword_frequency"] = sum(keyword_counts.values())
        res["requirement_coverage"] = round(self.coverage(reqs) * 100, 2) if reqs else res["relevance_score"]
        # Provisional: replaced by the frequency-based score in apply_frequency_scores() once every
        # candidate is scored (it is relative to the most keyword-rich resume of the search).
        res["match_score"] = res["requirement_coverage"]

        res["skill_match_count"] = len(matched_skills)
        # Requested skills/titles found as COMPLETE phrases. Sorted on first, so a complete-phrase match
        # always ranks above resumes that only share individual words.
        res["phrase_match_count"] = len(matched_skills) + (1 if title is not None and title >= 0.5 else 0)
        res["matched_skills"] = matched_skills          # complete phrase found
        res["partial_skills"] = partial_skills          # only individual words found
        res["score_breakdown"] = {k: (round(v * 100, 2) if v is not None else None) for k, v in components.items()}
        return res

    def apply_frequency_scores(self, results: List[Dict]) -> List[Dict]:
        """
        Frequency-based match score. Every searched keyword (each skill, boolean term and the title)
        is counted individually in the resume; the counts are added up into keyword_frequency.
        The resume with the most occurrences scores 100%, every other one proportionally less:
            match_score = keyword_frequency / highest keyword_frequency in this search * 100
        so 15 occurrences -> 100%, 10 -> 66.67%, 0 -> 0%.
        Searches without keywords (only experience / location), or where no resume contains a
        complete searched keyword, keep the requirement-coverage score.
        """
        max_freq = max((r.get("keyword_frequency", 0) for r in results if r.get("keyword_counts")), default=0)
        if max_freq <= 0:
            return results
        for r in results:
            if r.get("keyword_counts"):
                r["match_score"] = round(r.get("keyword_frequency", 0) / max_freq * 100, 2)
        return results

    def sort_results(self, results: List[Dict]) -> List[Dict]:
        """
        1. Match score: frequency of the searched keywords (more occurrences rank higher: 15 > 10)
        2. Keyword frequency (raw count, separates scores that round to the same value)
        3. Requirement coverage: share of the recruiter's requirements fulfilled
        4. More requested phrases matched completely
        5. Relevance score (skills > title > experience > other), then its parts in priority order.
        """
        def key(x):
            b = x.get("score_breakdown", {}) or {}
            return (
                -x.get("match_score", 0),
                -x.get("keyword_frequency", 0),
                -x.get("requirement_coverage", 0),
                -x.get("phrase_match_count", 0),
                -x.get("relevance_score", 0),
                -(b.get("skills") or 0),
                -(b.get("title") or 0),
                -(b.get("experience") or 0),
                -(b.get("other") or 0),
            )
        return sorted(results, key=key)


recruiter_scoring = RecruiterScoringEngine()
