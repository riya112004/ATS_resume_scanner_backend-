import json
import logging
import re
import time
from datetime import datetime
from typing import List, Optional, Tuple

from openai import AsyncOpenAI
from pydantic import BaseModel, Field

from recruiter.core.config import settings
from recruiter.utils.experience_manager import exp_manager

logger = logging.getLogger("resume_parser")

# The full resume text is sent to the model. This cap only protects against
# pathological inputs (e.g. a 200-page PDF); real resumes are far below it.
MAX_RESUME_CHARS = 60000


class WorkExperience(BaseModel):
    company: Optional[str] = None
    job_title: Optional[str] = None
    location: Optional[str] = None
    start_month: Optional[int] = None   # 1-12, None when the resume gives only a year
    start_year: Optional[int] = None
    end_month: Optional[int] = None     # None when current, or when only a year is given
    end_year: Optional[int] = None
    is_current: bool = False            # True only when the resume says Present/Current/etc.
    dates_as_written: Optional[str] = None  # verbatim date text, for auditing


class ResumeData(BaseModel):
    name: Optional[str] = "Unknown"
    email: Optional[str] = None
    phone_number: Optional[str] = None
    links: List[str] = Field(default_factory=list)
    skills: List[str] = Field(default_factory=list)
    certifications: List[str] = Field(default_factory=list)
    education: List[str] = Field(default_factory=list)
    work_experience: List[WorkExperience] = Field(default_factory=list, exclude=True)
    currently_employed: bool = False
    experience: float = 0.0             # total years, used by search filters
    experience_months: int = Field(default=0, exclude=True)
    location_raw: Optional[str] = "Unknown"
    city: Optional[str] = ""
    state: Optional[str] = ""
    country: Optional[str] = ""
    postal_code: Optional[str] = ""
    job_title: Optional[str] = "Unknown"
    parse_warnings: List[str] = Field(default_factory=list, exclude=True)
    parse_usage: Optional[dict] = None  # tokens and estimated USD cost of the AI call


# --- Strict JSON schema: the model cannot add, drop or rename keys. ---------
_NULLABLE_STR = {"type": ["string", "null"]}
_NULLABLE_INT = {"type": ["integer", "null"]}

_RESUME_SCHEMA = {
    "name": "resume_extraction",
    "strict": True,
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "required": [
            "name", "email", "phone_number", "location_raw", "city", "state",
            "country", "postal_code", "job_title",
            "links", "skills", "certifications", "education", "work_experience",
        ],
        "properties": {
            "name": _NULLABLE_STR,
            "email": _NULLABLE_STR,
            "phone_number": _NULLABLE_STR,
            "location_raw": _NULLABLE_STR,
            "city": _NULLABLE_STR,
            "state": _NULLABLE_STR,
            "country": _NULLABLE_STR,
            "postal_code": _NULLABLE_STR,
            "job_title": _NULLABLE_STR,
            "links": {"type": "array", "items": {"type": "string"}},
            "skills": {"type": "array", "items": {"type": "string"}},
            "certifications": {"type": "array", "items": {"type": "string"}},
            "education": {"type": "array", "items": {"type": "string"}},
            "work_experience": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": [
                        "company", "job_title", "location",
                        "start_month", "start_year", "end_month", "end_year",
                        "is_current", "dates_as_written",
                    ],
                    "properties": {
                        "company": _NULLABLE_STR,
                        "job_title": _NULLABLE_STR,
                        "location": _NULLABLE_STR,
                        "start_month": _NULLABLE_INT,
                        "start_year": _NULLABLE_INT,
                        "end_month": _NULLABLE_INT,
                        "end_year": _NULLABLE_INT,
                        "is_current": {"type": "boolean"},
                        "dates_as_written": _NULLABLE_STR,
                    },
                },
            },
        },
    },
}

_SYSTEM_PROMPT = """You are a precise resume data extractor. You copy facts out of resume text. You never guess.

GOLDEN RULE: Extract ONLY what is explicitly written in the resume text. If a value is not written, return null (or an empty list). Never infer, estimate, complete, correct, translate or add anything. An empty field is always better than an invented one.

CONTACT & LOCATION
- name, email, phone_number: copy exactly as written.
- links: profile/portfolio URLs written in the resume (LinkedIn, GitHub, personal site), copied as written.
- location_raw: the candidate's own address/location line as written (not an employer's location).
- city, state, country, postal_code: fill each ONLY if that part is literally written. Do NOT derive a country or state from a city, or a city from a postal code.

job_title: the candidate's current or most recent job title, copied as written. If the resume has no job title, null.

WORK EXPERIENCE - one entry per role (a promotion at the same company is a separate entry). Include jobs, internships, freelance and contract work. Exclude education, academic projects, certifications and volunteering not presented as employment.
- company, job_title, location: copied as written for that role; null if not written. Do not expand abbreviations (keep "TCS" as "TCS").
- dates_as_written: copy that role's date text exactly as it appears (e.g. "Mar 2019 - Present", "2017 – 2019", "06/2020 to 08/2022").
- Extract dates only when they are explicitly associated with that work role. Do not infer role dates or experience duration from an objective, profile, summary, or stated total-years claim.
- start_month / end_month: integer 1-12, ONLY when a month is written (name, abbreviation or number, e.g. "Mar", "March", "03/2019"). If only a year is written, the month is null. A season ("Summer 2019") gives a null month. NEVER default a month to 1 or any other value.
- start_year / end_year: four-digit year, only when written. Convert a written two-digit year such as '19 to 2019.
- is_current: true ONLY when the end is written as Present, Current, Now, Till date, To date, Ongoing, or the role is explicitly described as current. When is_current is true, end_month and end_year MUST be null.
- If a role has a start date but no end date and nothing says it is current, set is_current false and leave end_month and end_year null.
- Do not compute, adjust or reorder dates. Copy them as given.

SKILLS
- Read the ENTIRE resume, not just the skills section: every experience bullet, project, summary and certification line. A tool mentioned only inside a bullet (e.g. "Built dashboards in Tableau" -> "Tableau") is a skill.
- List each skill, tool, technology, programming language, platform and methodology as a SEPARATE item. Split grouped entries: "AWS (S3, Glue, Redshift)" -> "AWS", "S3", "Glue", "Redshift". Leave out category labels such as "Languages:" or "Tools:".
- Copy each skill as written. Do not expand acronyms, do not add synonyms or related technologies, do not translate.
- Do NOT infer skills from duties or job titles (e.g. "led a team of 5" does not mean "Leadership" unless that word is written).
- No duplicates.

CERTIFICATIONS: one string per certification or licence, copied as written (including the year if written).

EDUCATION: one string per qualification, copied as written (degree, field, institution, year if written)."""


class _TextIndex:
    """Normalised view of the resume text, used to verify the model copied
    values that actually exist in it instead of inventing or rewriting them."""

    def __init__(self, raw_text: str):
        self.raw_lower = raw_text.lower()
        self.norm = f" {self._norm(raw_text)} "
        tokens = self.norm.split()
        # Joined neighbours, so "NodeJS" matches "Node JS" / "Node.js" in the text.
        self.joined = {a + b for a, b in zip(tokens, tokens[1:])}
        self.joined |= {a + b + c for a, b, c in zip(tokens, tokens[1:], tokens[2:])}
        self.digits = re.sub(r"\D", "", raw_text)
        self.no_space = re.sub(r"\s+", "", self.raw_lower)
        # Letter-spaced headings ("J A M I I Y A  E V E N S") joined into one token each, so a value
        # written that way is still found. Only runs of 4+ single characters are joined.
        self.spaced_runs = {
            m.group(0).replace(" ", "")
            for m in re.finditer(r"(?<!\S)(?:[a-z0-9] ){3,}[a-z0-9](?!\S)", self.norm)
        }

    @staticmethod
    def _norm(s: str) -> str:
        # Keep + and # so "C++" and "C#" survive.
        return " ".join(re.sub(r"[^a-z0-9+#]+", " ", str(s).lower()).split())

    def contains(self, value: Optional[str]) -> bool:
        needle = self._norm(value or "")
        if not needle:
            return False
        if f" {needle} " in self.norm:
            return True
        squashed = needle.replace(" ", "")
        if squashed in self.joined or squashed in self.spaced_runs:
            return True
        return f" {squashed} " in self.norm

    def contains_verbatim(self, value: str) -> bool:
        return re.sub(r"\s+", "", value.lower()) in self.no_space

    def contains_phone(self, phone: str) -> bool:
        digits = re.sub(r"\D", "", phone)
        return len(digits) >= 6 and digits in self.digits

    def contains_year(self, year: int) -> bool:
        if re.search(rf"(?<!\d){year}(?!\d)", self.raw_lower):
            return True
        # Two-digit forms such as '19, ’19 or 03/19.
        yy = f"{year % 100:02d}"
        return bool(re.search(rf"['’‘/]\s?{yy}(?!\d)", self.raw_lower))


def _display_name(name: Optional[str]) -> Optional[str]:
    """
    Names written in capitals or letter-spaced for a decorative heading are stored readably:
    'JAMIIYA EVENS' -> 'Jamiiya Evens'. Names already in mixed case are kept exactly as written.
    """
    if not name:
        return name
    tokens = name.split()
    if len(tokens) >= 4 and all(len(t) == 1 for t in tokens):
        # 'J A M I I Y A   E V E N S': wider whitespace separates the words
        name = " ".join(w.replace(" ", "") for w in re.split(r"\s{2,}", name.strip()))
    name = " ".join(name.split())
    if any(c.isalpha() for c in name) and name == name.upper():
        name = re.sub(r"[^\W\d_]+", lambda m: m.group(0).capitalize(), name.lower())
    return name


def _is_blank(value) -> bool:
    return value is None or str(value).strip().lower() in {"", "unknown", "none", "null", "n/a", "na"}


def is_valid_candidate_details(name, email) -> bool:
    """Require a verifiable name and valid email on every uploaded resume."""
    if _is_blank(name) or _is_blank(email):
        return False
    return bool(re.search(r"^[^@\s]+@[^@\s]+\.[^@\s]+$", str(email).strip()))


class AIParser:
    def __init__(self):
        # Explicit timeout: without it a stalled request can block an upload worker for 10+ minutes.
        self.client = AsyncOpenAI(api_key=settings.OPENAI_API_KEY, timeout=90.0, max_retries=2)

    @staticmethod
    def _usage_report(response, seconds: float) -> dict:
        usage = response.usage
        prompt = getattr(usage, "prompt_tokens", 0) or 0
        completion = getattr(usage, "completion_tokens", 0) or 0
        details = getattr(usage, "prompt_tokens_details", None)
        cached = (getattr(details, "cached_tokens", 0) or 0) if details else 0
        cost = (
            (prompt - cached) * settings.AI_INPUT_COST_PER_1M
            + cached * settings.AI_CACHED_INPUT_COST_PER_1M
            + completion * settings.AI_OUTPUT_COST_PER_1M
        ) / 1_000_000
        return {
            "model": response.model,
            "prompt_tokens": prompt,
            "cached_prompt_tokens": cached,
            "completion_tokens": completion,
            "total_tokens": prompt + completion,
            "cost_usd": round(cost, 6),
            "seconds": round(seconds, 2),
        }

    async def _call_model(self, text: str) -> Tuple[dict, dict]:
        started = time.monotonic()
        response = await self.client.chat.completions.create(
            model=settings.AI_MODEL,
            temperature=0,
            response_format={"type": "json_schema", "json_schema": _RESUME_SCHEMA},
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": f"Resume text:\n<<<\n{text}\n>>>"},
            ],
        )
        message = response.choices[0].message
        if getattr(message, "refusal", None):
            raise ValueError(f"Model refused to parse the resume: {message.refusal}")
        if response.choices[0].finish_reason == "length":
            raise ValueError("Model output was cut off before the extraction finished.")
        usage = self._usage_report(response, time.monotonic() - started)
        logger.info(
            f"Resume parse usage: {usage['prompt_tokens']} in ({usage['cached_prompt_tokens']} cached) + "
            f"{usage['completion_tokens']} out = {usage['total_tokens']} tokens, "
            f"${usage['cost_usd']:.6f}, {usage['seconds']}s"
        )
        return json.loads(message.content), usage

    # --- Verification: drop anything that is not actually in the resume. ----

    def _verified_text(self, value, index: _TextIndex, label: str, warnings: List[str]) -> Optional[str]:
        if _is_blank(value):
            return None
        value = str(value).strip()
        if index.contains(value):
            return value
        warnings.append(f"Dropped {label} '{value}': not found in resume text.")
        return None

    def _verified_year(self, year, index: _TextIndex, label: str, warnings: List[str]) -> Optional[int]:
        if year is None:
            return None
        try:
            year = int(year)
        except (TypeError, ValueError):
            return None
        if not 1950 <= year <= datetime.now().year + 1:
            warnings.append(f"Dropped implausible {label} {year}.")
            return None
        if not index.contains_year(year):
            warnings.append(f"Dropped {label} {year}: not found in resume text.")
            return None
        return year

    @staticmethod
    def _valid_month(month) -> Optional[int]:
        try:
            month = int(month)
        except (TypeError, ValueError):
            return None
        return month if 1 <= month <= 12 else None

    def _clean_work_entry(self, raw: dict, index: _TextIndex, warnings: List[str]) -> WorkExperience:
        where = raw.get("company") or raw.get("job_title") or "a role"
        entry = WorkExperience(
            company=self._verified_text(raw.get("company"), index, "company", warnings),
            job_title=self._verified_text(raw.get("job_title"), index, f"job title at {where}", warnings),
            location=self._verified_text(raw.get("location"), index, f"location at {where}", warnings),
            start_year=self._verified_year(raw.get("start_year"), index, f"start year at {where}", warnings),
            end_year=self._verified_year(raw.get("end_year"), index, f"end year at {where}", warnings),
            is_current=bool(raw.get("is_current")),
            dates_as_written=None if _is_blank(raw.get("dates_as_written")) else str(raw["dates_as_written"]).strip(),
        )
        # A month without its year is meaningless.
        entry.start_month = self._valid_month(raw.get("start_month")) if entry.start_year else None
        entry.end_month = self._valid_month(raw.get("end_month")) if entry.end_year else None

        if entry.is_current and entry.end_year:
            # The resume gives an explicit end date; that wins over the "current" flag.
            warnings.append(f"{where}: marked current but has an end date; treated as ended.")
            entry.is_current = False
        return entry

    # --- Experience: computed in Python from the verified dates. ------------

    def _experience_from_entries(self, entries: List[WorkExperience], warnings: List[str]) -> dict:
        """
        Only roles with a start year and either an end year or is_current are
        counted. Roles with a missing end date (and not current) are skipped,
        never assumed to be ongoing. When a month is not written, January is
        used for the calculation only; the stored entry keeps month = null.
        """
        now = datetime.now()
        intervals = []
        for e in entries:
            label = e.company or e.job_title or "a role"
            if not e.start_year:
                if e.end_year or e.is_current:
                    warnings.append(f"{label}: no start date written; not counted in total experience.")
                continue
            if not e.end_year and not e.is_current:
                warnings.append(f"{label}: no end date and not marked current; not counted in total experience.")
                continue

            start_m = e.start_month or 1
            if e.is_current:
                end_str = "Present"
                end_key = (now.year, now.month)
            else:
                end_m = e.end_month or 1
                end_str = f"{e.end_year}-{end_m:02d}"
                end_key = (e.end_year, end_m)

            if (e.start_year, start_m) > end_key:
                warnings.append(f"{label}: start date is after end date; not counted in total experience.")
                continue
            if (e.start_year, start_m) > (now.year, now.month):
                warnings.append(f"{label}: start date is in the future; not counted in total experience.")
                continue
            if not e.start_month or (not e.is_current and not e.end_month):
                warnings.append(f"{label}: month not written; year-only dates used for total experience.")

            intervals.append({"start_date": f"{e.start_year}-{start_m:02d}", "end_date": end_str})

        return exp_manager.calculate_total_experience(intervals)

    async def parse_resume_text(self, text: str) -> ResumeData:
        """
        Sends the full resume text to the model under a strict JSON schema,
        verifies every extracted value against the text, and calculates total
        experience from the verified dates.
        """
        if not text or not text.strip():
            raise ValueError("Resume text is empty.")
        if len(text) > MAX_RESUME_CHARS:
            logger.warning(f"Resume text is {len(text)} chars; truncating to {MAX_RESUME_CHARS}.")
            text = text[:MAX_RESUME_CHARS]

        try:
            raw, usage = await self._call_model(text)
        except Exception as e:
            logger.error(f"Error parsing resume: {e}")
            raise ValueError(f"Failed to parse resume with AI: {e}")

        index = _TextIndex(text)
        warnings: List[str] = []

        # Contact details
        name = _display_name(self._verified_text(raw.get("name"), index, "name", warnings))
        email = None if _is_blank(raw.get("email")) else str(raw["email"]).strip()
        if email and not index.contains_verbatim(email):
            warnings.append(f"Dropped email '{email}': not found in resume text.")
            email = None
        phone = None if _is_blank(raw.get("phone_number")) else str(raw["phone_number"]).strip()
        if phone and not index.contains_phone(phone):
            warnings.append(f"Dropped phone '{phone}': not found in resume text.")
            phone = None

        # Location: each part kept only if literally written
        location_raw = self._verified_text(raw.get("location_raw"), index, "location", warnings)
        if location_raw:
            location_raw = re.sub(r"\s+([,.;])", r"\1", " ".join(location_raw.split()))  # "Raleigh , NC" -> "Raleigh, NC"
        city = self._verified_text(raw.get("city"), index, "city", warnings)
        state = self._verified_text(raw.get("state"), index, "state", warnings)
        country = self._verified_text(raw.get("country"), index, "country", warnings)
        postal_code = self._verified_text(raw.get("postal_code"), index, "postal code", warnings)

        job_title = self._verified_text(raw.get("job_title"), index, "job title", warnings)

        # Skills: keep only those written in the resume, de-duplicated
        skills: List[str] = []
        seen = set()
        for s in raw.get("skills") or []:
            if _is_blank(s):
                continue
            s = str(s).strip()
            key = s.lower()
            if key in seen:
                continue
            seen.add(key)
            if index.contains(s):
                skills.append(key)
            else:
                warnings.append(f"Dropped skill '{s}': not found in resume text.")

        education = [str(e).strip() for e in (raw.get("education") or []) if not _is_blank(e)]

        certifications = []
        for c in raw.get("certifications") or []:
            c = self._verified_text(c, index, "certification", warnings)
            if c and c not in certifications:
                certifications.append(c)

        links = []
        for link in raw.get("links") or []:
            if _is_blank(link):
                continue
            link = str(link).strip()
            if index.contains_verbatim(link):
                if link not in links:
                    links.append(link)
            else:
                warnings.append(f"Dropped link '{link}': not found in resume text.")

        work: List[WorkExperience] = []
        for w in raw.get("work_experience") or []:
            entry = self._clean_work_entry(w, index, warnings)
            # Nothing verifiable left (fabricated role): don't store an empty shell.
            if not (entry.company or entry.job_title or entry.start_year or entry.end_year):
                warnings.append(f"Dropped work entry {w.get('company') or w.get('job_title')!r}: nothing in it was found in resume text.")
                continue
            work.append(entry)

        # Validity check: a resume must contain a verifiable name and email.
        if not is_valid_candidate_details(name, email):
            missing = []
            if _is_blank(name):
                missing.append("name")
            if _is_blank(email):
                missing.append("email")
            elif not re.search(r"^[^@\s]+@[^@\s]+\.[^@\s]+$", str(email).strip()):
                missing.append("valid email")
            raise ValueError(
                "Invalid resume content. Missing or invalid candidate details: "
                + ", ".join(missing)
                + "."
            )

        # Total experience from verified dates
        exp_result = self._experience_from_entries(work, warnings)
        final_experience = exp_result["decimal"]
        experience_months = exp_result["total_months"]

        if warnings:
            logger.info(f"Resume parse warnings for {name or 'unknown candidate'}: {warnings}")

        return ResumeData(
            name=name or "Unknown",
            email=email,
            phone_number=phone,
            links=links,
            skills=skills,
            certifications=certifications,
            education=education,
            work_experience=work,
            currently_employed=any(w.is_current for w in work),
            experience=final_experience,
            experience_months=experience_months,
            location_raw=location_raw or "Unknown",
            city=city or "",
            state=state or "",
            country=country or "",
            postal_code=postal_code or "",
            job_title=job_title or "Unknown",
            parse_warnings=warnings,
            parse_usage=usage,
        )


parser = AIParser()
