import asyncio
import logging
import re
from math import ceil
from typing import Optional

import numpy as np
from bson import ObjectId
from bson.errors import InvalidId
from fastapi import APIRouter, HTTPException, Query

from recruiter.core.config import settings
from recruiter.core.database import db
from recruiter.services.boolean_search import BooleanQueryError, boolean_engine
from recruiter.services.embedding_cache import resume_embedding_cache, resume_text_cache
from recruiter.services.embeddings import embedding_service
from recruiter.services.scoring_engine import SearchContext, recruiter_scoring
from recruiter.services.search_cache import collection_fingerprint, search_result_cache
from recruiter.utils.phrase_match import NormText, clean_term, mongo_word_regex

logger = logging.getLogger("recruiter_api")
router = APIRouter()


def get_strict_skill_regex(skill: str):
    """Whole-word match: 'patient' does not pull in 'outpatient', 'java' does not pull in 'javascript'."""
    return mongo_word_regex(skill)


def normalize_val(val: str) -> str:
    if not val:
        return ""
    return str(val).strip().lower()


def is_valid_location_query(query: str) -> bool:
    if not query:
        return False
    clean_q = normalize_val(query)
    junk = ["unknown", "n/a", "none", "undefined", "null", "na", "n / a"]
    return len(clean_q) >= 3 and clean_q not in junk

@router.get("/search")
async def search_resumes(
    query: Optional[str] = Query(None),
    min_experience: Optional[float] = None,
    max_experience: Optional[float] = None,
    location: Optional[str] = None,
    skills: Optional[str] = None,
    job_title: Optional[str] = None,
    is_boolean: bool = Query(False),
    match_all: bool = Query(False),
    current_page: int = Query(1, ge=1),
    limit: int = Query(10, ge=1, le=100),
    user_id: Optional[str] = Query(None),
):
    # Auto-detect Boolean syntax in job_title: only UPPERCASE operators count,
    # so "Research and Development Manager" stays a normal title search.
    boolean_ops = r'\b(?:AND|OR|NOT|NOR|XOR|NAND|XNOR)\b'
    if job_title and re.search(boolean_ops, job_title):
        logger.info(f"Boolean syntax detected in job_title. Auto-switching to boolean mode.")
        is_boolean = True
        query = f"({query}) AND ({job_title})" if query else job_title
        job_title = None

    # Same for skills: "CNA OR patient care" is a boolean query, not one skill named "cna or patient care".
    if skills and re.search(boolean_ops, skills):
        logger.info(f"Boolean syntax detected in skills. Auto-switching to boolean mode.")
        is_boolean = True
        query = f"({query}) AND ({skills})" if query else skills
        skills = None

    # 'query' is only used by boolean search; without this it was silently ignored and ALL resumes came back.
    if query and query.strip() and not is_boolean:
        logger.info(f"'query' given without is_boolean. Auto-switching to boolean mode.")
        is_boolean = True

    mongo_filter = {}
    combined_filters = []

    # Parse & validate the boolean query once; a bad query is a clear 400, not silently 0 results.
    parsed_query = None
    if is_boolean and query:
        try:
            parsed_query = boolean_engine.parse(query)
        except BooleanQueryError as e:
            raise HTTPException(status_code=400, detail=e.to_dict())
    
    # --- 1. Boolean Search Logic ---
    if is_boolean:
        # Use ONLY the 'query' parameter for the Boolean logic
        if query:
            # Pre-filter in MongoDB with what every match MUST contain (built from the query tree).
            # Negated terms are left to the exact evaluator, so no real match is ever dropped.
            mongo_filter = boolean_engine.mongo_prefilter(parsed_query) or {}
            logger.info(f"Boolean Mode activated. Query: {query} -> {parsed_query.canonical}")
        
        # Apply strict experience/location filters if provided along with boolean query
        extra_filters = []
        if min_experience is not None or max_experience is not None:
            exp_filter = {}
            if min_experience is not None: exp_filter["$gte"] = min_experience
            if max_experience is not None: exp_filter["$lte"] = max_experience
            extra_filters.append({"extracted_data.experience": exp_filter})
        
        if location and is_valid_location_query(location):
            search_loc_parts = [p.strip() for p in location.split(",")]
            loc_conditions = []
            for part in search_loc_parts:
                p_esc = re.escape(part)
                loc_conditions.extend([
                    {"extracted_data.city": {"$regex": p_esc, "$options": "i"}},
                    {"extracted_data.state": {"$regex": p_esc, "$options": "i"}},
                    {"extracted_data.country": {"$regex": p_esc, "$options": "i"}}
                ])
            if loc_conditions: extra_filters.append({"$or": loc_conditions})
        
        if extra_filters:
            if mongo_filter: mongo_filter = {"$and": [mongo_filter] + extra_filters}
            else: mongo_filter = {"$and": extra_filters} if len(extra_filters) > 1 else extra_filters[0]

    # --- 2. Standard Search Logic (is_boolean=False) ---
    else:
        if min_experience is not None or max_experience is not None:
            exp_filter = {}
            if min_experience is not None: exp_filter["$gte"] = min_experience
            if max_experience is not None: exp_filter["$lte"] = max_experience
            combined_filters.append({"extracted_data.experience": exp_filter})

        if skills:
            skill_queries = [clean_term(s) for s in skills.split(",") if clean_term(s)]
            all_conditions = []
            for s_query in skill_queries:
                sub_parts = s_query.split()
                if not sub_parts: continue
                # Word matches in the extracted skills list (ranked lower) ...
                sub_conditions = [{"extracted_data.skills": {"$regex": get_strict_skill_regex(part), "$options": "i"}} for part in sub_parts]
                # ... OR the complete phrase anywhere in the resume (certifications, work history, ...),
                # exactly as Boolean search matches it. Without this, resumes whose phrase the parser
                # did not copy into `skills` were silently missing from Normal search.
                sub_conditions.append(boolean_engine.phrase_condition(s_query))
                all_conditions.append({"$or": sub_conditions})
            if all_conditions: combined_filters.append({"$and" if match_all else "$or": all_conditions})

        if location and is_valid_location_query(location):
            search_loc_parts = [p.strip() for p in location.split(",")]
            loc_conditions = []
            for part in search_loc_parts:
                p_esc = re.escape(part)
                loc_conditions.extend([
                    {"extracted_data.city": {"$regex": p_esc, "$options": "i"}},
                    {"extracted_data.state": {"$regex": p_esc, "$options": "i"}},
                    {"extracted_data.country": {"$regex": p_esc, "$options": "i"}}
                ])
            if loc_conditions: combined_filters.append({"$or": loc_conditions})

        if job_title:
            title_tokens = re.findall(r'\w+', job_title.lower())
            if title_tokens:
                job_conditions = [{"extracted_data.job_title": {"$regex": mongo_word_regex(t), "$options": "i"}} for t in title_tokens]
                # The complete title phrase anywhere in the resume also matches (same rule as Boolean search):
                # the parser stores only ONE current title, so earlier/other roles were invisible before.
                job_conditions.append(boolean_engine.phrase_condition(job_title))
                combined_filters.append({"$or": job_conditions})

        if combined_filters:
            mongo_filter = {"$and": combined_filters} if len(combined_filters) > 1 else combined_filters[0]

    # --- Owner scope: with a user_id, only resumes that user uploaded are searched ---
    user_id = user_id.strip() if user_id and user_id.strip() else None
    if user_id:
        try:
            user_id = ObjectId(user_id)
        except InvalidId as exc:
            raise HTTPException(status_code=400, detail="user_id must be a valid MongoDB ObjectId.") from exc
        mongo_filter = {"$and": [{"user_id": user_id}, mongo_filter]} if mongo_filter else {"user_id": user_id}

    # --- 3. EXECUTION & ACCURACY PRUNING ---
    collection = db.db["recruiter's resume"]

    # Paging through the same search reuses its ranked result list while the collection is unchanged.
    cache_key = (query if is_boolean else None, is_boolean, min_experience, max_experience, location,
                 skills, job_title, match_all, str(user_id) if user_id else None)
    fingerprint = await collection_fingerprint(collection)
    final_list = search_result_cache.get(cache_key, fingerprint)
    if final_list is None:
        final_list = await _run_search(collection, mongo_filter, parsed_query, skills, job_title, location,
                                       min_experience, max_experience)
        search_result_cache.put(cache_key, fingerprint, final_list)

    # --- Page-based Pagination Logic ---
    total_count = len(final_list)
    total_pages = ceil(total_count / limit) if total_count > 0 else 1
    start_idx = (current_page - 1) * limit
    paginated_results = final_list[start_idx : start_idx + limit]

    return {
        "metadata": {
            "total_records": total_count, "total_pages": total_pages, "current_page": current_page, "limit": limit,
            **({"boolean_query": parsed_query.canonical, "warnings": parsed_query.warnings} if parsed_query else {}),
        },
        "results": paginated_results
    }


async def _run_search(collection, mongo_filter, parsed_query, skills, job_title, location,
                      min_experience, max_experience):
    """Fetches, verifies and ranks every matching resume; returns the complete sorted result list."""
    scored_results = []
    # Strip boolean operators from embedding text so "NOT/AND/OR" don't distort semantic score
    if parsed_query:
        clean_keywords = boolean_engine.extract_positive_terms(parsed_query)
        search_emb_text = " ".join(clean_keywords)
    else:
        search_emb_text = f"{job_title or ''} {skills or ''} {location or ''}".strip()

    async def _query_embedding():
        return await embedding_service.generate_embedding(search_emb_text) if search_emb_text else None

    # Fetch resumes WITHOUT their embedding vectors and text (the two largest fields) while the query
    # embedding is computed; both come from in-memory caches that refetch only new/changed resumes.
    all_resumes, query_embedding = await asyncio.gather(
        collection.find(mongo_filter, {"embedding": 0, "raw_content": 0}).sort("extracted_data.experience", -1).to_list(length=10000),
        _query_embedding(),
    )
    query_vec = np.array(query_embedding) if query_embedding else None
    query_norm = float(np.linalg.norm(query_vec)) if query_vec is not None else 0.0
    await asyncio.gather(
        resume_text_cache.ensure(collection, all_resumes),
        resume_embedding_cache.ensure(collection, all_resumes) if query_vec is not None else asyncio.sleep(0),
    )
    search_loc_parts = [p.strip() for p in location.split(",")] if location and is_valid_location_query(location) else []

    # Ranking context: Skills > Job Title > Experience > Other
    explicit_skills = [clean_term(s) for s in skills.split(",") if clean_term(s)] if skills else []
    if parsed_query:
        boolean_terms = boolean_engine.extract_positive_terms(parsed_query)
        target_skills = explicit_skills or boolean_terms
        title_phrases = [job_title] if job_title else boolean_terms
        keyword_terms = boolean_terms
    else:
        target_skills = explicit_skills
        title_phrases = [job_title] if job_title else []
        # Phrases kept whole: complete "patient care" counts fully, lone "patient" only partially
        keyword_terms = explicit_skills + ([clean_term(job_title)] if job_title else [])
    rank_ctx = SearchContext(
        target_skills=target_skills,
        title_phrases=title_phrases,
        min_experience=min_experience,
        max_experience=max_experience,
        location_parts=search_loc_parts,
        keyword_terms=keyword_terms,
        # Requirements the match score is measured against (each counted once):
        #   boolean -> every wanted term (not under NOT) + explicit skills; title only if given separately
        #   normal  -> each comma-separated skill + the job title
        requirement_skills=(explicit_skills + boolean_terms) if parsed_query else explicit_skills,
        requirement_title=job_title or "",
    )

    all_boolean_terms = boolean_engine.extract_keywords(parsed_query) if parsed_query else []

    for res in all_resumes:
        # Resume text, already normalised once (lowercase, collapsed whitespace) and cached.
        clean_text = resume_text_cache.get(res["_id"])
        raw_text = NormText.from_collapsed(clean_text)  # == clean_term(raw_content), as scoring expects

        # Mandatory Strict Validation for Boolean Mode
        if parsed_query:
            eval_result = boolean_engine.evaluate_query(parsed_query, clean_text, preprocessed=True)
            if not eval_result.get("matched", False):
                logger.debug("PRUNED - %s failed strict boolean evaluation.", res.get("filename"))
                continue

            # Debug fields for Boolean mode
            res["boolean_matched"] = True
            res["matched_terms"] = [kw for kw in all_boolean_terms if boolean_engine.phrase_exists(kw, clean_text)]
            res["wildcard_terms"] = [kw for kw in all_boolean_terms if kw.endswith("*")]
            res["boolean_expression"] = eval_result.get("expression")

        doc_id = res["_id"]
        res["_id"] = str(doc_id)
        if res["resumeURL"].startswith("/uploads/"): res["resumeURL"] = f"{settings.BASE_URL}{res['resumeURL']}"

        vector_score = resume_embedding_cache.vector_score(doc_id, query_vec, query_norm)

        res["semantic_score"] = round(vector_score, 2)

        # Weighted relevance: Skills (50%) > Job Title (25%) > Experience (15%) > Other (10%)
        recruiter_scoring.score_candidate(res, raw_text, vector_score, rank_ctx)

        res.pop("embedding", None)
        res.pop("raw_content", None)
        res.pop("updated_at", None)
        if res.get("user_id") is not None:
            res["user_id"] = str(res["user_id"])
        scored_results.append(res)

    # Frequency-based match score (relative to the most keyword-rich resume), then sort
    # (same ranking for boolean and standard search)
    recruiter_scoring.apply_frequency_scores(scored_results)
    return recruiter_scoring.sort_results(scored_results)
