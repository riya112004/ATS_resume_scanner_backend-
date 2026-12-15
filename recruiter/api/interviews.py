import asyncio
import logging
import os
import re
from typing import Dict, Optional
from urllib.parse import urlparse

from fastapi import APIRouter, Form, HTTPException, Query

from recruiter.core.config import settings
from recruiter.core.database import db
from recruiter.services.interview_engine import InterviewSession, interview_engine
from recruiter.utils.extractor import extract_text_from_file

logger = logging.getLogger("recruiter_api")
router = APIRouter()

# --- Interview Session Store ---
interview_sessions: Dict[str, InterviewSession] = {}

def _find_question(session, question_id):
    for b in session.batches.values():
        for q in b:
            if q.get("id") == question_id:
                return q
    return None

@router.post("/interview/questions")
async def get_interview_questions(
    resume_url: str = Form(...),
    job_title: str = Form(...),
    job_description: str = Form(...),
    experience: float = Form(...),
    session_id: Optional[str] = Form(None),
    batch: Optional[int] = Form(None),
    question_type: Optional[str] = Form(None)
):
    if experience < 0 or experience > 60:
        raise HTTPException(status_code=400, detail="Experience must be between 0 and 60 years")
    level = "fresher" if experience <= 1 else "intermediate" if experience <= 4 else "expert"

    def format_questions(q_list):
        return [{
            "id": q.get("id"), "type": q.get("type"),
            "skill": q.get("skill"), "difficulty": q.get("difficulty"),
            "question": q.get("question"), "has_answer": q.get("answer") is not None,
            "batch": q.get("batch", 1)
        } for q in q_list]

    # If session_id provided, return specific batch
    if session_id:
        session = interview_sessions.get(session_id)
        if not session:
            raise HTTPException(status_code=404, detail="Session not found")
        target = batch if batch else (session.max_batch_generated + 1)
        q_list = await interview_engine.get_batch(session, session.resume_text, target, session.question_type)
        return {
            "session_id": session.session_id,
            "experience": experience,
            "batch": target,
            "total_batches": session.max_batch_generated,
            "has_next": len(session.batches.get(target, [])) > 0,
            "questions": format_questions(q_list)
        }

    # No session_id → create new session + first batch
    parsed = urlparse(resume_url)
    search_url = parsed.path if parsed.path else resume_url
    filename = os.path.basename(search_url)

    target_collections = ["recruiter's resume", "jobapplications", "internaljobapplications"]
    resume_doc = None
    for coll_name in target_collections:
        resume_doc = await db.db[coll_name].find_one({
            "$or": [
                {"resumeURL": {"$regex": search_url, "$options": "i"}},
                {"resumeUrl": {"$regex": search_url, "$options": "i"}},
                {"resumeURL": {"$regex": filename, "$options": "i"}},
                {"resumeUrl": {"$regex": filename, "$options": "i"}}
            ]
        })
        if resume_doc:
            break

    if not resume_doc:
        raise HTTPException(status_code=404, detail="Resume not found")

    resume_text = resume_doc.get("raw_content", "")
    if not resume_text:
        file_name = os.path.basename(resume_url)

        # 1. Try local disk
        file_path = os.path.join(settings.UPLOAD_DIR, "resumes", file_name)
        if os.path.exists(file_path):
            resume_text = await extract_text_from_file(file_path=file_path)
        else:
            # 2. Use the frontend-provided resume_url directly (always full URL)
            download_url = resume_url
            try:
                import urllib.request
                import ssl
                ctx = ssl._create_unverified_context()
                resp = await asyncio.to_thread(urllib.request.urlopen, download_url, timeout=15, context=ctx)
                file_bytes = resp.read()
                resume_text = await extract_text_from_file(file_content=file_bytes, filename=file_name)
            except Exception as e:
                logger.warning(f"Failed to download resume from URL {download_url}: {e}")

    if not resume_text:
        raise HTTPException(status_code=400, detail="Resume raw content not found")
    applicant_data = resume_doc.get("applicant")
    applicant_name = applicant_data.get("name") if isinstance(applicant_data, dict) else None
    candidate_name = (
        resume_doc.get("extracted_data", {}).get("name")
        or applicant_name
        or "Candidate"
    )
    session = await interview_engine.create_session(
        jd_text=f"Job Title: {job_title}\n\nJob Description: {job_description}",
        resume_text=resume_text,
        level=level,
        candidate_name=candidate_name,
        question_type=question_type or ""
    )
    session.resume_id = resume_doc.get("identity_hash", "")
    session.resume_text = resume_text
    interview_sessions[session.session_id] = session
    q_list = await interview_engine.get_batch(session, resume_text, 1, session.question_type)
    return {
        "session_id": session.session_id,
        "candidate_name": candidate_name,
        "experience": experience,
        "level": level,
        "batch": 1,
        "total_batches": session.max_batch_generated,
        "has_next": True,
        "questions": format_questions(q_list)
    }

@router.get("/interview/answer")
async def get_interview_answer(
    session_id: str = Query(...),
    question_id: str = Query(...),
    batch_id: Optional[str] = Query(None)
):
    session = interview_sessions.get(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    # If batch_id provided, search only that batch
    if batch_id is not None and batch_id.strip() != "":
        try:
            batch_int = int(batch_id)
        except (ValueError, TypeError):
            batch_int = None
        if batch_int is not None and batch_int in session.batches:
            batch_qs = session.batches[batch_int]
            question = next((q for q in batch_qs if q.get("id") == question_id), None)
        else:
            question = None
    else:
        question = _find_question(session, question_id)

    if not question:
        raise HTTPException(status_code=404, detail="Question not found")
    if question.get("answer") is None:
        answer = await interview_engine.generate_answer(question, session.resume_text, session.jd_text)
        question["answer"] = answer
    batch_val = question.get("batch", 1)
    return {
        "question_id": question["id"],
        "question": question["question"],
        "type": question["type"],
        "skill": question["skill"],
        "difficulty": question["difficulty"],
        "batch": batch_val,
        "batch_id": batch_val,
        "answer": question["answer"]
    }

