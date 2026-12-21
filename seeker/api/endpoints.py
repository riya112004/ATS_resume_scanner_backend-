import os
import re
import time
import uuid
import shutil
import logging
from datetime import datetime, timezone
from typing import Optional
from fastapi import APIRouter, UploadFile, File, Form, HTTPException, status, Query
from recruiter.core.config import settings
from recruiter.core.database import db
from recruiter.services.embeddings import embedding_service
from recruiter.services.parser import parser as recruiter_parser
from recruiter.utils.extractor import extract_text_from_file
from recruiter.utils.hashing import (
    generate_identity_hash,
    normalize_phone_number,
    phone_number_match_pattern,
)
from seeker.services.analysis_manager import analysis_manager

router = APIRouter()

# Configure Seeker Specific Logger
logger = logging.getLogger("seeker_api")
logger.setLevel(logging.INFO)

MAX_FILE_SIZE = 5 * 1024 * 1024
ALLOWED_EXTENSIONS = {".pdf", ".doc", ".docx", ".rtf", ".txt"}
ALLOWED_MIME_TYPES = {
    "application/pdf",
    "application/msword",
    "application/rtf",
    "application/x-rtf",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "text/rtf",
    "text/plain",
}

def validate_jd(jd_text: str):
    """
    Robust validation for Job Description.
    Checks for length, word count, alphabetic ratio, and repetition.
    """
    if not jd_text or len(jd_text.strip()) < 100:
        raise HTTPException(status_code=400, detail="Job description is too short. Please provide at least 100 characters.")

    # 1. Word Count Check
    words = re.findall(r'\w+', jd_text.lower())
    if len(words) < 20:
        raise HTTPException(status_code=400, detail="Job description is too vague. Please provide more details about the role.")

    # 2. Alphabetic Ratio Check (Ensure it's not just numbers or symbols)
    alpha_chars = sum(c.isalpha() for c in jd_text)
    if alpha_chars / len(jd_text) < 0.6:
        raise HTTPException(status_code=400, detail="Job description contains too many non-alphabetic characters.")

    # 3. Repeated Text Detection
    from collections import Counter
    word_counts = Counter(words)
    if word_counts:
        most_common_word, count = word_counts.most_common(1)[0]
        if count / len(words) > 0.3 and len(words) > 30:
            raise HTTPException(status_code=400, detail="Job description contains repetitive text.")

@router.post("/analyze")
async def analyze_seeker_resume(
    job_description: str = Form(...),
    job_title: Optional[str] = Form("Job Role"),
    candidate_experience: Optional[float] = Form(None), 
    resume_file: UploadFile = File(...),
    ats: bool = Query(False)
):
    request_id = str(uuid.uuid4())
    start_time = time.time()
    logger.info(f"[{request_id}] START - Analysis request for file: {resume_file.filename}")
    
    # 1. Robust JD Validation
    try:
        validate_jd(job_description)
    except HTTPException as e:
        logger.warning(f"[{request_id}] VALIDATION FAILED - JD Validation: {e.detail}")
        raise

    # Candidate Experience Validation
    if candidate_experience is not None:
        if candidate_experience < 0 or candidate_experience > 60:
            logger.warning(f"[{request_id}] VALIDATION FAILED - Invalid experience: {candidate_experience}")
            raise HTTPException(status_code=400, detail="Invalid candidate_experience. Must be between 0 and 60.")

    # 2. File Check
    _, ext = os.path.splitext(resume_file.filename)
    if ext.lower() not in ALLOWED_EXTENSIONS:
        logger.warning(f"[{request_id}] VALIDATION FAILED - Invalid extension: {ext}")
        raise HTTPException(status_code=415, detail="Only PDF, DOC, DOCX, RTF, and TXT files are allowed.")

    content_type = (resume_file.content_type or "").split(";", 1)[0].strip().lower()
    if content_type not in ALLOWED_MIME_TYPES:
        logger.warning(f"[{request_id}] VALIDATION FAILED - Invalid MIME type: {resume_file.content_type}")
        raise HTTPException(status_code=415, detail="Invalid file type. Only PDF, DOC, DOCX, RTF, and TXT are allowed.")

    try:
        # 3. READ FILE INTO MEMORY
        content = await resume_file.read()
        logger.info(f"[{request_id}] STEP 1 - File read. Size: {len(content)} bytes")
        
        # File Size Validation
        if len(content) > MAX_FILE_SIZE:
            logger.warning(f"[{request_id}] VALIDATION FAILED - File too large: {len(content)} bytes")
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, 
                detail=f"File too large. Maximum size allowed is {MAX_FILE_SIZE // (1024 * 1024)}MB."
            )
        
        # 4. Text Extraction
        logger.info(f"[{request_id}] STEP 2 - Extracting text...")
        raw_text = await extract_text_from_file(file_content=content, filename=resume_file.filename)
        if not raw_text or len(raw_text.strip()) < 50:
             logger.error(f"[{request_id}] EXTRACTION FAILED - Text too short or empty.")
             raise ValueError("Could not extract text.")
        logger.info(f"[{request_id}] STEP 3 - Text extracted. Length: {len(raw_text)} chars")

        # 5. Save file to uploads directory (for resumeURL link) — always PDF
        temp_filename = f"{uuid.uuid4().hex}{ext}"
        temp_path = os.path.join(settings.TEMP_UPLOAD_DIR, temp_filename)
        with open(temp_path, "wb") as f:
            f.write(content)

        from recruiter.utils.converter import convert_to_pdf
        pdf_path, pdf_filename = await convert_to_pdf(temp_path, temp_filename)
        perm_path = os.path.join(settings.UPLOAD_DIR, pdf_filename)
        shutil.move(pdf_path, perm_path)
        relative_url = f"/uploads/{pdf_filename}"
        logger.info(f"[{request_id}] STEP 4 - File saved as PDF: {perm_path}")

        # 6. Parse Resume using Recruiter's AI Parser (for DB storage)
        logger.info(f"[{request_id}] STEP 5 - Parsing resume with AI parser...")
        parsed = await recruiter_parser.parse_resume_text(raw_text)
        logger.info(f"[{request_id}] STEP 5b - Parsed. Name: {parsed.name}, Email: {parsed.email}")

        # 7. Generate Embedding + Save to Recruiter's Collection
        embedding = await embedding_service.generate_embedding(raw_text[:2000].strip())
        identity_hash = generate_identity_hash(parsed.name, parsed.email)
        normalized_phone = normalize_phone_number(parsed.phone_number)
        
        duplicate_conditions = [{"identity_hash": identity_hash}]
        phone_pattern = phone_number_match_pattern(parsed.phone_number)
        if normalized_phone and phone_pattern:
            duplicate_conditions.extend([
                {"phone_normalized": normalized_phone},
                {"extracted_data.phone_number": {"$regex": phone_pattern}},
            ])
        existing = await db.db["recruiter's resume"].find_one({"$or": duplicate_conditions})
        if existing:
            logger.info(f"[{request_id}] STEP 6 - Duplicate resume detected. Skipping DB save.")
        else:
            resume_document = {
                "identity_hash": identity_hash,
                "filename": resume_file.filename,
                "resumeURL": relative_url,
                "extracted_data": parsed.dict(),
                "embedding": embedding,
                "raw_content": raw_text,
                "updated_at": datetime.now(timezone.utc)
            }
            if normalized_phone:
                resume_document["phone_normalized"] = normalized_phone
            await db.db["recruiter's resume"].insert_one(resume_document)
            logger.info(f"[{request_id}] STEP 6 - Resume saved to recruiter collection.")

        # 8. Orchestrate ATS Analysis
        logger.info(f"[{request_id}] STEP 7 - Starting AI Analysis Pipeline...")
        
        jd_embedding = await embedding_service.generate_embedding(job_description)
        
        try:
            analysis_data = await analysis_manager.analyze(
                raw_text, 
                job_title, 
                job_description, 
                candidate_experience=candidate_experience
            )
            logger.info(f"[{request_id}] STEP 8 - AI Analysis Completed.")
        except ValueError as ve:
            logger.error(f"[{request_id}] ANALYSIS FAILED - {str(ve)}")
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, 
                detail=f"Analysis failed: {str(ve)}. Please ensure the resume file is readable and follows a standard format."
            )

        parsed_resume = analysis_data.get("parsed_resume", {})
        contact_info = parsed_resume.get("contact", {})
        
        name = contact_info.get("name", "Unknown")
        email = contact_info.get("email", "Not Found")
        invalid_name = not name or str(name).strip().lower() in ["unknown", "none", "null", "n/a", "na"]
        invalid_email = (
            not email
            or str(email).strip().lower() in ["unknown", "none", "null", "n/a", "na", ""]
            or not re.search(r"^[^@\s]+@[^@\s]+\.[^@\s]+$", str(email).strip())
        )

        if invalid_name or invalid_email:
            missing_fields = []
            if invalid_name:
                missing_fields.append("name")
            if invalid_email:
                missing_fields.append("valid email")
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Invalid resume content. Missing or invalid candidate details: "
                + ", ".join(missing_fields)
                + ".",
            )
        overall_score = analysis_data.get("overall_ats_score", 0)

        duration = time.time() - start_time
        logger.info(f"[{request_id}] SUCCESS - Analysis finished in {duration:.2f}s")

        # 9. Simplified Response Based on 'ats' parameter
        if ats:
            return {
                "success": True,
                "data": {
                    "candidate_email": email,
                    "overall_ats_score": overall_score
                }
            }

        return {
            "success": True,
            "message": "Resume analyzed successfully.",
            "data": {
                "candidate_name": name,
                "candidate_email": email,
                "overall_ats_score": overall_score,
                "improvements": analysis_data.get("improvement_points", []),
                "matched_skills": analysis_data.get("matched_skills", []),
                "missing_critical_skills": analysis_data.get("missing_critical_skills", []),
                "warnings": analysis_data.get("warnings", []),
                "verdict": analysis_data.get("verdict", ""),
                "resume_url": relative_url
            }
        }

    except HTTPException:
        # Re-raise FastAPI HTTP exceptions so they reach the client as intended
        raise
    except Exception as e:
        logger.error(f"[{request_id}] CRITICAL SYSTEM ERROR - {str(e)}")
        raise HTTPException(status_code=500, detail="Internal server error occurred.")
