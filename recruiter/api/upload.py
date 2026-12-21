import asyncio
import logging
import os
import re
import shutil
import uuid
from copy import deepcopy
from datetime import datetime, timezone
from typing import Dict, List, Optional

from bson import ObjectId
from bson.errors import InvalidId
from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from recruiter.core.config import settings
from recruiter.core.database import db
from recruiter.services.embeddings import embedding_service
from recruiter.services.matching import calculate_match_score
from recruiter.services.parser import parser
from recruiter.utils.extractor import extract_text_from_file
from recruiter.utils.hashing import (
    generate_identity_hash,
    normalize_phone_number,
    phone_number_match_pattern,
)

log_file = os.path.join(os.getcwd(), "activity.log")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[logging.FileHandler(log_file), logging.StreamHandler()],
)
logger = logging.getLogger("recruiter_api")
router = APIRouter()

# --- In-memory upload progress store ---
upload_progress: Dict[str, dict] = {}

# --- DISK-BASED QUEUE + WORKER POOL (temp_uploads/) ---
upload_queue: asyncio.Queue = asyncio.Queue()
WORKER_COUNT = 10
_workers_started = False

async def _ensure_workers():
    global _workers_started
    if _workers_started:
        return
    _workers_started = True
    for i in range(WORKER_COUNT):
        asyncio.create_task(_worker_loop(i))
    logger.info(f"Started {WORKER_COUNT} upload workers")

async def _worker_loop(worker_id: int):
    while True:
        item = await upload_queue.get()
        try:
            await _process_one(item, worker_id)
        except Exception as e:
            logger.error(f"Worker {worker_id} fatal error: {e}")
        finally:
            upload_queue.task_done()

async def _process_one(item: dict, worker_id: int):
    temp_path = item["temp_path"]
    orig_filename = item["orig_filename"]
    batch_id = item["batch_id"]
    new_filename = item["new_filename"]
    jd_embedding = item.get("jd_embedding")
    job_description = item.get("job_description")
    user_id = item.get("user_id")

    try:
        raw_text = await extract_text_from_file(file_path=temp_path, filename=orig_filename)
        parsed_data = await parser.parse_resume_text(raw_text)

        invalid_name = (
            not parsed_data.name
            or str(parsed_data.name).strip().lower() in ["unknown", "null", "none"]
        )
        invalid_email = (
            not str(parsed_data.email)
            or str(parsed_data.email).strip().lower() in ["none", "null", "unknown", ""]
        )
        if invalid_name or invalid_email:
            missing_fields = []
            if invalid_name:
                missing_fields.append("name")
            if invalid_email:
                missing_fields.append("email")
            logger.warning(
                f"Worker {worker_id} | INVALID - {orig_filename} "
                f"(missing: {', '.join(missing_fields)})"
            )
            os.remove(temp_path)
            _record_result(
                batch_id,
                {
                    "filename": orig_filename,
                    "status": "invalid_resume",
                    "message": "Invalid resume content. Name and email are required.",
                    "missing_fields": missing_fields,
                },
            )
            return

        identity_hash = generate_identity_hash(parsed_data.name, parsed_data.email)
        normalized_phone = normalize_phone_number(parsed_data.phone_number)

        duplicate_conditions = [
            {"identity_hash": identity_hash},
            {"extracted_data.email": {"$regex": f"^{re.escape(str(parsed_data.email).strip())}$", "$options": "i"}},
        ]
        phone_pattern = phone_number_match_pattern(parsed_data.phone_number)
        if normalized_phone and phone_pattern:
            duplicate_conditions.extend([
                {"phone_normalized": normalized_phone},
                {"extracted_data.phone_number": {"$regex": phone_pattern}},
            ])
        duplicate_query = {"$or": duplicate_conditions}
        # Duplicates are per recruiter: another user's copy of the same candidate must not block
        # this user's upload, or it would never appear in this user's searches.
        if user_id:
            duplicate_query = {"$and": [{"user_id": user_id}, duplicate_query]}

        existing = await db.db["recruiter's resume"].find_one(duplicate_query)
        if existing:
            logger.info(f"Worker {worker_id} | DUPLICATE - {parsed_data.name}")
            os.remove(temp_path)
            _record_result(batch_id, {"filename": orig_filename, "status": "duplicate_resume", "message": f"Candidate {parsed_data.name} already exists.", "identity_hash": identity_hash, "resumeURL": existing.get("resumeURL")})
            return

        # Compress and convert to PDF before moving to uploads
        from recruiter.utils.compressor import compress_file
        from recruiter.utils.converter import convert_to_pdf
        await compress_file(temp_path, new_filename)
        temp_path, new_filename = await convert_to_pdf(temp_path, new_filename)

        # Move from temp_uploads/ → uploads/
        perm_path = os.path.join(settings.UPLOAD_DIR, new_filename)
        shutil.move(temp_path, perm_path)

        relative_url = f"/uploads/{new_filename}"

        embedding = await embedding_service.generate_embedding(raw_text[:2000].strip())

        match_score = 0.0
        if job_description:
            match_score = await calculate_match_score(raw_text, job_description, jd_embedding=jd_embedding)

        resume_document = {
            "user_id": user_id,
            "identity_hash": identity_hash,
            "filename": orig_filename,
            "resumeURL": relative_url,
            "extracted_data": parsed_data.dict(),
            "embedding": embedding,
            "raw_content": raw_text,
            "updated_at": datetime.now(timezone.utc)
        }
        if normalized_phone:
            resume_document["phone_normalized"] = normalized_phone
        await db.db["recruiter's resume"].insert_one(resume_document)

        _record_result(batch_id, {"filename": orig_filename, "status": "success", "match_score": match_score, "identity_hash": identity_hash, "resumeURL": f"{settings.BASE_URL}{relative_url}"})
    except Exception as e:
        logger.error(f"Worker {worker_id} | Error {orig_filename}: {str(e)}")
        if os.path.exists(temp_path):
            os.remove(temp_path)
        _record_result(batch_id, {"filename": orig_filename, "error": str(e)})
    finally:
        # Always advance the batch, including invalid and duplicate resumes.
        await _enqueue_next_from_batch(batch_id)

async def _enqueue_next_from_batch(batch_id: str):
    progress = upload_progress.get(batch_id)
    if not progress:
        return
    if progress.get("status") == "completed":
        return
    pending = progress.get("pending", [])
    if not pending:
        return
    next_item = pending.pop(0)
    await upload_queue.put(next_item)
    progress["queued"] = progress.get("queued", 0) + 1

def _record_result(batch_id: str, result: dict):
    progress = upload_progress.get(batch_id)
    if progress:
        progress["done"] = min(progress.get("done", 0) + 1, progress["total"])
        progress["results"].append(result)
        if progress["done"] >= progress["total"]:
            progress["status"] = "completed"
            progress.pop("pending", None)
            progress.pop("queued", None)

@router.post("/upload")
async def upload_resumes(
    files: List[UploadFile] = File(...),
    job_description: Optional[str] = Form(None),
    user_id: Optional[str] = Form(None),
):
    user_id = user_id.strip() if user_id and user_id.strip() else None
    if user_id:
        try:
            user_id = ObjectId(user_id)
        except InvalidId as exc:
            raise HTTPException(status_code=400, detail="user_id must be a valid MongoDB ObjectId.") from exc

    await _ensure_workers()

    batch_id = str(uuid.uuid4())
    logger.info(f"Upload request received for {len(files)} files. Batch: {batch_id}")

    # JD embedding — compute once
    jd_embedding = None
    if job_description:
        jd_embedding = await embedding_service.generate_embedding(job_description)

    # Step 1: Save ALL files to temp_uploads immediately, build pending list
    pending_items = []
    skipped_files = []
    for f in files:
        basename = os.path.basename(f.filename)
        if basename.startswith("._") or basename.startswith("~$"):
            skipped_files.append(f.filename)
            logger.warning("Skipped temporary or metadata file: %s", f.filename)
            continue
        content = await f.read()
        ext = os.path.splitext(f.filename)[1]
        file_uuid = str(uuid.uuid4())
        new_filename = f"{file_uuid}{ext}"

        temp_path = os.path.join(settings.TEMP_UPLOAD_DIR, new_filename)
        with open(temp_path, "wb") as out:
            out.write(content)

        pending_items.append({
            "temp_path": temp_path,
            "orig_filename": f.filename,
            "new_filename": new_filename,
            "batch_id": batch_id,
            "jd_embedding": jd_embedding,
            "job_description": job_description,
            "user_id": user_id,
        })

    # Step 2: Enqueue only first chunk, rest stays pending
    chunk = pending_items[:settings.CHUNK_SIZE]
    remaining = deepcopy(pending_items[settings.CHUNK_SIZE:])
    upload_progress[batch_id] = {
        "total": len(pending_items),
        "done": 0,
        "status": "processing" if pending_items else "completed",
        "results": [],
        "pending": remaining,
        "queued": 0
    }

    for item in chunk:
        await upload_queue.put(item)
    upload_progress[batch_id]["queued"] = len(chunk)

    logger.info(f"Batch {batch_id}: {len(pending_items)} valid files ({len(skipped_files)} skipped), {len(chunk)} enqueued initially, {max(0, len(pending_items) - settings.CHUNK_SIZE)} pending")
    return {
        "batch_id": batch_id,
        "total": len(pending_items),
        "skipped": len(skipped_files),
        "skipped_files": skipped_files,
    }

@router.get("/upload-status/{batch_id}")
async def get_upload_status(batch_id: str):
    progress = upload_progress.get(batch_id)
    if not progress:
        raise HTTPException(status_code=404, detail="Batch not found")
    pending_count = len(progress.get("pending", []))
    return {
        "batch_id": batch_id,
        "total": progress["total"],
        "done": progress["done"],
        "pending": pending_count,
        "status": progress["status"],
        "results": progress["results"]
    }

