from fastapi import APIRouter

from recruiter.api.interviews import router as interviews_router
from recruiter.api.search import router as search_router
from recruiter.api.upload import router as upload_router

router = APIRouter()
router.include_router(upload_router)
router.include_router(interviews_router)
router.include_router(search_router)
