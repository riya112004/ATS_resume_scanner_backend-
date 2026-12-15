from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from recruiter.api.endpoints import router as api_router
from seeker.api.endpoints import router as seeker_router
from recruiter.core.database import db
from recruiter.core.config import settings
from contextlib import asynccontextmanager
from starlette.formparsers import MultiPartParser

MultiPartParser.max_files = 5000

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: Connect to DB
    db.connect_to_mongo()
    # Load the embedding model now (~6s) instead of during the first search request.
    from recruiter.services.embeddings import embedding_service
    await embedding_service.generate_embedding("warm up")
    yield
    # Shutdown: Close DB
    db.close_mongo_connection()

app = FastAPI(title=settings.PROJECT_NAME, lifespan=lifespan)

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount uploads
app.mount("/uploads", StaticFiles(directory=settings.UPLOAD_DIR), name="uploads")

# Include API routes
app.include_router(api_router, prefix="/api")
app.include_router(seeker_router, prefix="/seeker-api")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=3333, reload=False)
