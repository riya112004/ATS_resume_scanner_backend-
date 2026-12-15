import os
from dotenv import load_dotenv

load_dotenv()

class Settings:
    PROJECT_NAME: str = "ATS Resume Scanner"
    MONGODB_URL: str = os.getenv("MONGODB_URL", "mongodb://localhost:27017")
    DATABASE_NAME: str = os.getenv("DATABASE_NAME", "ats_resume_db")
    UPLOAD_DIR: str = "uploads"
    TEMP_UPLOAD_DIR: str = "temp_uploads"
    BASE_URL: str = os.getenv("BASE_URL", "http://5.161.122.193:3333")
    
    # LLM and Vector Search settings
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
    # EMBEDDING_MODEL: str = "text-embedding-3-small"
    # EMBEDDING_MODEL: str = "nomic-embed-text-v1.5"
    EMBEDDING_MODEL: str = "BAAI/bge-small-en-v1.5"
    
    # Model Configurations
    AI_MODEL: str = "gpt-4o-mini"
    # USD per 1M tokens for AI_MODEL (OpenAI list price for gpt-4o-mini).
    # Used only to report the cost of each parse; update if the model or price changes.
    AI_INPUT_COST_PER_1M: float = float(os.getenv("AI_INPUT_COST_PER_1M", "0.15"))
    AI_CACHED_INPUT_COST_PER_1M: float = float(os.getenv("AI_CACHED_INPUT_COST_PER_1M", "0.075"))
    AI_OUTPUT_COST_PER_1M: float = float(os.getenv("AI_OUTPUT_COST_PER_1M", "0.60"))

    # Batch Processing
    CHUNK_SIZE: int = 200

settings = Settings()

# Ensure upload and temp directories exist
for d in [settings.UPLOAD_DIR, settings.TEMP_UPLOAD_DIR]:
    if not os.path.exists(d):
        os.makedirs(d)
