"""
config.py
---------
Single source of truth for all project settings.

How it works:
  - pydantic-settings reads values from your .env file automatically
  - You import `settings` anywhere in the project and use settings.GEMINI_API_KEY etc.
  - No more scattered os.getenv() calls — everything is typed and in one place

Usage:
  from config import settings
  key = settings.GEMINI_API_KEY
"""

from pydantic_settings import BaseSettings, SettingsConfigDict
from pathlib import Path


class Settings(BaseSettings):
    # ---------- API Keys ----------
    GEMINI_API_KEY: str = "set-me-in-dot-env"

    # ---------- Model Names ----------
    EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"
    # all-MiniLM-L6-v2 is only ~80 MB, runs fine on CPU, good quality
    # If you want better quality later: "BAAI/bge-small-en-v1.5" (slightly bigger)

    GEMINI_MODEL: str = "gemini-2.5-flash"
    # gemini-1.5-flash is free tier, fast, and good enough for RAG

    # ---------- Storage Paths ----------
    INDEX_DIR: str = "data/indexes"
    # Chroma database (chroma/) and BM25 pickle will be saved here

    # ---------- Chunking ----------
    CHUNK_SIZE: int = 300
    # Number of words per chunk. 300 is a good balance:
    # too small → chunks lose context; too large → retrieval becomes imprecise

    CHUNK_OVERLAP: int = 50
    # For overlapping chunker: how many words to repeat between chunks
    # Helps when an answer spans a chunk boundary

    CHUNKING_STRATEGY: str = "overlap"

    # ---------- Retrieval ----------
    TOP_K: int = 10
    # How many chunks to retrieve from Chroma + BM25 combined
    # These go to the reranker (Phase 3) which picks TOP_N from them

    TOP_N: int = 4
    # Final number of chunks sent to Gemini as context
    # Keep this small → shorter prompt → faster + cheaper

    # ---------- Database ----------
    DB_URL: str = "sqlite:///data/rag.db"
    # SQLite = zero setup, stored as a single file
    # Easy to swap to "postgresql://..." later

    # pydantic-settings will look for a .env file automatically
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


# Create a single shared instance — import this everywhere
settings = Settings()


if __name__ == "__main__":
    # Run this file directly to verify your settings loaded correctly:
    # python config.py
    print("Settings loaded successfully!")
    print(f"  Embedding model     : {settings.EMBEDDING_MODEL}")
    print(f"  Gemini model        : {settings.GEMINI_MODEL}")
    print(f"  Index directory     : {settings.INDEX_DIR}")
    print(f"  Chunk size          : {settings.CHUNK_SIZE} words")
    print(f"  Chunk overlap       : {settings.CHUNK_OVERLAP} words")
    print(f"  Chunking strategy   : {settings.CHUNKING_STRATEGY}")
    print(f"  Top-K retrieve      : {settings.TOP_K}")
    print(f"  Top-N to LLM        : {settings.TOP_N}")
    key_preview = settings.GEMINI_API_KEY[:8] + "..." if len(settings.GEMINI_API_KEY) > 8 else "NOT SET"
    print(f"  Gemini API key      : {key_preview}")