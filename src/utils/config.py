"""
Centralized configuration management for Gemini.
Loads settings from .env file with sensible defaults.
"""
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()


class Settings:
    """Application settings with validation - UPDATED FOR GEMINI."""

    GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

    CHAT_MODEL = os.getenv("CHAT_MODEL", "gemini-2.5-flash")
    EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "models/embedding-001")

    ENVIRONMENT = os.getenv("ENVIRONMENT", "development")
    LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")

    PROJECT_ROOT = Path(__file__).parent.parent.parent
    KNOWLEDGE_BASE_DIR = PROJECT_ROOT / "knowledge_base"
    CHROMA_PERSIST_DIR = PROJECT_ROOT / "data" / "chroma_db_gemini"

    def validate(self):
        """Validate that required settings are present."""
        if not self.GOOGLE_API_KEY:
            raise ValueError("GOOGLE_API_KEY is required in .env file")

        valid_models = {
            "gemini-2.5-flash",
            "gemini-2.5-flash-lite",
            "gemini-1.5-pro",
            "gemini-1.5-flash",
            "gemini-1.0-pro"
        }
        if self.CHAT_MODEL not in valid_models:
            raise ValueError(f"CHAT_MODEL '{self.CHAT_MODEL}' is not a valid Gemini model")

        print("✓ Configuration validated successfully")


settings = Settings()
settings.validate()
