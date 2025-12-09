"""Configuration module for the Pathfinder Q&A system."""
import os
from pathlib import Path
from typing import Optional
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings."""
    
    # API Keys
    groq_api_key: str
    openai_api_key: Optional[str] = None
    
    # Directories
    resources_dir: str = "./resources"
    cache_dir: str = "./cache"
    chroma_db_path: str = "./chroma_db"
    
    # Chunking
    chunk_size: int = 1000
    chunk_overlap: int = 200
    
    # Search
    vector_search_top_k: int = 3
    keyword_search_top_k: int = 3
    
    # Model
    groq_model: str = "llama-3.3-70b-versatile"
    max_tokens: int = 800
    moderation_max_tokens: int = 16
    
    # Validation
    response_validation_threshold: float = 5.0
    retry_count: int = 3
    
    # Feature flags
    enable_vector_embeddings: bool = True
    disable_groq_question_relevance_check: bool = False
    
    # Server
    host: str = "0.0.0.0"
    port: int = 8000
    
    model_config = SettingsConfigDict(
        env_file=".env",
        case_sensitive=False,
        extra="ignore"  # Ignore extra fields from environment or .env file
    )


# Global settings instance
settings = Settings()

# Ensure directories exist
Path(settings.resources_dir).mkdir(parents=True, exist_ok=True)
Path(settings.cache_dir).mkdir(parents=True, exist_ok=True)
Path(settings.chroma_db_path).mkdir(parents=True, exist_ok=True)


def validate_environment():
    """Validate that required environment variables are set."""
    if not settings.groq_api_key:
        raise ValueError("GROQ_API_KEY environment variable is required")
    
    if settings.openai_api_key:
        print("OpenAI API key found - will use OpenAI embeddings")
    else:
        print("No OpenAI API key found - will use HuggingFace embeddings (free, local)")

