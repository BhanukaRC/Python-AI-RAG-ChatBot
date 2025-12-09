"""Main entry point for the application."""
import uvicorn
from config import settings, validate_environment

if __name__ == "__main__":
    validate_environment()
    uvicorn.run(
        "api:app",
        host=settings.host,
        port=settings.port,
        reload=True
    )

