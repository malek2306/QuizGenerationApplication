from contextlib import asynccontextmanager

from fastapi import FastAPI

from src.api.api import api_router
from src.config.settings import get_settings
from src.core.service.ml_service import ml_model
import logging

settings = get_settings()

logging.basicConfig(level=settings.log_level.upper())

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the ML model
    ml_model.load_model()
    yield

def create_application() -> FastAPI:
    application = FastAPI(
        title="Quiz Generation API",
        debug=False,
        lifespan=lifespan
    )
    application.include_router(api_router)
    return application


application = create_application()

if __name__ == "__main__":

    import uvicorn

    uvicorn.run(
        "main:create_application",
        factory=True,
        host=settings.host,
        port=settings.port,
        log_level=settings.log_level,
        access_log=False
    )
