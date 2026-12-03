import os
import logging
from contextlib import asynccontextmanager
from typing import Optional
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app.config import (
    settings,
    parse_cors_origins,
    parse_cors_allow_credentials,
)
from backend.app.database.session import engine, Base, SessionLocal
from backend.app.api.routes import router
from backend.app.services.pipeline_service import PipelineService

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("voiceminer")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Initialize DB schema
    logger.info("Initializing VoiceMiner SQLite database tables...")
    Base.metadata.create_all(bind=engine)

    # Preload sample dataset so the UI has immediate live research data ready
    sample_file = "data/samples/airline_sample_1000.csv"
    if os.path.exists(sample_file):
        logger.info("Preloading benchmark dataset: %s", sample_file)
        try:
            service = PipelineService.get_instance()
            db = SessionLocal()
            df, stats = service.ingest_file(sample_file)
            service.run_full_pipeline(df, n_clusters=6, db=db)
            db.close()
            logger.info("Pipeline preloaded with %d records.", len(df))
        except Exception as e:
            logger.warning("Could not auto-preload sample dataset: %s", e)

    yield
    logger.info("Shutting down VoiceMiner backend.")


def create_app(
    cors_origins_env: Optional[str] = None,
    cors_allow_credentials_env: Optional[str] = None,
    use_lifespan: bool = True,
) -> FastAPI:
    """Builds the FastAPI application with explicit CORS allowlist enforcement."""
    resolved_origins = (
        parse_cors_origins(cors_origins_env)
        if cors_origins_env is not None
        else parse_cors_origins(os.getenv("CORS_ALLOWED_ORIGINS"))
    )
    resolved_credentials = (
        parse_cors_allow_credentials(cors_allow_credentials_env, resolved_origins)
        if cors_allow_credentials_env is not None
        else parse_cors_allow_credentials(os.getenv("CORS_ALLOW_CREDENTIALS"), resolved_origins)
    )

    application = FastAPI(
        title=settings.PROJECT_NAME,
        version=settings.VERSION,
        description="Customer Voice Intelligence and Evidence-Grounded Emerging Root-Cause Discovery",
        lifespan=lifespan if use_lifespan else None,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=resolved_origins,
        allow_credentials=resolved_credentials,
        allow_methods=settings.CORS_ALLOWED_METHODS,
        allow_headers=settings.CORS_ALLOWED_HEADERS,
    )

    application.include_router(router, prefix=settings.API_PREFIX)

    @application.get("/health")
    def health_check():
        return {
            "status": "healthy",
            "project": settings.PROJECT_NAME,
            "version": settings.VERSION,
        }

    return application


app = create_app()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.app.main:app", host="0.0.0.0", port=8000, reload=True)
