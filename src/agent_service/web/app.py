from fastapi import FastAPI

from agent_service.core.config import get_settings
from agent_service.web.routes import router


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(title=settings.api_title)
    app.include_router(router, prefix="/api")
    return app


app = create_app()

