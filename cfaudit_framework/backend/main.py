"""Backend FastAPI application entry (scaffold)."""
from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from .routes import audit, fairness, mitigation

from cfaudit_framework.config.logging_config import get_logger
from cfaudit_framework.config.settings import load_settings
from .startup import init_rate_limiter, rate_limit_dependency, require_api_key

settings = load_settings()
logger = get_logger("cfaudit")

app = FastAPI(title=settings.app.name, version=settings.app.version)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors.allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)

init_rate_limiter(settings)

common_deps = [Depends(rate_limit_dependency)]
auth_dep = require_api_key(settings)

app.include_router(audit.router, dependencies=common_deps + [auth_dep])
app.include_router(fairness.router, dependencies=common_deps + [auth_dep])
app.include_router(mitigation.router, dependencies=common_deps + [auth_dep])

@app.get("/health")
def health():
    return {"status": "ok", "name": settings.app.name, "version": settings.app.version}
