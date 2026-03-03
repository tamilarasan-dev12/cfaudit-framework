"""Pydantic schemas for backend API (placeholders)."""
from pydantic import BaseModel

class RunAuditRequest(BaseModel):
    model_name: str
    dataset: str | None = None
