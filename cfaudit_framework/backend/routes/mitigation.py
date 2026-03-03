"""Backend mitigation routes scaffold."""
from fastapi import APIRouter

router = APIRouter(prefix="/mitigation")

@router.post("/apply")
def apply_mitigation(strategy: str = "default"):
    return {"status": "applied", "strategy": strategy}
