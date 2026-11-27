
from fastapi import APIRouter

router = APIRouter()


@router.get("/health")
def health_check():
    return {
        "status": "healthy",
        "application": "OmniAI",
        "message": "Backend is running successfully"
    }
