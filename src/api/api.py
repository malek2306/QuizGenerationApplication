from fastapi import APIRouter

from src.api.quiz.quiz_generation_api import quiz_generation_router

api_router = APIRouter(prefix="/api/v1")
api_router.include_router(quiz_generation_router)

