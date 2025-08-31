from typing import Union

from fastapi import APIRouter
from starlette import status

from src.core.schemas.quiz_generation_schemas import QuizGenerationRequest, BaseQuizQuestion, \
    MultipleChoiceQuestionsGenerated, TrueFalseQuestionGenerated
from src.core.service.ml_service import ml_model

quiz_generation_router = APIRouter()


@quiz_generation_router.post('/quiz/generation', status_code=status.HTTP_200_OK,
                             response_model=Union[MultipleChoiceQuestionsGenerated, TrueFalseQuestionGenerated])
async def generate_quiz(request: QuizGenerationRequest):
    """
    Generates a quiz question based on the provided topic.
    """
    return ml_model.generate_quiz(request)