from pydantic import BaseModel, Field
from typing import Optional, Dict

from src.core.schemas.quiz_enum import QuizType


class QuizGenerationRequest(BaseModel):
    topic: str = Field(..., min_length=3, max_length=50, description="The topic for the quiz question.")
    type: QuizType = Field(default=QuizType.MULTIPLE_CHOICE, description="The type of quiz to generate, e.g., 'multiple_choice'.")

class BaseQuizQuestion(BaseModel):
    question: str = Field(..., description="The quiz question.")
    answer: str = Field(..., description="The correct answer to the quiz question.")
    explanation: str = Field(..., description="Explanation of why the answer is correct.")

class MultipleChoiceQuestionsGenerated(BaseQuizQuestion):
    type: QuizType = Field(default=QuizType.MULTIPLE_CHOICE.value, description="The type of quiz question.")
    choices: Dict[str, str] = Field(..., description="List of options for the quiz question.")

class TrueFalseQuestionGenerated(BaseQuizQuestion):
    type: QuizType = Field(default=QuizType.TRUE_FALSE.value, description="The type of quiz question.")

class QuizGenerationResponse(BaseModel):
    quiz: BaseQuizQuestion
