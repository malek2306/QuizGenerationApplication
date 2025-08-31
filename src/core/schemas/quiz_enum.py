from enum import Enum


class QuizType (str, Enum):
    MULTIPLE_CHOICE = "multiple_choice"
    TRUE_FALSE = "true_false"

    def __str__(self):
        return self.value