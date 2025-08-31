import os
import re

import torch
from src.core.schemas.quiz_generation_schemas import MultipleChoiceQuestionsGenerated, TrueFalseQuestionGenerated, BaseQuizQuestion

from src.config.settings import get_settings
import logging
from optimum.onnxruntime import ORTModelForSeq2SeqLM
from transformers import AutoTokenizer

from src.core.schemas.quiz_enum import QuizType
from src.core.schemas.quiz_generation_schemas import QuizGenerationRequest, QuizGenerationResponse


class T5QuizGenerator:
    def __init__(self):
        self.settings = get_settings()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.tokenizer = None

    def load_model(self):
        """Loads the ONNX model and tokenizer."""
        onnx_path = self.settings.model_onnx_path
        logging.info(f"Attempting to load ONNX model from {onnx_path}")

        if not os.path.exists(onnx_path):
            raise FileNotFoundError(f"ONNX model directory not found: {onnx_path}")

        try:
            # First try loading tokenizer from original checkpoint
            # This is often more reliable than loading from the ONNX path
            self.tokenizer = AutoTokenizer.from_pretrained(onnx_path)
            logging.info(f"Loaded tokenizer from checkpoint: {onnx_path}")

            # Load ONNX model
            self.model = ORTModelForSeq2SeqLM.from_pretrained(onnx_path, use_cache=False)
            logging.info("ONNX model loaded successfully")
        except Exception as e:
            logging.error(f"Failed to load model or tokenizer: {str(e)}")
            raise RuntimeError(f"Could not load model or tokenizer: {str(e)}")

    def generate_quiz(self, quiz_input: QuizGenerationRequest) -> BaseQuizQuestion:
        """Generates a quiz for a given topic"""
        if not self.model or not self.tokenizer:
            raise RuntimeError("Model is not loaded. Please load the model before generating quizzes.")

        if quiz_input.type == QuizType.MULTIPLE_CHOICE:
            prompt = f"Generate a quiz question with multiple choices and an explanation for the topic: {quiz_input.topic}"
        else:
            prompt = f"Generate a quiz question with true/false options and an explanation for the topic: {quiz_input.topic}"

        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)

        outputs = self.model.generate(
            input_ids=inputs.input_ids,
            max_length=256,
            use_cache = False,
            do_sample=True,
            top_k=50,
            top_p=0.95,
            num_return_sequences=1
        )

        generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        return self.postprocess_quiz(generated_text, quiz_input.type)

    def postprocess_quiz(self, generated_text: str, quiz_type: QuizType) -> BaseQuizQuestion:
        """
        Postprocesses the generated text into structured quiz format.
        :param generated_text:
        :param quiz_type:
        :return:
        """
        try:
            if quiz_type == QuizType.MULTIPLE_CHOICE:
                return self._postprocess_multiple_choice(generated_text)
            else:
                return self._postprocess_true_false(generated_text)
        except Exception as e:
            logging.error(f"Postprocessing failed: {str(e)}")
            if quiz_type == QuizType.MULTIPLE_CHOICE:
                return MultipleChoiceQuestionsGenerated(
                    question="",
                    choices={"A": "", "B": "", "C": "", "D": ""},
                    answer="",
                    explanation=""
                )
            else:
                return TrueFalseQuestionGenerated(
                    question="",
                    answer="",
                    explanation=""
                )

    def _extract_match(self, pattern, text, group=1, flags=0, default=""):
        """Helper function to extract regex matches."""
        match = re.search(pattern, text, flags)
        return match.group(group).strip() if match else default

    def _postprocess_multiple_choice(self, generated_text: str) -> MultipleChoiceQuestionsGenerated:
        """
        Postprocesses multiple-choice quiz text.
        :param generated_text:
        :return:
        """
        question = self._extract_match(r'Question:\s*(.*?)(?=\s+[A-D]\.)', generated_text)
        question += ' ?' if question and not question.strip().endswith('?') else ''

        choices = {}
        for option in ['A', 'B', 'C', 'D']:
            pattern = rf'{option}\.\s*(.*?)(?=\s+[A-D]\.| Answer:|$)'
            choices[option] = self._extract_match(pattern, generated_text)
        answer = self._extract_match(r'Answer:\s*([A-D])', generated_text)
        if answer.lower() == 'a':
            answer = choices.get('A', '')
        elif answer.lower() == 'b':
            answer = choices.get('B', '')
        elif answer.lower() == 'c':
            answer = choices.get('C', '')
        elif answer.lower() == 'd':
            answer = choices.get('D', '')
        explanation = self._extract_match(r'Explanation:\s*(.*)', generated_text)

        return MultipleChoiceQuestionsGenerated(
            question=question,
            choices=choices,
            answer=answer,
            explanation=explanation)

    def _postprocess_true_false(self, generated_text: str) -> TrueFalseQuestionGenerated:
        question = self._extract_match(r'Question:\s*(.*?)(?=\s*Answer:)', generated_text, flags=re.DOTALL)
        if question:
            question = re.sub(r'\s*\.?\s*A\.\s*True\s*B\.\s*False\s*$', '', question, flags=re.IGNORECASE)
        question += ' ?' if question and not question.strip().endswith('?') else ''
        answer = self._extract_match(r'Answer:\s*([AB])', generated_text)
        if answer == 'A':
            answer = 'True'
        elif answer == 'B':
            answer = 'False'
        else:
            answer = ""
        explanation = self._extract_match(r'Explanation:\s*(.*)', generated_text)
        return TrueFalseQuestionGenerated(
            question=question,
            answer=answer,
            explanation=explanation
        )

# Create a single instance to be used across the application
ml_model = T5QuizGenerator()