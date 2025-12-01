from abc import ABC, abstractmethod
from typing import Optional
from pydantic import BaseModel


class EvaluationResult(BaseModel):
    """
    Structured result of evaluating a single QA pair.

    question: original user query
    response: model-generated answer
    expected_answer: ground truth answer
    is_correct: boolean flag
    reasoning: optional explanation for correctness / incorrectness
    """
    question: str
    response: str
    expected_answer: str
    is_correct: bool
    reasoning: Optional[str] = None


class BaseEvaluator(ABC):
    """
    Interface for evaluation modules.

    Responsibilities:
    - Compare model response with expected answer
    - Calculate correctness metrics
    - Return structured evaluation results
    """

    @abstractmethod
    def evaluate(
        self, query: str, response: str, expected_answer: str
    ) -> EvaluationResult:
        """
        Evaluate the model output against a ground truth answer.

        Parameters:
        - query: the input question
        - response: model-generated answer
        - expected_answer: the correct answer

        Returns:
        - EvaluationResult object

        Explanation:
        Implementation may use:
        - exact string match
        - fuzzy match
        - embedding similarity
        - LLM grading
        """
        pass
