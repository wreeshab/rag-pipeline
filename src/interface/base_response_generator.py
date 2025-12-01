from abc import ABC, abstractmethod
from typing import List


class BaseResponseGenerator(ABC):
    """
    Interface for an LLM-based response generator.

    Responsibilities:
    - Combine query + context into a final answer
    - Use an LLM (Gemini, OpenAI, Groq) to generate the response

    It does NOT:
    - perform index search
    - handle embeddings
    - store data
    """
    
    @abstractmethod
    def generate(self, query: str, context: List[str]) -> str:
        """
        Generate an answer using the context paragraphs and original query.

        Parameters:
        - query: user question
        - context: list of relevant text chunks retrieved earlier

        Returns:
        - Generated answer as a string

        Explanation:
        Usually implemented by:
        - constructing a prompt template
        - passing prompt to the chosen LLM
        - returning the LLM's output
        """
        pass
