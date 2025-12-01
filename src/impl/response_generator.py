# src/impl/response_generator_gemini.py

from google import genai
from typing import List
from src.interface import BaseResponseGenerator


class GeminiResponseGenerator(BaseResponseGenerator):
    """
    Uses Gemini LLM to generate a final RAG answer.
    Combines:
    - user query
    - retrieved context chunks
    into a prompt and calls Gemini.

    This follows your BaseResponseGenerator interface.
    """

    def __init__(self, api_key: str, model: str = "models/gemini-2.5-flash"):
        self.client = genai.Client(api_key=api_key)
        self.model = model

    def generate(self, query: str, context: List[str]) -> str:
        # Join all retrieved context into one single string
        combined_context = "\n\n".join(context)

        prompt = f"""
You are a helpful assistant. Use the following retrieved context to answer the user's question accurately.

CONTEXT:
{combined_context}

QUESTION:
{query}

ANSWER:
"""

        response = self.client.models.generate_content(
            model=self.model,
            contents=prompt,
        )

        return response.text.strip() if response else ""
