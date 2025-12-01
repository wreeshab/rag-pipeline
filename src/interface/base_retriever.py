from abc import ABC, abstractmethod
from typing import List
from .base_datastore import DataItem


class BaseRetriever(ABC):
    """
    Interface for the retriever component.

    Responsibilities:
    - Convert query (string) → embedding
    - Perform vector search using indexer
    - Return top matching DataItems

    It does NOT:
    - generate LLM responses
    - perform chunking
    - manage storage
    """
    
    @abstractmethod
    def retrieve(self, query: str, top_k: int = 5) -> List[DataItem]:
        """
        Retrieve the top K relevant chunks for the input query.

        Parameters:
        - query: raw text from the user
        - top_k: number of relevant items to fetch

        Returns:
        - List of DataItems that are most relevant

        Explanation:
        Steps normally implemented:
        1. Embed the query
        2. Pass embedding to indexer.search
        3. Return the retrieved DataItems
        """
        pass
