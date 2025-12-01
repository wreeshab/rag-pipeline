from abc import ABC, abstractmethod
from typing import List, Dict
# used for data validation and type enforcement
from pydantic import BaseModel


class DataItem(BaseModel):
    """
    Represents a single unit of text that will be stored and indexed later.

    text: The raw content after extraction and chunking.
    metadata: Any optional information such as file name, page number,
              timestamp, or source URL.
    """
    text: str
    metadata: Dict = {}


class BaseDataStore(ABC):
    """
    Interface for components responsible for storing and retrieving
    document items from permanent storage (JSON, database, S3, etc.)

    This component has ONE job:
    - Store DataItems
    - Load DataItems

    It does NOT:
    - generate embeddings
    - index vectors
    - perform semantic search
    """
    
    @abstractmethod
    def save(self, items: List[DataItem]) -> None:
        """
        Persist a list of DataItems to storage.

        Parameters:
        - items: List of processed document chunks (DataItem) that
                 must be saved for future use.

        Explanation:
        This function should write documents to:
        - JSON file
        - Local database
        - Cloud bucket
        - SQL table
        Anything depending on your implementation.

        Note: No embeddings or indexing logic should be placed here.
        """
        pass


    @abstractmethod
    def load(self) -> List[DataItem]:
        """
        Load all previously saved DataItems from storage.

        Returns:
        - A list of DataItem objects representing your corpus.

        Explanation:
        This should return exactly the same records you saved earlier.
        It enables reconstruction of the index when you restart the server.
        """
        pass
