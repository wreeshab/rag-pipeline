from abc import ABC, abstractmethod
from typing import List
import numpy as np
from .base_datastore import DataItem


class BaseIndexer(ABC):
    """
    Interface for vector indexers (FAISS, Chroma, Milvus, Pinecone, etc.)

    Responsibilities:
    - Build an index from embeddings + documents
    - Use that index to perform semantic search
    """
    
    @abstractmethod
    def build_index(self, items: List[DataItem], embeddings: np.ndarray) -> None:
        """
        Build a vector index using the provided document embeddings.

        Parameters:
        - items: List of DataItem, representing the text chunks.
        - embeddings: A numpy array of shape (N, D), where:
              N = number of documents
              D = dimension of embedding vector

        Explanation:
        The job of this method is:
        - Store embeddings in vector index
        - Keep track of mapping between embedding IDs and DataItem
        - Prepare the index for fast search

        This method is called once during ingestion.
        """
        pass
    

    @abstractmethod
    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> List[DataItem]:
        """
        Search the index using a query embedding and return the top K matches.

        Parameters:
        - query_embedding: numpy array of shape (D,)
        - top_k: number of top results to return

        Returns:
        - A list of DataItems that are semantically similar to the query

        Explanation:
        Converts the query embedding into nearest items in the vector space.
        This method does NOT embed the query.
        That is the retriever's job.
        """
        pass
