

from src.interface import BaseRetriever, BaseIndexer, DataItem
from typing import List
import numpy as np

class Retriever(BaseRetriever):
    
    
    def __init__(self, embedder, indexer : BaseIndexer):
        self.embedder = embedder
        self.indexer = indexer
        return 
    pass

    def retrieve(self, query: str, top_k: int = 5) -> List[DataItem]:
        # Embed the query (vector of shape (D,))
        query_embedding = self.embedder([query])  # embedder expects list
        query_embedding = np.array(query_embedding[0], dtype=np.float32)

        # Call FAISS search
        items = self.indexer.search(query_embedding, top_k=top_k)
        return items