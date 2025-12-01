# src/impl/embedder_local.py

import numpy as np
from typing import List, Union
from sentence_transformers import SentenceTransformer
from src.interface.base_datastore import DataItem


class LocalEmbedder:
    """
    Callable embedder that generates embeddings locally using
    sentence-transformers. Works offline and has no quotas.

    Inputs: List[DataItem] or List[str]
    Output: ndarray of shape (N, D), dtype float32
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)

    def __call__(self, items: List[Union[DataItem, str]]) -> np.ndarray:
        # Normalize inputs to a list of strings
        texts = []
        for item in items:
            if isinstance(item, DataItem):
                texts.append(item.text)
            elif isinstance(item, str):
                texts.append(item)
            else:
                raise TypeError(f"LocalEmbedder: Expected DataItem or str, got {type(item)}")

        if not texts:
            return np.zeros((0, 0), dtype=np.float32)

        # Generate embeddings using sentence-transformers (CPU-friendly)
        vectors = self.model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,   # improves FAISS cosine searches
        )

        return vectors.astype(np.float32)
