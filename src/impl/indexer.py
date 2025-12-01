# src/impl/indexer_faiss.py

import faiss
import numpy as np
import pickle
from typing import List
from src.interface import BaseIndexer, DataItem


class FAISSIndexer(BaseIndexer):
    """
    FAISS-based vector index with cosine similarity.
    Stores:
    - FAISS index
    - id -> DataItem mapping
    """

    def __init__(self, index_path: str = "vector.index", idmap_path: str = "id_map.pkl"):
        self.index = None
        self.id_map = {}
        self.index_path = index_path
        self.idmap_path = idmap_path
        self.dimension = None

    # ------------------------------------------------------
    # Build index from embeddings + items
    # ------------------------------------------------------
    def build_index(self, items: List[DataItem], embeddings: np.ndarray) -> None:
        embeddings = embeddings.astype("float32")

        N, D = embeddings.shape
        self.dimension = D

        # Normalize for cosine similarity
        faiss.normalize_L2(embeddings)

        # Flat index (best for accuracy)
        self.index = faiss.IndexFlatIP(D)   # IP = inner product (cosine after normalization)

        # Add vectors
        self.index.add(embeddings)

        # Build id→DataItem mapping
        self.id_map = {i: items[i] for i in range(N)}

        # Save index + mapping
        self.save_index()

    # ------------------------------------------------------
    # Search top_k nearest neighbors
    # ------------------------------------------------------
    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> List[DataItem]:
        if self.index is None:
            self.load_index()

        query = query_embedding.astype("float32").reshape(1, -1)
        faiss.normalize_L2(query)

        distances, indices = self.index.search(query, top_k)

        results = []
        for idx in indices[0]:
            if idx == -1:
                continue
            results.append(self.id_map[int(idx)])
        return results

    # ------------------------------------------------------
    # Save FAISS index + id map
    # ------------------------------------------------------
    def save_index(self) -> None:
        if self.index is not None:
            faiss.write_index(self.index, self.index_path)

        with open(self.idmap_path, "wb") as f:
            pickle.dump(self.id_map, f)

    # ------------------------------------------------------
    # Load FAISS index + id map
    # ------------------------------------------------------
    def load_index(self) -> None:
        # Load index
        self.index = faiss.read_index(self.index_path)

        # Load id map
        with open(self.idmap_path, "rb") as f:
            self.id_map = pickle.load(f)

        # Recover embedding dimension
        self.dimension = self.index.d
