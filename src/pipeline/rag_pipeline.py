# src/pipeline/rag_pipeline.py

from typing import List, Optional, Callable, Dict, Any
import numpy as np
import logging

from src.interface import (
    BaseDataStore,
    DataItem,
    BaseIndexer,
    BaseRetriever,
    BaseResponseGenerator,
    BaseEvaluator,
    BaseChunker,
    EvaluationResult,
)

logger = logging.getLogger(__name__)


class RAGPipeline:
    """
    High-level orchestrator for the full RAG pipeline.

    Responsibilities:
    - Accept raw text input and run chunking
    - Ingest chunks into datastore and index
    - Run semantic retrieval
    - Run LLM generation
    - Run evaluation if evaluator is provided

    Components expected:
    - datastore: BaseDataStore
    - chunker: BaseChunker
    - indexer: BaseIndexer
    - retriever: BaseRetriever
    - generator: BaseResponseGenerator
    - evaluator: Optional BaseEvaluator
    - embed_documents: Optional callable (chunks → embeddings)
    """

    def __init__(
        self,
        datastore: BaseDataStore,
        chunker: BaseChunker,
        indexer: BaseIndexer,
        retriever: BaseRetriever,
        generator: BaseResponseGenerator,
        evaluator: Optional[BaseEvaluator] = None,
        embed_documents: Optional[Callable[[List[DataItem]], np.ndarray]] = None,
    ):
        self.datastore = datastore
        self.chunker = chunker
        self.indexer = indexer
        self.retriever = retriever
        self.generator = generator
        self.evaluator = evaluator
        self.embed_documents = embed_documents

    # ------------------------------------------------------------
    # INGESTION FLOW
    # ------------------------------------------------------------

    def ingest_raw(self, text: str, persist: bool = True) -> None:
        """
        Public API: convert raw extracted text (from PDF, etc.)
        into chunks and ingest them into the system.

        Flow:
        raw text → chunker → DataItem[] → embeddings → datastore → index
        """
        items = self.chunker.chunk(text)
        logger.info("Chunked raw text into %d items.", len(items))
        self.ingest(items, persist=persist)

    def ingest(
        self,
        items: List[DataItem],
        embeddings: Optional[np.ndarray] = None,
        persist: bool = True,
    ) -> None:
        """
        Ingest pre-chunked DataItems (already produced externally
        or from ingest_raw()). Builds index and stores the items.

        embeddings:
        - If None, embed_documents must be provided.
        """

        if embeddings is None:
            if self.embed_documents is None:
                raise ValueError(
                    "embeddings not provided and embed_documents callable is missing."
                )
            embeddings = self.embed_documents(items)
            logger.debug("Generated embeddings via embed_documents.")

        if embeddings.ndim != 2 or embeddings.shape[0] != len(items):
            raise ValueError(
                f"Embedding shape mismatch. Expected (N, D) for N={len(items)}."
            )

        if persist:
            self.datastore.save(items)
            logger.debug("Saved items to datastore.")

        self.indexer.build_index(items, embeddings)
        logger.info("Built vector index with %d items.", len(items))

    def rebuild_index_from_store(self) -> None:
        """
        After a restart, reload items from datastore and rebuild index.
        Requires embed_documents to be available.
        """
        items = self.datastore.load()
        logger.info("Loaded %d items from datastore.", len(items))

        if not items:
            logger.warning("Datastore empty. Nothing to index.")
            return

        if self.embed_documents is None:
            raise ValueError("embed_documents callable required to rebuild index.")

        embeddings = self.embed_documents(items)
        self.indexer.build_index(items, embeddings)
        logger.info("Rebuilt index successfully.")

    # ------------------------------------------------------------
    # QUERY FLOW
    # ------------------------------------------------------------

    def query(
        self,
        query: str,
        top_k: int = 5,
        return_context: bool = False,
    ) -> Dict[str, Any]:
        """
        Run a full RAG query:
        - retrieve top_k chunks
        - generate final answer using LLM
        """
        retrieved = self.retriever.retrieve(query, top_k)
        context_texts = [item.text for item in retrieved]

        response = self.generator.generate(query, context_texts)

        result = {
            "query": query,
            "response": response,
        }
        if return_context:
            result["context"] = retrieved

        return result

    # ------------------------------------------------------------
    # EVALUATION FLOW
    # ------------------------------------------------------------

    def evaluate(self, question: str, expected: str, top_k: int = 5) -> EvaluationResult:
        """
        Run query() then evaluator.evaluate().
        """
        if self.evaluator is None:
            raise ValueError("No evaluator configured.")

        result = self.query(question, top_k, return_context=False)
        response = result["response"]

        evaluation = self.evaluator.evaluate(
            query=question,
            response=response,
            expected_answer=expected,
        )
        return evaluation

    # ------------------------------------------------------------
    # UTILITIES
    # ------------------------------------------------------------

    def health_check(self) -> Dict[str, bool]:
        """
        Simple dictionary indicating which components are present.
        """
        return {
            "datastore": self.datastore is not None,
            "chunker": self.chunker is not None,
            "indexer": self.indexer is not None,
            "retriever": self.retriever is not None,
            "generator": self.generator is not None,
            "evaluator": self.evaluator is not None,
            "embedder": self.embed_documents is not None,
        }
