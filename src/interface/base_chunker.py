# src/interface/base_chunker.py
from abc import ABC, abstractmethod
from typing import List
from .base_datastore import DataItem


class BaseChunker(ABC):
    """
    Interface for converting raw text into DataItems.

    Responsibilities:
    - Split a long text into smaller chunks
    - Attach metadata (optional)
    """

    @abstractmethod
    def chunk(self, text: str) -> List[DataItem]:
        """
        Convert a long raw string into a list of DataItems.

        Parameters:
        - text: raw extracted string from a PDF, webpage, or OCR

        Returns:
        - List[DataItem] chunks
        """
        pass
