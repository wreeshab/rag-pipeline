

from typing import List
from src.interface.base_chunker import BaseChunker
from src.interface.base_datastore import DataItem

class Chunker(BaseChunker):
    def __init__ (self, chunk_size: int = 500, overlap: int = 100):
        self.chunk_size = chunk_size
        self.overlap = overlap
    
    def chunk(self, text: str) -> List[DataItem]:
        """
        Split the input text into smaller chunks of specified size with overlap.

        Parameters:
        - text: The raw text to be chunked.

        Returns:
        - A list of DataItem objects, each containing a text chunk.
        """
        chunks = []
        start = 0
        text_length = len(text)

        while start < text_length:
            end = min(start + self.chunk_size, text_length)
            chunk_text = text[start:end]
            chunks.append(DataItem(text=chunk_text, metadata={
                
            }))
            start += self.chunk_size - self.overlap  # Move start forward with overlap

        return chunks