# src/impl/datastore.py

import json
import os
from typing import List
from src.interface.base_datastore import BaseDataStore, DataItem


class LocalJSONDatastore(BaseDataStore):
    """
    Simple local datastore that persists DataItems as a JSON file.

    - save(): writes list[DataItem] to disk
    - load(): reads from disk and reconstructs DataItem objects
    """

    def __init__(self, filepath: str = "data_store.json"):
        self.filepath = filepath

    # --------------------------
    # Save
    # --------------------------
    def save(self, items: List[DataItem]) -> None:
        #  Ensure directory exists
        os.makedirs(os.path.dirname(self.filepath) , exist_ok=True)
        
        # Convert Pydantic models → dicts
        serialized = [item.model_dump() for item in items]

        with open(self.filepath, "w", encoding="utf-8") as f:
            json.dump(serialized, f, indent=2, ensure_ascii=False)

    # --------------------------
    # Load
    # --------------------------
    def load(self) -> List[DataItem]:
        if not os.path.exists(self.filepath):
            return []

        with open(self.filepath, "r", encoding="utf-8") as f:
            raw_data = json.load(f)

        # Convert dicts → DataItem Pydantic models
        return [DataItem(**item) for item in raw_data]
