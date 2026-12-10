# I/O with proper error semantics
"""CSV loader. Handles the UTF-8 BOM that UCI 697 ships with and strips
whitespace from headers (one column has a literal tab)."""

from __future__ import annotations
from pathlib import Path
import pandas as pd

from edurisk.exceptions import DataLoadError, SchemaError


class StudentDataLoader:
    """Encapsulates file access so preprocessor stays pure."""

    def __init__(self, filepath: str | Path):
        self.filepath = Path(filepath)

    def load(self) -> pd.DataFrame:
        if not self.filepath.exists():
            raise DataLoadError(f"Dataset not found: {self.filepath.resolve()}")
        try:
            df = pd.read_csv(self.filepath, sep=";", encoding="utf-8-sig")
        except Exception as exc:
            raise DataLoadError(f"Failed to read {self.filepath}: {exc}") from exc

        df.columns = [c.strip() for c in df.columns]
        if df.empty:
            raise SchemaError("Dataset parsed but contains no rows.")
        return df