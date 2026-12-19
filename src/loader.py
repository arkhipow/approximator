import os
import re
from typing import Optional
import numpy as np
import pandas as pd

from models import IVDataset


class CSVLoader:
    @staticmethod
    def extract_temperature(filename: str) -> Optional[float]:
        match = re.search(r'(\d+(?:\.\d+)?)\s*[Kk]?', filename)
        return float(match.group(1)) if match else None

    @classmethod
    def load_file(cls, path: str, temperature: Optional[float] = None) -> Optional[IVDataset]:
        filename = os.path.basename(path)
        T = temperature if temperature is not None else cls.extract_temperature(filename)

        if T is None or T <= 0:
            return None

        df = pd.read_csv(path, sep=None, engine="python")
        U = pd.to_numeric(df.iloc[:, 0], errors="coerce").values
        I = pd.to_numeric(df.iloc[:, 1], errors="coerce").values

        mask = (~np.isnan(U)) & (~np.isnan(I)) & (I > 0) & (U > 0)
        if not np.any(mask):
            return None

        return IVDataset(name=filename, T=T, U=U[mask], I=I[mask])