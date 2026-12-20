from dataclasses import dataclass
from typing import Dict
import numpy as np


@dataclass
class IVDataset:
    name: str
    T: float
    U: np.ndarray
    I: np.ndarray

    @property
    def ln_I(self) -> np.ndarray:
        return np.log(self.I)

    @property
    def x_default(self) -> np.ndarray:
        return self.U

    @property
    def y_default(self) -> np.ndarray:
        return self.ln_I


@dataclass
class ModelParameter:
    name: str
    value: float
    min_val: float
    max_val: float
    is_fixed: bool = False


@dataclass
class FitResult:
    params: Dict[str, float]
    r2: float
    success: bool
    message: str