from typing import Dict, List
import numpy as np
from scipy.optimize import least_squares

from models import IVDataset, ModelParameter, FitResult
from parser import FormulaParser


class GlobalFitter:
    @staticmethod
    def calculate_r2(datasets: List[IVDataset], parser: FormulaParser, params: Dict[str, float], L: float) -> float:
        if not datasets:
            return float("nan")

        y_true = np.concatenate([parser.evaluate_y(d.U, d.I, d.T, L) for d in datasets])
        y_pred = np.concatenate([parser.evaluate(d.U, d.I, d.T, L, params) for d in datasets])

        if np.any(~np.isfinite(y_pred)) or np.any(~np.isfinite(y_true)):
            return float("nan")

        ss_res = np.sum((y_true - y_pred) ** 2)
        ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
        return 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0

    @classmethod
    def fit(
        cls,
        datasets: List[IVDataset],
        parser: FormulaParser,
        parameters: List[ModelParameter],
        L: float,
    ) -> FitResult:
        free_params = [p for p in parameters if not p.is_fixed]
        if not free_params:
            curr = {p.name: p.value for p in parameters}
            r2 = cls.calculate_r2(datasets, parser, curr, L)
            return FitResult(curr, r2, False, "All parameters are fixed.")

        p0 = np.array([p.value for p in free_params], dtype=float)
        lb = np.array([p.min_val for p in free_params], dtype=float)
        ub = np.array([p.max_val for p in free_params], dtype=float)
        p0 = np.clip(p0, lb + 1e-12, ub - 1e-12)

        base_dict = {p.name: p.value for p in parameters}
        free_names = [p.name for p in free_params]

        def residuals(p_vec: np.ndarray) -> np.ndarray:
            curr_dict = base_dict.copy()
            for name, val in zip(free_names, p_vec):
                curr_dict[name] = val

            res = []
            for d in datasets:
                y_target = parser.evaluate_y(d.U, d.I, d.T, L)
                pred = parser.evaluate(d.U, d.I, d.T, L, curr_dict)
                diff = y_target - pred
                res.append(np.where(np.isfinite(diff), diff, 1e6))
            return np.concatenate(res)

        opt = least_squares(
            residuals,
            p0,
            bounds=(lb, ub),
            method="trf",
            x_scale="jac",
            ftol=1e-10,
            xtol=1e-10,
            gtol=1e-10,
            max_nfev=2000,
        )

        final_dict = base_dict.copy()
        for name, val in zip(free_names, opt.x):
            final_dict[name] = float(val)

        r2 = cls.calculate_r2(datasets, parser, final_dict, L)
        return FitResult(final_dict, r2, opt.success, opt.message)