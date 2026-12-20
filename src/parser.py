import ast
import json
import os
import re
import sys
from typing import Dict, List, Tuple
import numpy as np


class FormulaParser:
    RESERVED_NAMES = {
        "U", "I", "x", "y", "T", "L", "k", "e", "C", "gamma",
        "exp", "log", "ln", "log10", "sqrt", "abs", "sin", "cos", "tan", "pi", "np",
    }

    DEFAULT_PRESETS = {
        "Shklovskii-Efros": "ln_I0 - (W - (C * a_nm * 1e-9 * (V0 ** gamma) * (abs(U) / L)) ** (1 / (1 + gamma))) / (k * T)",
        "Poole-Frenkel": "ln_A + log(abs(U)) - (W - beta * sqrt(abs(U) / L)) / (k * T)",
        "Mott VRH": "ln_I0 - (T0 / T) ** 0.25 + alpha * abs(U)",
        "Power Law": "ln_A + m * log(abs(U)) - W / (k * T)",
        "Generic y(x) Linear": "a * x + b",
        "Generic y(x) Power": "a * (x ** n) + b",
        "Generic U(I) Power": "R0 * (I ** n) + U0",
    }

    GREEK_MAP = {
        "alpha": r"\alpha", "beta": r"\beta", "gamma": r"\gamma", "delta": r"\delta",
        "eps": r"\varepsilon", "epsilon": r"\varepsilon", "theta": r"\theta",
        "lambda": r"\lambda", "mu": r"\mu", "sigma": r"\sigma", "tau": r"\tau",
        "phi": r"\phi", "omega": r"\omega", "pi": r"\pi",
    }

    DEFAULT_BOUNDS = {
        "ln_I0": (-5.0, -50.0, 30.0),
        "ln_A": (-5.0, -50.0, 30.0),
        "W": (0.15, 0.0001, 3.0),
        "a_nm": (15.0, 0.01, 500.0),
        "V0": (0.05, 0.0001, 2.0),
        "beta": (1e-4, 0.0, 1.0),
        "T0": (1e5, 1.0, 1e8),
        "m": (1.0, -10.0, 20.0),
        "a": (1.0, -1e6, 1e6),
        "b": (0.0, -1e6, 1e6),
        "n": (1.0, -20.0, 20.0),
        "R0": (1.0, 0.0, 1e9),
        "U0": (0.0, -1e6, 1e6),
    }

    def __init__(self):
        self.formula_str: str = ""
        self.target_expr: str = "ln(I)"
        self.x_var: str = "U"
        self.compiled_code = None
        self.compiled_target = None
        self.param_names: List[str] = []
        self.latex_str: str = ""
        self.presets: Dict[str, str] = self._load_all_presets()

    @staticmethod
    def _get_presets_path() -> str:
        if getattr(sys, "frozen", False):
            base_dir = os.path.dirname(sys.executable)
        else:
            base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        return os.path.join(base_dir, "user_presets.json")

    def _load_all_presets(self) -> Dict[str, str]:
        combined = dict(self.DEFAULT_PRESETS)
        path = self._get_presets_path()
        if os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    user_data = json.load(f)
                if isinstance(user_data, dict):
                    combined.update({str(k): str(v) for k, v in user_data.items()})
            except Exception:
                pass
        return combined

    def _save_user_presets(self):
        user_only = {
            k: v for k, v in self.presets.items()
            if k not in self.DEFAULT_PRESETS or v != self.DEFAULT_PRESETS[k]
        }
        try:
            with open(self._get_presets_path(), "w", encoding="utf-8") as f:
                json.dump(user_only, f, ensure_ascii=False, indent=2)
        except Exception:
            pass

    def save_preset(self, name: str, formula_str: str):
        self.compile(formula_str, self.target_expr, self.x_var)
        self.presets[name] = formula_str.strip()
        self._save_user_presets()

    def delete_preset(self, name: str) -> bool:
        if name in self.DEFAULT_PRESETS:
            return False
        if name in self.presets:
            del self.presets[name]
            self._save_user_presets()
            return True
        return False

    def compile(self, formula_str: str, target_expr: str = "ln(I)", x_var: str = "U") -> List[str]:
        formula_str = formula_str.strip()
        target_expr = (target_expr or "ln(I)").strip()
        x_var = (x_var or "U").strip()

        tree = ast.parse(formula_str, mode="eval")
        target_tree = ast.parse(target_expr, mode="eval")

        params = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                if node.id not in self.RESERVED_NAMES and node.id not in params:
                    params.append(node.id)

        compiled = compile(formula_str, "<formula>", "eval")
        compiled_target = compile(target_expr, "<target>", "eval")

        test_params = {p: self.get_default_bounds(p)[0] for p in params}
        test_U = np.array([1.0, 2.0])
        test_I = np.array([1e-9, 2e-9])
        self._eval_raw(compiled, test_U, test_I, 300.0, 1e-6, x_var, test_params)
        self._eval_raw(compiled_target, test_U, test_I, 300.0, 1e-6, x_var, test_params)

        self.formula_str = formula_str
        self.target_expr = target_expr
        self.x_var = x_var
        self.compiled_code = compiled
        self.compiled_target = compiled_target
        self.param_names = params
        lhs_latex = self._ast_to_latex(target_tree)
        self.latex_str = rf"{lhs_latex} = {self._ast_to_latex(tree)}"
        return params

    def evaluate(self, U: np.ndarray, I: np.ndarray, T: float, L: float, params: Dict[str, float]) -> np.ndarray:
        if self.compiled_code is None:
            raise RuntimeError("Formula is not compiled.")
        return self._eval_raw(self.compiled_code, U, I, T, L, self.x_var, params)

    def evaluate_x(self, U: np.ndarray, I: np.ndarray, T: float, L: float) -> np.ndarray:
        if self.x_var == "U":
            return np.asarray(U, dtype=float)
        if self.x_var == "I":
            return np.asarray(I, dtype=float)
        if self.x_var == "x":
            return np.asarray(U, dtype=float)
        if self.x_var == "T":
            return np.full_like(U, float(T), dtype=float)
        if self.x_var == "L":
            return np.full_like(U, float(L), dtype=float)
        return np.asarray(U, dtype=float)

    def evaluate_y(self, U: np.ndarray, I: np.ndarray, T: float, L: float) -> np.ndarray:
        if self.compiled_target is None:
            return np.log(np.maximum(np.asarray(I, dtype=float), 1e-30))
        return self._eval_raw(self.compiled_target, U, I, T, L, self.x_var, {})

    @classmethod
    def get_default_bounds(cls, param_name: str) -> Tuple[float, float, float]:
        return cls.DEFAULT_BOUNDS.get(param_name, (1.0, -100.0, 100.0))

    @staticmethod
    def _eval_raw(
        compiled_code,
        U: np.ndarray,
        I: np.ndarray,
        T: float,
        L: float,
        x_var: str,
        params: Dict[str, float],
    ) -> np.ndarray:
        u_arr = np.asarray(U, dtype=float)
        i_arr = np.asarray(I, dtype=float)
        u_safe = np.where(np.abs(u_arr) > 1e-12, u_arr, 1e-12)
        i_safe = np.where(np.abs(i_arr) > 1e-30, i_arr, 1e-30)

        env = {
            "U": u_safe,
            "I": i_safe,
            "x": u_safe if x_var in ("x", "U") else i_safe,
            "y": np.log(i_safe),
            "T": T,
            "L": max(L, 1e-12),
            "k": 8.617333262e-5,
            "e": 1.602176634e-19,
            "C": 0.25,
            "gamma": 0.9,
            "exp": np.exp,
            "log": np.log,
            "log10": np.log10,
            "sqrt": np.sqrt,
            "abs": np.abs,
            "sin": np.sin,
            "cos": np.cos,
            "tan": np.tan,
            "pi": np.pi,
            "np": np,
            "log": np.log,
            "ln": np.log,
            "log10": np.log10,
        }
        env.update(params)

        res = eval(compiled_code, {"__builtins__": {}}, env)
        if np.ndim(res) == 0:
            res = np.full_like(u_arr, float(res), dtype=float)
        return np.asarray(res, dtype=float)

    def _format_symbol(self, name: str) -> str:
        if name in self.GREEK_MAP:
            return self.GREEK_MAP[name]

        if name.startswith("ln_"):
            return rf"\ln({self._format_symbol(name[3:])})"

        if "_" in name:
            base, sub = name.split("_", 1)
            return rf"{self.GREEK_MAP.get(base, base)}_{{\mathrm{{{sub}}}}}"

        match = re.match(r"^([A-Za-z]+)(\d+)$", name)
        if match:
            base, num = match.groups()
            return rf"{self.GREEK_MAP.get(base, base)}_{{{num}}}"

        return name

    def _ast_to_latex(self, node) -> str:
        if isinstance(node, ast.Expression):
            return self._ast_to_latex(node.body)

        if isinstance(node, ast.Constant):
            val = node.value
            if isinstance(val, float) and ("e" in f"{val:g}" or "E" in f"{val:g}"):
                mantissa, exp_part = f"{val:.2e}".split("e")
                mantissa = mantissa.rstrip("0").rstrip(".")
                exp_int = int(exp_part)
                return rf"10^{{{exp_int}}}" if mantissa == "1" else rf"{mantissa}\cdot 10^{{{exp_int}}}"
            return str(val)

        if isinstance(node, ast.Name):
            return self._format_symbol(node.id)

        if isinstance(node, ast.UnaryOp):
            operand = self._ast_to_latex(node.operand)
            if isinstance(node.op, ast.USub):
                if isinstance(node.operand, ast.BinOp) and isinstance(node.operand.op, (ast.Add, ast.Sub)):
                    return rf"-({operand})"
                return rf"-{operand}"
            if isinstance(node.op, ast.UAdd):
                return rf"+{operand}"

        if isinstance(node, ast.BinOp):
            left = self._ast_to_latex(node.left)
            right = self._ast_to_latex(node.right)

            if isinstance(node.op, ast.Add):
                return rf"{left} + {right}"

            if isinstance(node.op, ast.Sub):
                if isinstance(node.right, ast.BinOp) and isinstance(node.right.op, (ast.Add, ast.Sub)):
                    right = rf"\left({right}\right)"
                return rf"{left} - {right}"

            if isinstance(node.op, ast.Mult):
                if isinstance(node.left, ast.BinOp) and isinstance(node.left.op, (ast.Add, ast.Sub)):
                    left = rf"\left({left}\right)"
                if isinstance(node.right, ast.BinOp) and isinstance(node.right.op, (ast.Add, ast.Sub)):
                    right = rf"\left({right}\right)"
                return rf"{left} \cdot {right}"

            if isinstance(node.op, ast.Div):
                return rf"\frac{{{left}}}{{{right}}}"

            if isinstance(node.op, ast.Pow):
                if isinstance(node.left, (ast.BinOp, ast.UnaryOp, ast.Call)):
                    left = rf"\left({left}\right)"
                return rf"{left}^{{{right}}}"

        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            fname = node.func.id
            args = [self._ast_to_latex(a) for a in node.args]
            arg0 = args[0] if args else ""

            if fname == "sqrt":
                return rf"\sqrt{{{arg0}}}"
            if fname == "abs":
                return rf"|{arg0}|"
            if fname == "exp":
                return rf"e^{{{arg0}}}"
            if fname in ("log", "ln"):
                return rf"\ln\left({arg0}\right)"
            if fname == "log10":
                return rf"\lg\left({arg0}\right)"
            if fname in ("sin", "cos", "tan"):
                return rf"\{fname}\left({arg0}\right)"

            return rf"\mathrm{{{fname}}}\left({', '.join(args)}\right)"

        return ""