import os
from typing import Callable, Dict, List
import tkinter as tk
from tkinter import ttk, filedialog, simpledialog, messagebox

import numpy as np
import matplotlib

matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

from models import IVDataset, ModelParameter
from loader import CSVLoader
from parser import FormulaParser
from fitter import GlobalFitter


class ParameterCard(ttk.LabelFrame):
    def __init__(self, master, param: ModelParameter, on_change: Callable[[], None]):
        super().__init__(master, text=f"Parameter: {param.name}", padding=5)
        self.param_name = param.name
        self.on_change = on_change

        self.var_val = tk.DoubleVar(value=param.value)
        self.var_min = tk.DoubleVar(value=param.min_val)
        self.var_max = tk.DoubleVar(value=param.max_val)
        self.var_fix = tk.BooleanVar(value=param.is_fixed)

        self._build_ui(param.min_val, param.max_val)

    def _build_ui(self, min_val: float, max_val: float):
        row_top = ttk.Frame(self)
        row_top.pack(fill=tk.X)

        ttk.Label(row_top, text="Val:").pack(side=tk.LEFT)
        ent_val = ttk.Entry(row_top, textvariable=self.var_val, width=9)
        ent_val.pack(side=tk.LEFT, padx=(3, 6))
        ent_val.bind("<Return>", lambda e: self.on_change())

        ttk.Checkbutton(row_top, text="Fix", variable=self.var_fix).pack(side=tk.RIGHT)

        row_bounds = ttk.Frame(self)
        row_bounds.pack(fill=tk.X, pady=(3, 0))

        ttk.Label(row_bounds, text="Min:").pack(side=tk.LEFT)
        ent_min = ttk.Entry(row_bounds, textvariable=self.var_min, width=7)
        ent_min.pack(side=tk.LEFT, padx=(3, 6))

        ttk.Label(row_bounds, text="Max:").pack(side=tk.LEFT)
        ent_max = ttk.Entry(row_bounds, textvariable=self.var_max, width=7)
        ent_max.pack(side=tk.LEFT, padx=(3, 0))

        self.scale = ttk.Scale(
            self,
            from_=min_val,
            to=max_val,
            variable=self.var_val,
            orient=tk.HORIZONTAL,
            command=lambda v: self.on_change(),
        )
        self.scale.pack(fill=tk.X, pady=(4, 0))
        self.scale.bind("<Button-1>", self._on_scale_click)

        ent_min.bind("<Return>", lambda e: self.sync_limits())
        ent_max.bind("<Return>", lambda e: self.sync_limits())

    def _on_scale_click(self, event):
        width = self.scale.winfo_width()
        if width <= 0:
            return

        ratio = min(max(event.x / width, 0.0), 1.0)
        vmin = float(self.scale.cget("from"))
        vmax = float(self.scale.cget("to"))
        new_val = vmin + ratio * (vmax - vmin)

        self.var_val.set(round(new_val, 6))
        self.on_change()

    def sync_limits(self):
        try:
            vmin = float(self.var_min.get())
            vmax = float(self.var_max.get())
            self.scale.configure(from_=vmin, to=vmax)
        except ValueError:
            pass

    def get_model(self) -> ModelParameter:
        self.sync_limits()
        return ModelParameter(
            name=self.param_name,
            value=float(self.var_val.get()),
            min_val=float(self.var_min.get()),
            max_val=float(self.var_max.get()),
            is_fixed=bool(self.var_fix.get()),
        )

    def set_value(self, val: float):
        self.var_val.set(round(val, 6))


class FormulaPreview(ttk.Frame):
    def __init__(self, master):
        super().__init__(master)
        self.fig = plt.Figure(figsize=(8.0, 0.8), dpi=90)
        self.fig.patch.set_facecolor("#ffffff")

        self.text_obj = self.fig.text(
            0.5, 0.5, "",
            ha="center", va="center",
            fontsize=13, color="#1a237e",
        )

        self.canvas = FigureCanvasTkAgg(self.fig, master=self)
        widget = self.canvas.get_tk_widget()
        widget.configure(highlightthickness=1, highlightbackground="#cfd8dc")
        widget.pack(fill=tk.X)

    def render(self, latex_str: str, fallback: str = ""):
        try:
            self.text_obj.set_text(f"${latex_str}$" if latex_str else fallback)
        except Exception:
            self.text_obj.set_text(fallback)
        self.canvas.draw_idle()


class PlotCanvas(ttk.Frame):
    def __init__(self, master, on_scale_change: Callable[[str, str], None] = None):
        super().__init__(master)
        self.on_scale_change = on_scale_change
        self.xscale = "linear"
        self.yscale = "linear"
        self.xlabel = "U"
        self.ylabel = "ln(I)"

        scale_bar = ttk.Frame(self)
        scale_bar.pack(fill=tk.X, pady=(0, 4))

        ttk.Label(scale_bar, text="X scale:").pack(side=tk.LEFT)
        self.xscale_var = tk.StringVar(value="linear")
        xscale_cb = ttk.Combobox(
            scale_bar,
            textvariable=self.xscale_var,
            values=["linear", "log"],
            state="readonly",
            width=8,
        )
        xscale_cb.pack(side=tk.LEFT, padx=(4, 12))
        xscale_cb.bind("<<ComboboxSelected>>", self._handle_scale_ui)

        ttk.Label(scale_bar, text="Y scale:").pack(side=tk.LEFT)
        self.yscale_var = tk.StringVar(value="linear")
        yscale_cb = ttk.Combobox(
            scale_bar,
            textvariable=self.yscale_var,
            values=["linear", "log"],
            state="readonly",
            width=8,
        )
        yscale_cb.pack(side=tk.LEFT, padx=(4, 0))
        yscale_cb.bind("<<ComboboxSelected>>", self._handle_scale_ui)

        self.fig, self.ax = plt.subplots(figsize=(8, 4.5), dpi=90)
        self.fig.subplots_adjust(left=0.08, right=0.97, top=0.92, bottom=0.12)
        self.fit_lines = []
        self.bg_cache = None

        self.canvas = FigureCanvasTkAgg(self.fig, master=self)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        NavigationToolbar2Tk(self.canvas, self).update()

        self._setup_axes("Load CSV files with data", self.xlabel, self.ylabel)
        self.canvas.mpl_connect("draw_event", self._on_draw)

    def _handle_scale_ui(self, event=None):
        self.xscale = self.xscale_var.get()
        self.yscale = self.yscale_var.get()
        if self.on_scale_change:
            self.on_scale_change(self.xscale, self.yscale)

    def _on_draw(self, event):
        if self.fit_lines:
            self.bg_cache = self.fig.canvas.copy_from_bbox(self.ax.bbox)

    def _setup_axes(self, title: str, xlabel: str = "U", ylabel: str = "ln(I)"):
        self.xlabel = xlabel
        self.ylabel = ylabel
        self.ax.clear()
        self.ax.set_xlabel(xlabel, fontsize=10)
        self.ax.set_ylabel(ylabel, fontsize=10)
        try:
            self.ax.set_xscale(self.xscale)
        except Exception:
            self.ax.set_xscale("linear")
        try:
            self.ax.set_yscale(self.yscale)
        except Exception:
            self.ax.set_yscale("linear")
        self.ax.grid(True, linestyle=":", alpha=0.7)
        self.ax.set_title(title, fontsize=11, pad=8)

    def plot_all(
        self,
        datasets: List[IVDataset],
        xs_list: List[np.ndarray],
        ys_list: List[np.ndarray],
        predictions: List[np.ndarray],
        title_latex: str = "",
        xlabel: str = "U",
        ylabel: str = "ln(I)",
    ):
        title = f"Model: ${title_latex}$" if title_latex else "Global Fit"
        try:
            self._setup_axes(title, xlabel, ylabel)
        except Exception:
            self._setup_axes("Global Fit", xlabel, ylabel)

        self.fit_lines.clear()
        self.bg_cache = None

        if not datasets:
            self.canvas.draw()
            return

        colors = plt.cm.viridis(np.linspace(0, 0.9, len(datasets)))
        for idx, (d, x_val, y_val, y_pred) in enumerate(zip(datasets, xs_list, ys_list, predictions)):
            self.ax.scatter(
                x_val, y_val,
                color=colors[idx],
                label=f"Exp. T = {d.T} K",
                s=24,
            )
            line, = self.ax.plot(
                x_val, y_pred,
                color=colors[idx],
                linestyle="--",
                linewidth=2,
                label=f"Model T = {d.T} K",
                animated=True,
            )
            self.fit_lines.append(line)

        self.ax.legend(fontsize=9)
        self.canvas.draw()
        self.bg_cache = self.fig.canvas.copy_from_bbox(self.ax.bbox)

        for line in self.fit_lines:
            self.ax.draw_artist(line)
        self.fig.canvas.blit(self.ax.bbox)

    def update_curves(self, predictions: List[np.ndarray]):
        if self.bg_cache is None:
            self.canvas.draw_idle()
            return

        self.fig.canvas.restore_region(self.bg_cache)
        for line, y_pred in zip(self.fit_lines, predictions):
            line.set_ydata(y_pred)
            self.ax.draw_artist(line)
        self.fig.canvas.blit(self.ax.bbox)
        self.fig.canvas.flush_events()


class MainWindow:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Curve Approximator")

        screen_w = self.root.winfo_screenwidth()
        screen_h = self.root.winfo_screenheight()
        win_w = int(screen_w * 0.85)
        win_h = int(screen_h * 0.85)
        pos_x = (screen_w - win_w) // 2
        pos_y = (screen_h - win_h) // 2

        self.root.geometry(f"{win_w}x{win_h}+{pos_x}+{pos_y}")
        self.root.resizable(False, False)

        style = ttk.Style()
        style.configure(".", font=("Segoe UI", 10))
        style.configure("TButton", font=("Segoe UI", 10, "bold"), padding=4)
        style.configure("Header.TLabel", font=("Segoe UI", 10, "bold"))

        self.parser = FormulaParser()
        self.datasets: List[IVDataset] = []
        self.cards: Dict[str, ParameterCard] = {}
        self._update_job = None

        self._build_layout()
        self.apply_formula(initial=True)

    def _build_layout(self):
        main_pane = ttk.PanedWindow(self.root, orient=tk.HORIZONTAL)
        main_pane.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)

        left_container = ttk.Frame(main_pane)
        main_pane.add(left_container, weight=4)

        self._build_formula_section(left_container)

        self.plot_canvas = PlotCanvas(
            left_container,
            on_scale_change=lambda xs, ys: self.redraw_plot(),
        )
        self.plot_canvas.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        right_container = ttk.Frame(main_pane, width=290)
        right_container.pack_propagate(False)
        main_pane.add(right_container, weight=1)

        canvas = tk.Canvas(right_container, highlightthickness=0)
        scrollbar = ttk.Scrollbar(right_container, orient="vertical", command=canvas.yview)
        self.ctrl_frame = ttk.Frame(canvas, padding=6)

        win_id = canvas.create_window((0, 0), window=self.ctrl_frame, anchor="nw")

        self.ctrl_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all")),
        )
        canvas.bind(
            "<Configure>",
            lambda e: canvas.itemconfigure(win_id, width=e.width),
        )
        canvas.configure(yscrollcommand=scrollbar.set)

        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        self._build_data_section()
        self._build_params_section()
        self._build_fit_section()

    def _build_formula_section(self, parent):
        box = ttk.LabelFrame(parent, text="Theoretical Model", padding=6)
        box.pack(side=tk.BOTTOM, fill=tk.X, pady=(6, 0))

        row_axes = ttk.Frame(box)
        row_axes.pack(fill=tk.X, pady=(0, 4))

        ttk.Label(row_axes, text="Target Y:").pack(side=tk.LEFT)
        self.target_var = tk.StringVar(value="ln(I)")
        target_cb = ttk.Combobox(
            row_axes,
            textvariable=self.target_var,
            values=["ln(I)", "I", "U", "y"],
            width=8,
        )
        target_cb.pack(side=tk.LEFT, padx=(4, 12))
        target_cb.bind("<Return>", lambda e: self.apply_formula())

        ttk.Label(row_axes, text="Arg X:").pack(side=tk.LEFT)
        self.xvar_var = tk.StringVar(value="U")
        xvar_cb = ttk.Combobox(
            row_axes,
            textvariable=self.xvar_var,
            values=["U", "I", "x", "T"],
            state="readonly",
            width=6,
        )
        xvar_cb.pack(side=tk.LEFT, padx=(4, 0))
        xvar_cb.bind("<<ComboboxSelected>>", lambda e: self.apply_formula())

        row_input = ttk.Frame(box)
        row_input.pack(fill=tk.X, pady=(0, 4))

        default_preset = "Shklovskii-Efros"
        self.preset_var = tk.StringVar(value=default_preset)

        self.preset_cb = ttk.Combobox(
            row_input,
            textvariable=self.preset_var,
            values=list(self.parser.presets.keys()),
            state="readonly",
            width=18,
        )
        self.preset_cb.pack(side=tk.LEFT, padx=(0, 6))
        self.preset_cb.bind("<<ComboboxSelected>>", self.on_preset_selected)

        self.formula_var = tk.StringVar(value=self.parser.presets[default_preset])
        formula_entry = ttk.Entry(row_input, textvariable=self.formula_var, font=("Consolas", 10))
        formula_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 6))
        formula_entry.bind("<Return>", lambda e: self.apply_formula())

        ttk.Button(row_input, text="Del", width=4, command=self.on_delete_preset).pack(side=tk.RIGHT, padx=(3, 0))
        ttk.Button(row_input, text="+ Save", width=7, command=self.on_save_preset).pack(side=tk.RIGHT, padx=(3, 0))
        ttk.Button(row_input, text="Apply", width=7, command=self.apply_formula).pack(side=tk.RIGHT)

        self.preview_widget = FormulaPreview(box)
        self.preview_widget.pack(fill=tk.X)

    def _build_data_section(self):
        ttk.Label(self.ctrl_frame, text="Input Data", style="Header.TLabel").pack(anchor="w", pady=(0, 4))

        row = ttk.Frame(self.ctrl_frame)
        row.pack(fill=tk.X, pady=(0, 6))

        ttk.Button(row, text="Load CSV", command=self.on_load_files).pack(side=tk.LEFT, fill=tk.X, expand=True)

        ttk.Label(row, text="  L (um): ").pack(side=tk.LEFT)
        self.var_L = tk.DoubleVar(value=1.0)
        entry_L = ttk.Entry(row, textvariable=self.var_L, width=6)
        entry_L.pack(side=tk.LEFT)
        entry_L.bind("<Return>", lambda e: self.on_param_changed())

        ttk.Separator(self.ctrl_frame, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=6)

    def _build_params_section(self):
        ttk.Label(self.ctrl_frame, text="Fitting Parameters", style="Header.TLabel").pack(anchor="w", pady=(0, 4))

        self.params_container = ttk.Frame(self.ctrl_frame)
        self.params_container.pack(fill=tk.X)

        ttk.Separator(self.ctrl_frame, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=6)

    def _build_fit_section(self):
        ttk.Button(self.ctrl_frame, text="Run Fit", command=self.on_run_fit).pack(fill=tk.X, pady=4)

        self.result_label = ttk.Label(
            self.ctrl_frame,
            text="R² = —",
            font=("Consolas", 9),
            background="#f4f6f8",
            padding=6,
            relief="solid",
            borderwidth=1,
        )
        self.result_label.pack(fill=tk.X, pady=(6, 0))

    def _get_L_meters(self) -> float:
        try:
            val = float(self.var_L.get())
            return val * 1e-6 if val > 0 else 1e-6
        except Exception:
            return 1e-6

    def _get_params_dict(self) -> Dict[str, float]:
        return {name: float(w.var_val.get()) for name, w in self.cards.items()}

    def on_preset_selected(self, event=None):
        preset_name = self.preset_var.get()
        if preset_name in self.parser.presets:
            self.formula_var.set(self.parser.presets[preset_name])
            if preset_name.startswith("Generic y(x)"):
                self.target_var.set("y")
                self.xvar_var.set("x")
            elif preset_name.startswith("Generic U(I)"):
                self.target_var.set("U")
                self.xvar_var.set("I")
            else:
                self.target_var.set("ln(I)")
                self.xvar_var.set("U")
            self.apply_formula()

    def on_save_preset(self):
        formula_str = self.formula_var.get().strip()
        if not formula_str:
            return

        name = simpledialog.askstring(
            "Save Formula Preset",
            "Enter a name for this formula:",
            parent=self.root,
        )
        if not name or not name.strip():
            return

        name = name.strip()
        try:
            self.parser.save_preset(name, formula_str)
            self.preset_cb.configure(values=list(self.parser.presets.keys()))
            self.preset_var.set(name)
            self.apply_formula()
        except Exception as err:
            messagebox.showerror("Formula Error", f"Cannot save invalid formula:\n{err}")

    def on_delete_preset(self):
        name = self.preset_var.get()
        if self.parser.delete_preset(name):
            keys = list(self.parser.presets.keys())
            self.preset_cb.configure(values=keys)
            self.preset_var.set(keys[0])
            self.on_preset_selected()
        else:
            messagebox.showinfo("Info", "Built-in presets cannot be deleted.")

    def apply_formula(self, initial: bool = False):
        formula_str = self.formula_var.get()
        target_expr = self.target_var.get()
        x_var = self.xvar_var.get()
        try:
            param_names = self.parser.compile(formula_str, target_expr=target_expr, x_var=x_var)
        except Exception as err:
            if not initial:
                messagebox.showerror("Formula Error", f"Check syntax:\n{err}")
            return

        self.preview_widget.render(self.parser.latex_str, f"{target_expr} = {formula_str}")

        for child in self.params_container.winfo_children():
            child.destroy()
        self.cards.clear()

        for name in param_names:
            v_init, v_min, v_max = FormulaParser.get_default_bounds(name)
            model = ModelParameter(name=name, value=v_init, min_val=v_min, max_val=v_max)
            card = ParameterCard(self.params_container, model, on_change=self.on_param_changed)
            card.pack(fill=tk.X, pady=3)
            self.cards[name] = card

        if self.datasets:
            self.redraw_plot()

    def on_load_files(self):
        paths = filedialog.askopenfilenames(
            parent=self.root,
            title="Select CSV files with data",
            filetypes=[
                ("CSV files", "*.csv"),
                ("Text files", "*.txt"),
                ("All files", "*.*"),
            ],
        )
        if not paths:
            return

        loaded = []
        for path in paths:
            filename = os.path.basename(path)
            T = CSVLoader.extract_temperature(filename)
            if T is None:
                T = simpledialog.askfloat(
                    "Temperature",
                    f"Enter temperature (K) for:\n{filename}",
                    parent=self.root,
                    minvalue=0.01,
                )
            ds = CSVLoader.load_file(path, temperature=T)
            if ds is not None:
                loaded.append(ds)

        if loaded:
            self.datasets = sorted(loaded, key=lambda d: d.T)
            self.redraw_plot()
        else:
            messagebox.showwarning("Load Error", "Failed to load valid data from selected files.")

    def redraw_plot(self):
        if not self.datasets:
            return

        L = self._get_L_meters()
        p_dict = self._get_params_dict()
        xs_list = [self.parser.evaluate_x(d.U, d.I, d.T, L) for d in self.datasets]
        ys_list = [self.parser.evaluate_y(d.U, d.I, d.T, L) for d in self.datasets]
        preds = [self.parser.evaluate(d.U, d.I, d.T, L, p_dict) for d in self.datasets]

        self.plot_canvas.plot_all(
            self.datasets,
            xs_list,
            ys_list,
            preds,
            title_latex=self.parser.latex_str,
            xlabel=self.parser.x_var,
            ylabel=self.parser.target_expr,
        )
        self._update_metrics(p_dict, L)

    def on_param_changed(self):
        if not self.datasets or self._update_job is not None:
            return
        self._update_job = self.root.after(30, self._perform_plot_update)

    def _perform_plot_update(self):
        self._update_job = None
        if not self.datasets:
            return

        L = self._get_L_meters()
        try:
            p_dict = self._get_params_dict()
            preds = [self.parser.evaluate(d.U, d.I, d.T, L, p_dict) for d in self.datasets]
            self.plot_canvas.update_curves(preds)
            self._update_metrics(p_dict, L)
        except Exception:
            pass

    def _update_metrics(self, p_dict: Dict[str, float], L: float):
        r2 = GlobalFitter.calculate_r2(self.datasets, self.parser, p_dict, L)
        lines = [f"R² = {r2:.6f}"]

        for k, v in p_dict.items():
            if k in ("ln_I0", "ln_A") and -100 < v < 100:
                lines.append(f"{k} = {v:.4f} ({k[3:]} = {np.exp(v):.3e})")
            else:
                lines.append(f"{k} = {v:.5g}")

        self.result_label.config(text="\n".join(lines))

    def on_run_fit(self):
        if not self.datasets or not self.cards:
            return

        models = [c.get_model() for c in self.cards.values()]
        try:
            res = GlobalFitter.fit(self.datasets, self.parser, models, self._get_L_meters())
            if not res.success and "fixed" in res.message:
                messagebox.showinfo("Info", res.message)
                return

            for name, val in res.params.items():
                self.cards[name].set_value(val)
            self.on_param_changed()
        except Exception as err:
            messagebox.showerror("Optimization Error", f"Failed to run fit:\n{err}")