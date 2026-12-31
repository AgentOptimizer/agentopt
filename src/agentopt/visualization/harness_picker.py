"""Native setup window for the offline model × harness replay."""

import math
from dataclasses import replace
from pathlib import Path
from tkinter import filedialog, font, messagebox, ttk
import tkinter as tk

from .live_pareto import BG, EDGE, MINT, MUTED, PANEL, TEXT


def _harness_label(pair):
    parts = [pair.harness]
    if pair.harness_config_id:
        parts.append(pair.harness_config_id)
    label = " · ".join(parts)
    return f"{label} @ {pair.harness_version}" if pair.harness_version else label


def _compact_label(text, measure, width):
    """Keep both ends of long profile names. The full ID is shown below the box."""
    if measure(text) <= width:
        return text
    low, high = 1, len(text) // 2
    while low < high:
        size = (low + high + 1) // 2
        if measure(f"{text[:size]}…{text[-size:]}") <= width:
            low = size
        else:
            high = size - 1
    return f"{text[:low]}…{text[-low:]}"


class HarnessPicker:
    def __init__(self, root, data, runs_dir):
        self.root, self.data, self.runs_dir = root, data, runs_dir
        self.result = self.saved = None
        self.selected = set(data.pairs)
        root.title("AgentOpt · Model × Harness")
        root.configure(bg=BG)
        root.resizable(False, False)
        self.font = "Segoe UI" if root.tk.call("tk", "windowingsystem") == "win32" else "TkDefaultFont"
        style = ttk.Style(root)
        style.theme_use("clam")
        style.configure(".", font=(self.font, 10), background=PANEL, foreground=TEXT)
        style.configure("Treeview", rowheight=self.px(24), borderwidth=0, fieldbackground=PANEL)
        style.configure("Treeview.Heading", background=BG, foreground=MUTED, padding=5, relief="flat")
        style.map("Treeview", background=[("selected", "#e4f3ed")], foreground=[("selected", MINT)])
        style.configure("TCombobox", padding=6, bordercolor=EDGE, arrowcolor=MINT)
        style.map("TCombobox", fieldbackground=[("readonly", PANEL)],
                  selectbackground=[("readonly", PANEL)], selectforeground=[("readonly", TEXT)])
        style.configure("TButton", foreground=TEXT, background=PANEL, bordercolor=EDGE, padding=(10, 6))
        style.map("TButton", background=[("active", "#e4f3ed")], foreground=[("disabled", MUTED)])
        style.configure("Primary.TButton", background=MINT, foreground=PANEL, bordercolor=MINT)
        style.map("Primary.TButton", background=[("disabled", EDGE), ("active", "#10675c")],
                  foreground=[("disabled", MUTED)])

        main = tk.Frame(root, bg=BG, padx=self.px(24), pady=self.px(19))
        main.pack()
        head = tk.Frame(main, bg=BG)
        head.pack(fill="x")
        self.label(head, "AgentOpt", 19, MINT, bold=True).pack(side="left")
        self.label(head, "Offline replay", 11, MINT, bold=True).pack(side="right")
        self.label(main, f"Model × Harness   ·   ALE-CLI   ·   {len(data.tasks)} tasks   ·   CC-Gittins",
                   11, MUTED).pack(anchor="w", pady=(3, self.px(15)))

        body = tk.Frame(main, bg=BG)
        body.pack(fill="x")
        left = self.panel(body)
        left.pack(side="left", fill="y", padx=(0, self.px(13)))
        right = self.panel(body)
        right.pack(side="right", fill="both", expand=True)
        self.label(left, "Configuration", 14, bold=True).pack(anchor="w")
        self.model = self.dropdown(left, "Model", sorted({p.model for p in data.pairs}))
        self.harness = self.dropdown(left, "Harness", [])
        self.model.bind("<<ComboboxSelected>>", self.change_model)
        self.harness.bind("<<ComboboxSelected>>", self.focus_pair)
        self.available = self.label(left, "", 9, MUTED)
        self.available.configure(wraplength=self.px(225), justify="left")
        self.available.pack(anchor="w", pady=(5, 9))
        pair_actions = tk.Frame(left, bg=PANEL)
        pair_actions.pack(fill="x")
        self.only = ttk.Button(pair_actions, text="Use only this pair", width=15,
                               command=lambda: self.set_pairs([self.pair]))
        self.only.pack(side="left")
        self.add = ttk.Button(pair_actions, text="Add pair", width=9,
                              command=lambda: self.set_pairs(self.selected | {self.pair}))
        self.add.pack(side="right", padx=(5, 0))

        self.budget = self.dropdown(left, "Evaluation coverage limit", ["10%", "30%", "50%", "100%"])
        self.budget.set("30%")
        self.budget.bind("<<ComboboxSelected>>", self.refresh)
        self.limit = self.label(left, "", 9, MUTED)
        self.limit.pack(anchor="w", pady=(6, 0))
        self.heading = self.label(right, "", 14, bold=True)
        self.heading.pack(anchor="w", pady=(0, self.px(10)))
        table = tk.Frame(right, bg=PANEL)
        table.pack(fill="both", expand=True)
        columns = [("Model", "model", 160), ("Harness", "harness", 130)]
        if any(p.harness_version for p in data.pairs):
            columns.append(("Version", "harness_version", 95))
        if any(p.harness_config_id for p in data.pairs):
            columns.append(("Config ID", "harness_config_id", 100))
        self.fields = [field for _, field, _ in columns]
        self.tree = ttk.Treeview(table, columns=[name for name, _, _ in columns], show="headings",
                                 selectmode="browse", height=10)
        cell_font = font.Font(root, font=style.lookup("Treeview", "font"))
        for label, field, width in columns:
            measured = max(cell_font.measure(getattr(p, field) or "") for p in data.pairs)
            minimum = max(measured + self.px(14), cell_font.measure(label) + self.px(22))
            self.tree.heading(label, text=label, anchor="w")
            self.tree.column(label, width=self.px(width), minwidth=minimum, anchor="w")
        if any(self.tree.column(name, "minwidth") > self.px(width) for name, _, width in columns):
            horizontal = ttk.Scrollbar(table, orient="horizontal", command=self.tree.xview)
            self.tree.configure(xscrollcommand=horizontal.set)
            horizontal.pack(side="bottom", fill="x")
        scroll = ttk.Scrollbar(table, command=self.tree.yview)
        self.tree.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.tree.pack(side="left", fill="both", expand=True)
        self.tree.bind("<<TreeviewSelect>>", self.choose_row)
        actions = tk.Frame(right, bg=PANEL)
        actions.pack(fill="x", pady=(self.px(10), 0))
        self.all = ttk.Button(actions, text="Select all", command=lambda: self.set_pairs(data.pairs))
        self.all.pack(side="left")
        self.clear = ttk.Button(actions, text="Clear", command=lambda: self.set_pairs(()))
        self.clear.pack(side="left", padx=6)
        self.remove = ttk.Button(actions, text="Remove", command=self.remove_row)
        self.remove.pack(side="right")

        self.note = self.label(main, "", 10, MUTED)
        self.note.pack(anchor="w", pady=(self.px(12), self.px(9)))
        footer = tk.Frame(main, bg=BG)
        footer.pack(fill="x")
        self.resume = ttk.Button(footer, text="Resume…", command=self.pick_checkpoint)
        self.resume.pack(side="left")
        self.start = ttk.Button(footer, text="Start replay", style="Primary.TButton", command=self.accept)
        self.start.pack(side="right")
        self.change_model()
        self.refresh()

    def px(self, size):
        return round(size * self.root.winfo_fpixels("1i") / 96)

    def label(self, parent, text, size, color=TEXT, *, bold=False):
        return tk.Label(parent, text=text, anchor="w", bg=parent["bg"], fg=color,
                        font=(self.font, size, "bold" if bold else "normal"))

    def panel(self, parent):
        return tk.Frame(parent, bg=PANEL, highlightbackground=EDGE, highlightthickness=1,
                        padx=self.px(16), pady=self.px(14))

    def dropdown(self, parent, label, values):
        self.label(parent, label, 10, MUTED).pack(anchor="w", pady=(self.px(12), 4))
        box = ttk.Combobox(parent, state="readonly", values=values, width=27, font=(self.font, 11))
        box.pack(fill="x")
        if values:
            box.current(0)
        return box

    def change_model(self, event=None):
        self.choices = [p for p in self.data.pairs if p.model == self.model.get()]
        measure = font.Font(self.root, font=self.harness["font"]).measure
        labels = [_harness_label(p) for p in self.choices]
        options = [_compact_label(label, measure, self.px(202)) for label in labels]
        # Tk resolves duplicate display strings to the first entry.
        if len(set(options)) != len(options):
            options = [f"{i}. {_compact_label(label, measure, self.px(170))}"
                       for i, label in enumerate(labels, 1)]
        self.harness.configure(values=options)
        self.harness.current(0)
        self.focus_pair()

    def focus_pair(self, event=None):
        # The end of a long profile label can be clipped by a readonly combobox.
        pair = self.pair
        detail = []
        if pair.harness_version:
            detail.append(f"Version {pair.harness_version}")
        if pair.harness_config_id:
            detail.append(f"Config ID {pair.harness_config_id}")
        count = len(self.choices)
        self.available.configure(text=" · ".join(detail) or
                                 f"{count} measured {'harness' if count == 1 else 'harnesses'} for this model")
        self.add.configure(state="disabled" if self.saved or self.pair in self.selected else "normal")
        self.only.configure(state="disabled" if self.saved or self.selected == {self.pair} else "normal")

    @property
    def pair(self):
        return self.choices[self.harness.current()]

    def set_pairs(self, pairs):
        self.selected = set(pairs)
        self.refresh()

    def choose_row(self, event):
        selection = self.tree.selection()
        self.remove.configure(state="normal" if selection and not self.saved else "disabled")
        if selection:
            pair = self.data.pairs[int(selection[0])]
            self.model.set(pair.model)
            self.change_model()
            self.harness.current(self.choices.index(pair))
            self.focus_pair()

    def remove_row(self):
        if selected := self.tree.selection():
            self.set_pairs(self.selected - {self.data.pairs[int(selected[0])]})

    def refresh(self, event=None):
        count = len(self.selected)
        total = count * len(self.data.tasks)
        self.heading.configure(text=f"Selected pairs ({count})")
        self.tree.delete(*self.tree.get_children())
        for i, pair in enumerate(self.data.pairs):
            if pair in self.selected:
                values = [getattr(pair, field) or "" for field in self.fields]
                self.tree.insert("", "end", iid=str(i), values=values)
        self.focus_pair()
        self.limit.configure(text=f"Up to {math.ceil(self.coverage / 100 * total):,} of {total:,} cells")
        self.start.configure(state="normal" if count else "disabled")
        self.remove.configure(state="disabled")
        self.all.configure(state="disabled" if self.saved or count == len(self.data.pairs) else "normal")
        self.clear.configure(state="disabled" if self.saved or not count else "normal")
        for box in (self.model, self.harness):
            box.configure(state="disabled" if self.saved else "readonly")
        if self.saved:
            text = f"Restoring {len(self.saved.prefix):,} cells. Keep or raise the coverage limit."
        elif not count:
            text = "Choose a model and harness, then add a pair to begin."
        elif count == 1:
            text = "One pair selected. Add another to compare configurations."
        else:
            text = "Quality vs. deployment cost   ·   Historical data only   ·   No API calls or uploads"
        self.note.configure(text=text)

    @property
    def coverage(self):
        return int(self.budget.get().rstrip("%"))

    def pick_checkpoint(self):
        from ..harness_replay import resume_plan

        if self.saved:
            self.saved = None
        else:
            path = filedialog.askopenfilename(
                parent=self.root, title="Open a replay checkpoint.json", initialdir=self.runs_dir,
                filetypes=[("Replay checkpoint", "*checkpoint.json"), ("JSON", "*.json")])
            if not path:
                return
            try:
                self.saved = resume_plan(self.data, Path(path))
            except (OSError, ValueError) as error:
                messagebox.showerror("Cannot resume", str(error), parent=self.root)
                return
        minimum = self.saved.coverage if self.saved else 0
        self.budget.configure(values=[f"{v}%" for v in sorted({10, 30, 50, 100, minimum or 30}) if v >= minimum])
        self.budget.set(f"{minimum or 30}%")
        self.resume.configure(text="New replay" if self.saved else "Resume…")
        self.start.configure(text="Continue replay" if self.saved else "Start replay")
        self.set_pairs(self.saved.pairs if self.saved else self.data.pairs)

    def accept(self):
        from ..harness_replay import ReplayPlan, candidates

        if self.saved:
            self.result = replace(self.saved, coverage=self.coverage)
        else:
            self.result = ReplayPlan(candidates(self.data, self.selected), self.coverage)
        self.root.destroy()


def choose_plan(data, runs_dir):
    root = tk.Tk()
    picker = HarnessPicker(root, data, runs_dir)
    root.mainloop()
    return picker.result
