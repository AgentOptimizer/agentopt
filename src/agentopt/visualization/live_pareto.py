"""Fixed-size desktop view for live model-selection snapshots."""

from __future__ import annotations

from contextlib import nullcontext
from collections import deque
import importlib
import math
import os
import subprocess
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile
from queue import Empty, Queue
from threading import Event, Thread, current_thread, main_thread
from textwrap import wrap

from ..harness import display_combo
from ..model_selection.score_history import ScoreCheckpoint
from ..model_selection.stop_reasons import final_stop_message


BG = "#f4f6f5"
PANEL = "#ffffff"
EDGE = "#dce5e2"
TEXT = "#192e35"
MUTED = "#657779"
MINT = "#147d70"
RANK_TWO = "#9ba9ab"
BLUE = "#3985a0"
FONT_SMALL = 9
FONT_MEDIUM = 11
FONT_LARGE = 19
_ALL_COMBINATIONS = object()
_MIN_IDENTICAL_POINTS = 5


def _cost_tick(value, _position):
    if value < 0:
        return ""
    return f"${value:.3g}" if value else "$0"


def _wrap_label(label, figure, font, size, available_width):
    from matplotlib.text import Text

    measure = Text(fontfamily=font, fontsize=size)
    measure.set_figure(figure)
    lines = []
    while label:
        measure.set_text(label)
        if measure.get_window_extent().width <= available_width:
            lines.append(label)
            break
        low, high = 1, len(label)
        while low < high:
            mid = (low + high + 1) // 2
            measure.set_text(label[:mid])
            if measure.get_window_extent().width <= available_width:
                low = mid
            else:
                high = mid - 1
        split = label.rfind(" ", 0, low + 1)
        end = split if split > 0 else low
        lines.append(label[:end])
        label = label[end:].lstrip()
    return lines


def local_desktop_available(*, cli=False):
    """Check for a native GUI in a Python prompt or a terminal-launched CLI."""
    if current_thread() is not main_thread() or any(os.getenv(key) for key in ("SSH_CONNECTION", "SSH_TTY", "CI")):
        return False
    if cli:
        if not (sys.stdin and sys.stdin.isatty() and sys.stdout and sys.stdout.isatty()):
            return False
    try:
        import matplotlib
        from matplotlib import cbook
        running = cbook._get_running_interactive_framework()
        if running == "headless":
            return False
        backend = matplotlib.get_backend()
        module = (backend.removeprefix("module://") if backend.startswith("module://")
                  else "matplotlib.backends.backend_" + backend.lower())
        framework = importlib.import_module(module).FigureCanvas.required_interactive_framework
        return bool(framework and running in (None, framework))
    except (ImportError, AttributeError, OSError, RuntimeError):
        return False


class LiveParetoPlot:
    """Render on the main thread while selection runs in a worker thread."""

    def __init__(self, *, total_questions: int, warm_total: int | None = None,
                 title: str = "Model selection", output: Path | None = None,
                 total_combinations: int | None = None,
                 algorithm: str | None = None, objective_mode: str = "multi",
                 show_window: bool = True, stop_event: Event | None = None,
                 score_bounds: tuple[float, float] | None = None, offline_replay: bool = False):
        try:
            import matplotlib.pyplot as plt
            from matplotlib.font_manager import fontManager
            from matplotlib.patches import FancyBboxPatch
        except ImportError as exc:
            raise RuntimeError("Live plotting requires matplotlib: python -m pip install matplotlib") from exc

        if total_questions < 1 or (warm_total is not None and warm_total < 1):
            raise ValueError("Question and warm-start counts must be positive")
        if show_window and plt.get_backend().lower() in {"agg", "pdf", "ps", "svg", "cairo", "template"}:
            raise RuntimeError("Live plotting requires an interactive Matplotlib backend")
        if score_bounds is not None:
            low, high = score_bounds
            if not (math.isfinite(low) and math.isfinite(high) and low < high):
                raise ValueError("score_bounds must be finite with upper > lower")
        self._configured_score_bounds = self._score_bounds = score_bounds
        self.scalar = objective_mode == "single"
        self._offline_replay = offline_replay
        self._estimates_full_dataset_score = not self.scalar or warm_total is not None
        self._best = None
        self._score_history = []
        self._ranked = []
        self._first_stop = None
        self.plt = plt
        available_fonts = {f.name for f in fontManager.ttflist}
        # Use the same glyph fallbacks for measuring, drawing and exporting user labels.
        self.font = [name for name in ("Segoe UI", "DejaVu Sans", "Microsoft YaHei",
                                       "PingFang SC", "Noto Sans CJK SC", "WenQuanYi Zen Hei")
                     if name in available_fonts]
        if total_combinations is not None and total_combinations < 1:
            raise ValueError("Combination count must be positive")
        self.total_cells = total_combinations * total_questions if total_combinations is not None else None
        self.total_questions = total_questions
        self.warm_total = warm_total
        self._initial_target = warm_total
        self.output = Path(output) if output else None
        if self.output is not None and not self.output.suffix:
            self.output = self.output.with_suffix(".png")
        self._output_format = self.output.suffix[1:].lower() if self.output is not None else None
        if self.output is not None:
            from matplotlib.backends.backend_agg import FigureCanvasAgg
            if self._output_format not in FigureCanvasAgg.get_supported_filetypes():
                raise ValueError(f"Unsupported plot format: {self._output_format}")
        self.show_window = show_window
        self.stop_event = stop_event if stop_event is not None else Event()
        self._resume = Event()
        self._resume.set()
        self.paused = False
        self._pause_active = False
        self._pending_batch_evaluations = 0
        self._closed = False
        self._closed_canvas = None
        self._saved_results = None
        self._card_regions = []
        self._card_press = None
        self.finished = False
        self.finish_requested = False
        self._warming_up = True
        self._budget_limited_warmup = False
        self._finish_message = ""
        self._recommendations = []
        self._selected_combination = None
        self._chart_labels = []
        self._chart_leaders = []
        self._group_labels = {}
        self._point_groups = {}
        self._active_group = None
        self._back_label = None
        self._chart_hovering = False
        self._legend_offset = 0.0
        self._legend_scroll_limit = 0.0
        self._last_evaluations = 0
        self._last_spent = "—"
        self._last_status = None
        # Keep this setting scoped to this window, including its toolbar.
        with plt.rc_context({"toolbar": "None", "font.family": self.font, "font.size": FONT_SMALL}):
            if show_window:
                self.figure = plt.figure(figsize=(11.8, 7.2), dpi=100, facecolor=BG)
                self.figure.canvas.manager.set_window_title("AgentOpt · Model selection")
            else:
                from matplotlib.backends.backend_agg import FigureCanvasAgg
                from matplotlib.figure import Figure
                self.figure = Figure(figsize=(11.8, 7.2), dpi=100, facecolor=BG)
                FigureCanvasAgg(self.figure)
        self.figure.text(.04, .945, "AgentOpt", color=MINT, fontsize=FONT_LARGE, weight="bold", fontfamily=self.font)
        self._title = title
        self._auto_algorithm = algorithm is None
        self._subtitle = self.figure.text(.04, .899, f"{title} · Algorithm: {algorithm or 'CC-Gittins'}",
                                          color=MUTED, fontsize=FONT_MEDIUM, fontfamily=self.font)
        self.status_text = self.figure.text(.96, .942, "", ha="right", color=MINT, fontsize=FONT_MEDIUM,
                                            fontfamily=self.font, weight="bold")
        self.metric_values = []
        spend_label = "HISTORICAL SPEND" if offline_replay else "EVALUATION SPEND"
        for x, label in ((.04, "EVALUATED CELLS"), (.355, spend_label), (.67, "MEAN SCORE" if self.scalar else "PARETO RECOMMENDATIONS")):
            self.figure.add_artist(FancyBboxPatch((x, .759), .29, .103, transform=self.figure.transFigure,
                boxstyle="round,pad=0.006,rounding_size=0.012", facecolor=PANEL, edgecolor=EDGE, linewidth=.8, zorder=0))
            heading = self.figure.text(x+.018, .832, label, color=MUTED, fontsize=FONT_MEDIUM, fontfamily=self.font)
            self.metric_values.append(self.figure.text(x+.018, .783, "—", color=TEXT, fontsize=FONT_LARGE,
                                                       fontfamily=self.font, weight="bold"))
        if self.scalar:
            self.score_heading = heading  # The score occupies the last metric card.
            self.score_scope = self.figure.text(.94, .790, "", ha="right", color=MUTED,
                                                fontsize=FONT_SMALL, fontfamily=self.font)
        self.evaluation_count = self.figure.text(.312, .790, "", ha="right", color=MUTED,
                                                 fontsize=FONT_SMALL, fontfamily=self.font)
        self.figure.text(.067, .698, "Recommended score history" if self.scalar else "Estimated Pareto frontier", color=TEXT, fontsize=15,
                         fontfamily=self.font, weight="bold")
        self._chart_note = self.figure.text(
            .067, .666, "Mean score of the recommended configuration at each update" if self.scalar
            else "Waiting for the first recommendation",
            color=MUTED, fontsize=FONT_SMALL, fontfamily=self.font)
        self.axis = self.figure.add_axes((.085, .258, .45, .355), facecolor=BG)
        self.recommendation_axis = self.figure.add_axes((.59, .202, .37, .515), facecolor=PANEL)
        self.recommendation_axis.set_axis_off()
        self.detail_text = self.figure.text(.59, .192, "", va="top", color=MUTED,
                                            fontsize=FONT_MEDIUM, fontfamily=self.font)
        footer_y, button_height = .065, .059
        if not self.scalar:
            self.figure.text(.085, footer_y + button_height / 2,
                             "Offline replay · No API calls or uploads\nSpend = historical cost of the tasks sampled"
                             if offline_replay else
                             "Spend = cumulative evaluation cost\nDeployment cost = USD per 1,000 queries",
                             va="center", linespacing=1.25, color=MUTED, fontsize=FONT_MEDIUM,
                             fontfamily=self.font)
        self.progress_axis = self.figure.add_axes((.14, .37, .34, .012), facecolor=EDGE)
        self.progress_axis.set_xlim(0, 1)
        self.progress_axis.set_ylim(0, 1)
        self.progress_axis.set_axis_off()
        self.progress_axis.set_visible(not self.scalar)
        self.progress_axis.barh(.5, 1, height=1, color=EDGE)
        self.progress_fill = self.progress_axis.barh(.5, 0, height=1, color=MINT)[0]
        self.empty_title = self.figure.text(.31, .49, "", color=TEXT, fontsize=FONT_LARGE, ha="center", fontfamily=self.font)
        self.empty_detail = self.figure.text(.31, .435, "", color=MUTED, fontsize=FONT_MEDIUM, ha="center", fontfamily=self.font)
        self.scroll_axis = self.figure.add_axes((.946, .245, .012, .400), zorder=5)
        self.scroll_axis.set(xlim=(0, 1), ylim=(0, 1))
        self.scroll_axis.set_axis_off()
        self.scroll_axis.set_visible(not self.scalar)
        self.scroll_thumb, = self.scroll_axis.plot([.5, .5], [0, 1], color="#d4ddda",
                                                  linewidth=3, solid_capstyle="round")
        self._scroll_drag = None
        self._chart_press = None
        self.finish_button = self._make_button((.704, footer_y, .12, button_height), "Finish",
                                               self.finish_search)
        self.pause_button = self._make_button((.839, footer_y, .12, button_height), "Pause",
                                              self.toggle_pause, primary=True)
        self.buttons = (self.finish_button, self.pause_button)
        self.open_folder_button = self._make_button((.704, footer_y, .12, button_height), "Open folder",
                                                    self._open_results_folder)
        self.open_results_button = self._make_button((.839, footer_y, .12, button_height), "Open results",
                                                     self._open_results, primary=True)
        for button in (self.open_folder_button, self.open_results_button):
            button.set_active(False)
            button.ax.set_visible(False)
        self.figure.canvas.mpl_connect("resize_event", self._layout_chart_labels)
        self.figure.canvas.mpl_connect("scroll_event", self._on_scroll)
        self.figure.canvas.mpl_connect("button_press_event", self._start_drag)
        self.figure.canvas.mpl_connect("motion_notify_event", self._drag)
        self.figure.canvas.mpl_connect("button_release_event", self._end_drag)
        self.figure.canvas.mpl_connect("figure_leave_event", self._update_chart_cursor)
        self.figure.canvas.mpl_connect("close_event", self._on_close)
        self._render_chart()
        self._render_legend()
        self._render_status()
        if show_window:
            manager = self.figure.canvas.manager
            window = getattr(manager, "window", None)
            if hasattr(window, "resizable"):
                window.resizable(False, False)
            elif hasattr(window, "setFixedSize"):
                window.setFixedSize(window.size())
            plt.ion()
            plt.show(block=False)
        self._request_draw()

    def _make_button(self, bounds, label, callback, *, primary=False):
        from matplotlib.patches import FancyBboxPatch
        from matplotlib.widgets import Button

        ax = self.figure.add_axes(bounds)
        width, height = self.figure.get_size_inches() * bounds[2:]
        color = MINT if primary else PANEL
        ax.patch = FancyBboxPatch((.008, .025), .984, .95, transform=ax.transAxes,
                                  boxstyle="round,pad=0,rounding_size=.043",
                                  mutation_aspect=width / height, facecolor=color,
                                  edgecolor=color if primary else EDGE, linewidth=.8)
        for spine in ax.spines.values():
            spine.set_visible(False)
        button = Button(ax, label, color=color, hovercolor="#1b9585" if primary else EDGE)
        button.label.set(position=(.5, .5), ha="center", va="center", fontfamily=self.font,
                         fontsize=FONT_MEDIUM, color=BG if primary else TEXT)
        button.on_clicked(callback)
        return button

    def _scroll_to(self, offset):
        self._legend_offset = max(0.0, min(offset, self._legend_scroll_limit))
        self._render_legend()
        self._request_draw()

    def _start_drag(self, event):
        if event.button != 1:
            return
        if event.inaxes is self.axis and self._recommendations:
            self._chart_press = (event.x, event.y, self._chart_combination_at(event))
            self._update_chart_cursor(event)
        elif event.inaxes is self.recommendation_axis:
            self._card_press = self._card_at(event)
        elif event.inaxes is self.scroll_axis and self._legend_scroll_limit > 0:
            _, y = self.scroll_axis.transAxes.inverted().transform((event.x, event.y))
            low, high = self.scroll_thumb.get_ydata()
            self._scroll_drag = y - (low+high)/2 if low <= y <= high else 0
            self._drag(event)

    def _drag(self, event):
        if self._scroll_drag is not None and self._legend_scroll_limit > 0:
            _, y = self.scroll_axis.transAxes.inverted().transform((event.x, event.y))
            low, high = self.scroll_thumb.get_ydata()
            thumb_height = high - low
            fraction = (1 - thumb_height / 2 - y + self._scroll_drag) / (1 - thumb_height)
            self._scroll_to(fraction * self._legend_scroll_limit)
        else:
            self._update_chart_cursor(event)

    def _end_drag(self, event):
        if event.button == 1:
            press, card = self._chart_press, self._card_press
            self._chart_press = self._scroll_drag = self._card_press = None
            if card is not None and card == self._card_at(event):
                if card is _ALL_COMBINATIONS:
                    self._active_group = None
                    self._selected_combination = None
                    self._legend_offset = 0
                else:
                    self._selected_combination = card
                self._render_chart()
                self._render_legend()
                self._request_draw()
            if press is not None and event.inaxes is self.axis:
                x, y, name = press
                if name is not None and (event.x-x)**2 + (event.y-y)**2 < 16 and name == self._chart_combination_at(event):
                    self._select_chart_combination(event)
            self._update_chart_cursor(event)

    def _update_chart_cursor(self, event):
        from matplotlib.backend_tools import Cursors

        hovering = (event.name != "figure_leave_event"
                    and (self._chart_combination_at(event) is not None or self._card_at(event) is not None))
        if hovering != self._chart_hovering:
            self.figure.canvas.set_cursor(Cursors.HAND if hovering else Cursors.POINTER)
            self._chart_hovering = hovering

    def _card_at(self, event):
        if event.inaxes is self.recommendation_axis:
            if self._back_label is not None and self._back_label.contains(event)[0]:
                return _ALL_COMBINATIONS
            for card, viewport, name in self._card_regions:
                if viewport.contains(event)[0] and card.contains(event)[0]:
                    return name
        return None

    def _chart_combination_at(self, event):
        if event.inaxes is not self.axis:
            return None
        for group, badge in self._group_labels.items():
            if badge.contains(event)[0]:
                return group
        candidates = []
        for point, label, name in self._chart_labels:
            x, y = self.axis.transData.transform(point)
            if not self.axis.bbox.contains(x, y):
                continue
            if label.get_visible() and label.contains(event)[0]:
                return name
            distance = (event.x-x)**2 + (event.y-y)**2
            if distance <= (self.figure.dpi * 8 / 72)**2:
                candidates.append((distance, self._point_groups.get(name, name)))
        if not candidates:
            return None
        shortest = min(distance for distance, _ in candidates)
        tied = [name for distance, name in candidates if abs(distance - shortest) < 1e-6]
        # Repeat clicks on a coincident marker cycle through every combination.
        if self._selected_combination in tied:
            return tied[(tied.index(self._selected_combination) + 1) % len(tied)]
        return tied[0]

    def _select_chart_combination(self, event):
        name = self._chart_combination_at(event)
        if name is not None:
            if isinstance(name, frozenset):
                self._active_group = name
                self._selected_combination = None
                self._legend_offset = 0
            else:
                self._selected_combination = name
                if self._active_group and name not in self._active_group:
                    self._active_group = None
            self._render_chart()
            self._render_legend(reveal_selection=True)
            self._request_draw()

    def _on_scroll(self, event):
        if self._legend_scroll_limit and event.inaxes in (self.recommendation_axis, self.scroll_axis):
            step = 1 if event.button == "down" else -1
            self._scroll_to(self._legend_offset + .09 * step)

    def _frontier_point(self, rec):
        """Display conservative estimates in the chart's units and the scorer's domain."""
        score = rec.conservative_accuracy
        if self._score_bounds is not None:
            low, high = self._score_bounds
            score = min(high, max(low, score))
        return rec.conservative_cost_usd * (1 if self._offline_replay else 1000), score

    def _place_groups(self, scale, occupied):
        """Group coincident displayed points, independently of the zoom level."""
        for badge in self._group_labels.values():
            badge.remove()
        self._group_labels.clear()
        self._point_groups.clear()
        by_coordinate = {}
        for rec in self._recommendations:
            key = self._frontier_point(rec)
            by_coordinate.setdefault(key, []).append(rec.model_name)
        for (cost, score), names in by_coordinate.items():
            if len(names) < _MIN_IDENTICAL_POINTS:
                continue
            group = frozenset(names)
            self._point_groups.update((name, group) for name in group)
            label = self.axis.annotate(f"{len(group)} combinations", (cost, score),
                xytext=(0, 12), textcoords="offset points", ha="center", va="bottom",
                fontsize=10, fontfamily=self.font, color=MUTED, zorder=6)
            bounds = self.axis.bbox
            # Search outwards above and below the marker. A fixed last-resort
            # position can overlap a different label and route clicks to its group.
            height = label.get_window_extent().height / scale
            step = height + 8
            offsets = (dy for row in range(1 + int(bounds.height / (scale * step)))
                       for dy in (12 + row * step, -12 - height - row * step))
            for dy in offsets:
                label.set_position((0, dy))
                box = label.get_window_extent().padded(3 * scale)
                dx = max(0, bounds.x0 + scale - box.x0) - max(0, box.x1 - bounds.x1 + scale)
                label.set_position((dx / scale, dy))
                box = label.get_window_extent().padded(3 * scale)
                if bounds.contains(*box.min) and bounds.contains(*box.max) and not box.count_overlaps(occupied):
                    break
            else:
                # Keep the marker and its sidebar cards accessible on small canvases.
                label.remove()
                continue
            self._group_labels[group] = label
            occupied.append(box)
        groups = set(self._point_groups.values())
        if self._active_group and self._active_group not in groups:
            old = self._active_group
            group = max(groups, key=lambda g: len(g & old), default=None)
            self._active_group = group if group and len(group & old) > len(old)/2 else None
            self._legend_offset = 0
        if self._active_group in self._group_labels:
            self._group_labels[self._active_group].set_color(MINT)

    def _place_tied_numbers(self, points, occupied, scale):
        """Keep a short row of individually selectable numbers beside an exact tie."""
        from matplotlib.transforms import Bbox

        runs = {}
        for i, point in enumerate(points):
            runs.setdefault(tuple(point), []).append(i)
        bounds = self.axis.bbox
        placed = set()
        for (px, py), indices in runs.items():
            if not (2 <= len(indices) < _MIN_IDENTICAL_POINTS and bounds.contains(px, py)):
                continue
            artists = [self._chart_labels[i][1] for i in indices]
            for artist in artists:
                artist.set_visible(True)
            sizes = [artist.get_window_extent().size for artist in artists]
            gap = 6 * scale
            width = sum(w for w, _ in sizes) + gap * (len(indices) - 1)
            height = max(h for _, h in sizes)
            left = max(bounds.x0 + 3*scale, min(px - width/2, bounds.x1 - width - 3*scale))
            for bottom in (py + 10*scale, py - height - 10*scale):
                box = Bbox.from_bounds(left, bottom, width, height).padded(2*scale)
                if not (bounds.contains(*box.min) and bounds.contains(*box.max)) or box.count_overlaps(occupied):
                    continue
                x = left
                for i, artist, (w, _) in zip(indices, artists, sizes):
                    artist.set_position(((x-px)/scale, (bottom-py)/scale))
                    self._chart_leaders[i].set_visible(False)
                    x += w + gap
                # Connect the marker to the nearest edge of the row, outside the digits.
                leader = self._chart_leaders[indices[0]]
                edge_y = bottom if bottom > py else bottom + height
                leader.set_position(((left + width/2 - px)/scale, (edge_y - py)/scale))
                leader.set_visible(True)
                occupied.append(box)
                placed.update(indices)
                break
        return placed

    def _layout_chart_labels(self, _event=None, *, prioritize_selected=False):
        """Keep numbers near their own markers, with room to click each target."""
        from matplotlib.path import Path
        from matplotlib.transforms import Bbox

        labels = self._chart_labels
        if not labels:
            return
        bbox = self.axis.bbox
        scale = self.figure.dpi / 72
        points = [self.axis.transData.transform(point) for point, _, _ in labels]
        frontier = Path(points)
        occupied = [Bbox.from_bounds(x-6*scale, y-6*scale, 12*scale, 12*scale)
                    for x, y in set(map(tuple, points))]
        self._place_groups(scale, occupied)
        tied_numbers = self._place_tied_numbers(points, occupied, scale)
        if _event is not None:
            self._render_legend()
        order = range(len(labels))
        if prioritize_selected:
            order = sorted(order, key=lambda i: labels[i][2] != self._selected_combination)
        for i in order:
            if i in tied_numbers:
                continue
            _, artist, name = labels[i]
            leader = self._chart_leaders[i]
            px, py = points[i]
            artist.set_visible(False)
            leader.set_visible(False)
            if name in self._point_groups and name != self._selected_combination:
                continue
            if not bbox.contains(px, py):
                continue
            width = 8 * len(artist.get_text()) + 2
            height = FONT_MEDIUM + 3
            # Use screen distances: costs and scores have different axis scales.
            neighbors = [(x-px, y-py) for j, (x, y) in enumerate(points) if j != i
                         and (x-px)**2 + (y-py)**2 < (24*scale)**2]
            distinct = [(dx, dy) for dx, dy in neighbors if dx or dy]
            nearest = min(distinct, key=lambda v: v[0]**2 + v[1]**2, default=None)
            for gap in ((7, 15, 26, 42) if nearest else (8, 26, 42)):
                positions = ((gap, gap), (-gap-width, gap), (gap, -gap-height),
                             (-gap-width, -gap-height), (-width/2, gap), (-width/2, -gap-height),
                             (gap, -height/2), (-gap-width, -height/2))
                if nearest:
                    nx, ny = nearest
                    # Put horizontal pairs above the markers, fanning left/right.
                    # For steep pairs use the right side, fanning down/up.
                    if abs(nx) >= abs(ny):
                        preferred = (-width-2 if nx > 0 else 2, gap)
                    else:
                        preferred = (gap, -height-2 if ny > 0 else 2)
                    def placement_key(offset):
                        cx = (offset[0] + width/2) * scale
                        cy = (offset[1] + height/2) * scale
                        own_distance = cx*cx + cy*cy
                        misleading = any((cx-x)**2 + (cy-y)**2 < own_distance for x, y in distinct)
                        text_box = Bbox.from_bounds(px+offset[0]*scale, py+offset[1]*scale,
                                                    width*scale, height*scale)
                        on_line = frontier.intersects_bbox(text_box.padded(2*scale), filled=False)
                        return misleading, on_line, (offset[0]-preferred[0])**2 + (offset[1]-preferred[1])**2
                    positions = sorted((preferred, *positions), key=placement_key)
                for dx, dy in positions:
                    box = Bbox.from_bounds(px+dx*scale, py+dy*scale, width*scale, height*scale)
                    if not (bbox.contains(*box.min) and bbox.contains(*box.max)) or box.count_overlaps(occupied):
                        continue
                    artist.set_position((dx, dy))
                    artist.set_visible(True)
                    leader.set_position((dx + width/2, dy + height/2))
                    leader.set_visible(bool(neighbors) or (dx, dy) != (8, 8))
                    occupied.append(box.padded(scale))
                    break
                if artist.get_visible():
                    break
        if not prioritize_selected and any(name == self._selected_combination and not artist.get_visible()
                                           for _, artist, name in labels):
            self._layout_chart_labels(prioritize_selected=True)

    def _render_status(self):
        phase = ("Finished" if self.finished else "Finishing…" if self.finish_requested
                 else "Paused" if self._pause_active else "Pausing…" if self.paused
                 else "Initial sampling" if self._warming_up else "Searching")
        status = (phase, self.total_cells, self._last_evaluations, self._last_spent, len(self._recommendations), self._finish_message, self._saved_results, self._pending_batch_evaluations)
        if self.scalar:
            status += (self._score_label(),)
        if status == self._last_status:
            return
        self._last_status = status
        self.status_text.set_text(phase)
        self.status_text.set_color("#9b6a20" if self.paused and not self.finished else MINT)
        coverage = f"{100 * self._last_evaluations / self.total_cells:.2f}%" if self.total_cells else "—"
        count = f"{self._last_evaluations:,} / {self.total_cells:,}" if self.total_cells else f"{self._last_evaluations:,} completed"
        self.evaluation_count.set_text(count)
        for artist, value in zip(self.metric_values, (coverage, self._last_spent, self._score_label() if self.scalar else str(len(self._recommendations)))):
            artist.set_text(value)
        detail = "Recommendations update after each completed evaluation batch."
        if self.finished:
            detail = self._finish_message
        elif self.finish_requested:
            detail = "Finishing scheduled evaluations. Results will be saved when they complete."
        elif self._pause_active:
            detail = "Search paused. Continue resumes from this point."
        elif self.paused:
            detail = "Pause requested. Waiting for the current evaluation batch to complete."
        elif self._warming_up:
            detail = ("Warm-up concurrency adjusts to the remaining budget."
                      if self._budget_limited_warmup else
                      "Waiting for the first recommendation.")
        if self._pending_batch_evaluations:
            detail += f" Interrupted batch: {self._pending_batch_evaluations} evaluations pending."
        lines = wrap(detail, width=54)
        if self._saved_results is not None:
            filename = self._saved_results.name
            if len(filename) > 46:
                filename = filename[:24] + "…" + filename[-20:]
            lines.append(f"Saved: {filename}")
        self.detail_text.set_text("\n".join(lines))
        disabled = self.finished or self.finish_requested
        for button in self.buttons:
            button.ax.set_visible(self._saved_results is None)
            button.set_active(not disabled)
            button.ax.set_facecolor(EDGE if disabled else button.color)
            button.ax.patch.set_edgecolor(EDGE if disabled or button is self.finish_button else button.color)
            button.label.set_color(MUTED if disabled else TEXT if button is self.finish_button else BG)
        self.pause_button.label.set_text("Pause" if disabled else "Continue" if self.paused else "Pause")
        self.finish_button.label.set_text("Finished" if self.finished else "Finishing…" if self.finish_requested else "Finish")

    def _render_chart(self):
        from matplotlib.patches import Rectangle
        from matplotlib.ticker import FuncFormatter, MaxNLocator

        ax = self.axis
        has_points = bool(self._score_history) if self.scalar else bool(self._recommendations)
        ax.set_visible(has_points)
        self.empty_title.set_visible(not has_points)
        self.empty_detail.set_visible(not has_points)
        self.progress_axis.set_visible(not has_points and self._warming_up and not self.finished and self._initial_target is not None)
        self._chart_labels.clear()
        self._chart_leaders.clear()
        self._group_labels.clear()
        self._point_groups.clear()
        if not has_points:
            self._active_group = None
            heading = "No recommendation available" if self.finished else (
                "Collecting initial samples…" if self._warming_up else "Evaluating combinations")
            self.empty_title.set_text(heading)
            progress = f"{self._last_evaluations:,} completed"
            if self._warming_up and not self.finished and self._initial_target:
                fraction = min(1, self._last_evaluations / self._initial_target)
                self.progress_fill.set_width(fraction)
                progress = f"{self._last_evaluations:,} / {self._initial_target:,} evaluations   ·   {fraction:.0%}"
            self.empty_detail.set_text(progress)
            return
        if self.scalar:
            ax.clear()
            ax.set_facecolor(BG)
            ax.spines[["top", "right", "left"]].set_visible(False)
            ax.spines["bottom"].set_color(EDGE)
            ax.tick_params(length=0, colors=MUTED, labelsize=FONT_SMALL, pad=6)
            ax.yaxis.grid(True, color=EDGE, linewidth=.8)
            ax.set_axisbelow(True)
            ylabel = "Estimated mean score" if self._estimates_full_dataset_score else "Mean score on tested questions"
            ax.set_ylabel(ylabel, color=TEXT, fontfamily=self.font, labelpad=8)
            ax.set_xlabel("Entries evaluated (%)", color=TEXT, fontfamily=self.font, labelpad=9)
            coverage = 100 * self._last_evaluations / self.total_cells if self.total_cells else 0
            start = (100 * self._score_history[0].evaluations / self.total_cells
                     if self._score_history and self.total_cells else 0)
            stop_x = (100 * self._first_stop / self.total_cells
                      if self._first_stop is not None and self.total_cells else None)
            if stop_x is not None:
                start = min(start, stop_x)
            span = coverage - start
            ax.set_xlim(start, coverage if coverage > start else start + 1)
            ticks = [start]
            if span > 0:
                ticks.extend(x for x in MaxNLocator(nbins=4).tick_values(start, coverage)
                             if start + span * .15 < x < coverage - span * .15)
                ticks.append(coverage)
            ax.set_xticks(ticks)
            ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.4g}%"))
            if self._score_history and self.total_cells:
                xs = [100 * point.evaluations / self.total_cells for point in self._score_history]
                ys = [point.first.mean for point in self._score_history]
                estimated = self._estimates_full_dataset_score
                for rank, color, width, marker_size in (("first", MINT, 1.45 if estimated else 2, 5),
                                                        ("second", RANK_TWO, 1.15 if estimated else 1.6, 4)):
                    scores = [getattr(point, rank) for point in self._score_history]
                    if not any(scores):
                        continue
                    first = rank == "first"
                    line, = ax.plot(xs, [s.mean if s else float("nan") for s in scores],
                                    color=color, linewidth=width, marker="" if estimated else ".",
                                    markersize=marker_size, label="Rank 1" if first else "Rank 2",
                                    zorder=3 if first else 2)
                    if estimated and not first:
                        # A score with no adjacent runner-up cannot form a line segment.
                        isolated = [i for i, score in enumerate(scores) if score is not None
                                    and (i == 0 or scores[i - 1] is None)
                                    and (i + 1 == len(scores) or scores[i + 1] is None)]
                        if isolated:
                            line.set(marker="_", markevery=isolated, clip_on=False)
                    if any(s and s.sd is not None for s in scores):
                        lows = [s.lower if s and s.sd is not None else float("nan") for s in scores]
                        highs = [s.upper if s and s.sd is not None else float("nan") for s in scores]
                        ax.fill_between(xs, lows, highs, color=color, alpha=.17 if first else .24, linewidth=0)
                if any(p.second for p in self._score_history):
                    ax.legend(loc="best", fontsize=FONT_SMALL, frameon=False)
                if stop_x is not None:
                    ax.axvline(stop_x, color=MUTED, linestyle="--", linewidth=1)
                    ax.annotate("Suggested stop", (stop_x, 1), xycoords=ax.get_xaxis_transform(),
                                xytext=(0, 4), textcoords="offset points", va="bottom", ha="center",
                                fontsize=FONT_SMALL, color=TEXT)
                last = (xs[-1], ys[-1])
                fully_tested = estimated and self._score_history[-1].first.samples == self.total_questions
                ax.plot(*last, marker="D" if fully_tested else "o", color=MINT,
                        markerfacecolor=PANEL if fully_tested else MINT,
                        markeredgecolor=MINT if estimated else PANEL, markersize=5 if estimated else 7,
                        clip_on=False, zorder=4)
                ax.margins(y=.15)
                if fully_tested:
                    ax.annotate(f"{self.total_questions:,}/{self.total_questions:,} tested", last,
                                xytext=(-6, 8), textcoords="offset points", ha="right",
                                color=TEXT, fontfamily=self.font, fontsize=FONT_SMALL)
            else:
                ax.set_yticks([])
                if self._score_history:
                    ax.text(.5, .5, "Total configuration count needed to show coverage", transform=ax.transAxes,
                            ha="center", color=MUTED, fontfamily=self.font, fontsize=FONT_SMALL)
            return
        ax.clear()
        costs, scores = zip(*(self._frontier_point(rec) for rec in self._recommendations))
        ax.plot(costs, scores, color=MINT, linewidth=2, zorder=2)
        ax.scatter(costs, scores, color=BLUE, edgecolor=BG, linewidth=1.5, s=70, zorder=3, clip_on=False)
        if self._score_bounds is None:
            ax.set_ylim(min(-.03, min(scores)-.08), max(1.03, max(scores)+.08))
        else:
            low, high = self._score_bounds
            pad = (high - low) * .05
            ax.set_ylim(low-pad, high+pad)
            ticks = MaxNLocator(5).tick_values(low, high)
            ax.set_yticks([tick for tick in ticks if low <= tick <= high])
        conservative = self._estimates_full_dataset_score and any(
            rec.observed_samples < self.total_questions for rec in self._recommendations)
        basis = "Conservative estimates" if conservative else "Based on tested questions"
        note = f"{basis} · Click a point or number to inspect"
        if any(score != rec.conservative_accuracy for score, rec in zip(scores, self._recommendations)):
            low, high = self._score_bounds
            note = f"{basis} · Quality limited to [{low:g}, {high:g}]"
        self._chart_note.set_text(note)
        ax.margins(x=.14)
        left, right = ax.get_xlim()
        if min(costs) == max(costs):
            # A single price level needs no invented range of price labels.
            price = costs[0]
            pad = max(price * .15, right - price)
            if min(scores) == max(scores):
                # Leave marker and label room at the left; keep the score on its natural scale.
                ax.set_xlim(price - .2 * pad, price + 1.8 * pad)
            else:
                ax.set_xlim(price - pad, price + pad)
            ax.set_xticks([price])
        else:
            ax.set_xlim(max(0.0, left), right)
            ax.xaxis.set_major_locator(MaxNLocator(5))
        for number, (cost, score, recommendation) in enumerate(zip(costs, scores, self._recommendations), 1):
            selected = recommendation.model_name == self._selected_combination
            if selected:
                ax.scatter([cost], [score], facecolor=BLUE, edgecolor=MINT, linewidth=2,
                           s=115, zorder=4, clip_on=False)
            label = ax.annotate(str(number), (cost, score),
                                xytext=(0, 0), textcoords="offset points", ha="left", va="bottom",
                                fontsize=FONT_MEDIUM, color=MINT if selected else TEXT,
                                weight="bold" if selected else "normal", fontfamily=self.font,
                                annotation_clip=True)
            self._chart_labels.append(((cost, score), label, recommendation.model_name))
            self._chart_leaders.append(ax.annotate("", (cost, score), xytext=(0, 0),
                textcoords="offset points", zorder=2.5,
                arrowprops=dict(arrowstyle="-", color=MUTED, linewidth=.7, shrinkA=5, shrinkB=5)))
        ax.grid(color=EDGE, linewidth=.6, alpha=.7)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("bottom", "left"):
            ax.spines[side].set_color(EDGE)
        ax.tick_params(colors=MUTED, labelsize=FONT_MEDIUM, length=0, pad=8)
        ax.xaxis.set_major_formatter(FuncFormatter(_cost_tick))
        unit = "task" if self._offline_replay else "1,000 queries"
        ax.set_xlabel(f"Estimated deployment cost · USD / {unit}", color=MUTED, fontsize=FONT_MEDIUM, labelpad=13, fontfamily=self.font)
        ax.set_ylabel("Estimated quality",
                      color=MUTED, fontsize=FONT_MEDIUM, labelpad=12, fontfamily=self.font)
        for label in ax.get_xticklabels() + ax.get_yticklabels():
            label.set_fontfamily(self.font)
        for axis in (ax.xaxis, ax.yaxis):
            axis.get_offset_text().set(fontfamily=self.font, fontsize=FONT_MEDIUM, color=MUTED)

        # Tick setup above resolves the lazy autoscale limits before we use transData.
        ax.get_xlim()
        self._layout_chart_labels()

    def _score_label(self):
        return f"{self._score_history[-1].first.mean:.4f}" if self._best and self._score_history else "—"

    def _render_legend(self, *, reveal_selection=False):
        from matplotlib.patches import FancyBboxPatch, Rectangle

        ax = self.recommendation_axis
        self._card_regions.clear()
        self._back_label = None
        ax.clear()
        ax.set(xlim=(0, 1), ylim=(0, 1))
        ax.set_axis_off()
        # Leave room below the fourth two-line pair, including its selection outline.
        panel_bottom = .035 if self.scalar else .004
        ax.add_patch(FancyBboxPatch((.002, panel_bottom), .996, .998 - panel_bottom, transform=ax.transAxes,
            boxstyle="round,pad=0,rounding_size=0.025", facecolor=PANEL, edgecolor=EDGE))
        heading = f"{len(self._active_group)} combinations" if self._active_group else "Recommended combinations"
        ax.text(.055, .913, heading, color=TEXT, fontsize=15,
                va="center", weight="bold", fontfamily=self.font, transform=ax.transAxes)
        if self._active_group:
            self._back_label = ax.text(.948, .913, "Show all", ha="right", va="center",
                fontsize=FONT_MEDIUM, color=MINT, fontfamily=self.font, transform=ax.transAxes)
        items = [row for row, score in self._ranked] if self.scalar else self._recommendations
        self.scroll_axis.set_visible(bool(items))
        if not items:
            self._legend_scroll_limit = self._legend_offset = 0.0
            self.scroll_thumb.set_ydata([0, 1])
            if self.finished:
                lines = ("No recommendations available", "This run ended before producing", "a recommended combination.")
            elif self._warming_up:
                lines = ("Waiting for initial samples", "Recommended model combinations", "will appear here.")
            else:
                lines = ("Evaluating model combinations", "Recommendations will appear", "when enough results are available.")
            for y, line, color in zip((.56, .51, .46), lines, (MINT, MUTED, MUTED)):
                ax.text(.5, y, line, ha="center", va="center", color=color,
                        fontsize=FONT_MEDIUM, fontfamily=self.font, transform=ax.transAxes)
            return
        text_left = .135
        role_font_size = 10
        available_width = (.95 - text_left) * ax.bbox.width

        cards = []
        for rank, recommendation in enumerate(items, 1):
            if self._active_group and recommendation.model_name not in self._active_group:
                continue
            role_lines = []
            labels = display_combo(recommendation) or {"model": recommendation.model_name}
            metadata = []
            # Keep role names in multi-role workflows. Expose the identity of a
            # single versioned pair in both SDK and offline replay cards.
            if set(labels) == {"pair"} and getattr(recommendation, "harnesses", None):
                version = (getattr(recommendation, "harness_versions", None) or {}).get("pair")
                profile = (getattr(recommendation, "harness_config_ids", None) or {}).get("pair")
                if version:
                    metadata.append(f"Harness Version: {version}")
                if profile:
                    metadata.append(f"Config ID: {profile}")
                if self._offline_replay or metadata:
                    labels = {"model": recommendation.combo["pair"], "harness": recommendation.harnesses["pair"]}
            lines = [f"{role.replace('_', ' ').title()}: {model}" for role, model in labels.items()]
            # Fit four common profiles without scrolling. For longer identities
            # break at field boundaries before wrapping individual values.
            for fields in (lines, metadata):
                if not fields:
                    continue
                if metadata and len(fields) > 1:
                    joined = _wrap_label("  ·  ".join(fields), self.figure, self.font, role_font_size, available_width)
                    if len(joined) == 1:
                        role_lines.extend(joined)
                        continue
                for line in fields:
                    role_lines.extend(_wrap_label(line, self.figure, self.font, role_font_size, available_width))
            if self.scalar and self._estimates_full_dataset_score:
                score = self._ranked[rank-1][1]
                if score.sd is not None:
                    role_lines.append(f"Posterior mean {score.mean:.4f}  ·  Posterior std {score.sd:.4f}")
                else:
                    label = "Estimated mean" if score.samples < self.total_questions else "Mean score"
                    role_lines.append(f"{label} {score.mean:.4f}")
            cards.append((rank, recommendation, role_lines, .098 + .048 * len(role_lines)))

        if not self.scalar:
            ax.text(.055, .843, "Ordered by deployment cost", va="center", fontsize=FONT_SMALL,
                    color=MUTED, fontfamily=self.font, transform=ax.transAxes)
        viewport_top, viewport_bottom = (.86, .084) if self.scalar else (.80, .024)
        viewport_height = viewport_top - viewport_bottom
        content_height = sum(height for _, _, _, height in cards)
        self._legend_scroll_limit = max(0.0, content_height - viewport_height)
        self._legend_offset = min(self._legend_offset, self._legend_scroll_limit)
        if reveal_selection:
            start = 0.0
            for _, recommendation, _, height in cards:
                if recommendation.model_name == self._selected_combination:
                    minimum = min(start, start + height - viewport_height)
                    self._legend_offset = min(self._legend_scroll_limit,
                                              max(minimum, min(start, self._legend_offset)))
                    break
                start += height
        viewport = Rectangle((.025, viewport_bottom), .947, viewport_height, transform=ax.transAxes)
        # The selected outline extends past the card box by half its stroke.
        outline_viewport = Rectangle((.025, viewport_bottom-.004), .947, viewport_height+.008,
                                     transform=ax.transAxes)

        top = viewport_top + self._legend_offset
        for index, recommendation, role_lines, height in cards:
            bottom = top - height
            if top <= viewport_bottom:
                break
            if bottom < viewport_top:
                selected = recommendation.model_name == self._selected_combination
                face, edge = ("#e4f3ed", MINT) if selected else ("#f3f7f5", EDGE)
                number, detail_color = BLUE, MINT
                if self.scalar and index == 2:
                    face, edge = "#f3f4f4", RANK_TWO
                    number = detail_color = "#566365"
                card = FancyBboxPatch((.035, bottom), .93, height-.012,
                    boxstyle="round,pad=0,rounding_size=.018",
                    facecolor=face, edgecolor=edge, linewidth=1.3 if selected else .7)
                ax.add_patch(card)
                if not self.scalar:
                    self._card_regions.append((card, viewport, recommendation.model_name))
                first_text = len(ax.texts)
                rank_y = (bottom + top - .012) / 2
                ax.text(.087, rank_y, str(index), ha="center", va="center",
                        color=number, weight="bold", fontsize=12, fontfamily=self.font)
                for line_index, line in enumerate(role_lines):
                    ax.text(text_left, top-.039-.048*line_index, line, va="top", color=TEXT,
                            fontsize=role_font_size, fontfamily=self.font)
                if self.scalar:
                    score = self._ranked[index-1][1]
                    tested = f"{score.samples}/{self.total_questions} tested"
                    if not self._estimates_full_dataset_score:
                        detail = f"Mean score {score.mean:.4f} · {tested}"
                    elif score.sd is None:
                        observed = len(recommendation.datapoint_results)
                        detail = f"Observed mean {recommendation.accuracy:.4f}  ·  {observed}/{self.total_questions} tested"
                    else:
                        detail = tested
                else:
                    cost, score = self._frontier_point(recommendation)
                    price = f"${cost:.3g}" if cost < .001 else f"${cost:.3f}"
                    conservative = self._estimates_full_dataset_score and recommendation.observed_samples < self.total_questions
                    label = "Estimated quality" if conservative else "Mean quality"
                    unit = "task" if self._offline_replay else "1k"
                    detail = f"{label} {score:.3f}  ·  {price} / {unit}  ·  {recommendation.observed_samples}/{self.total_questions} tested"
                ax.text(.135, bottom+.026, detail,
                        color=detail_color, fontsize=10, fontfamily=self.font)
                for artist in (card, *ax.texts[first_text:]):
                    artist.set_clip_on(True)
                    artist.set_clip_path(outline_viewport if selected and artist is card else viewport)
            top = bottom

        self._set_scroll_thumb(viewport_height, content_height)

    def _set_scroll_thumb(self, viewport_height, content_height):
        if self._legend_scroll_limit:
            thumb_height = max(.08, viewport_height / content_height)
            thumb_top = 1 - (1 - thumb_height) * self._legend_offset / self._legend_scroll_limit
            self.scroll_thumb.set_ydata([thumb_top-thumb_height, thumb_top])
        else:
            self.scroll_thumb.set_ydata([0, 1])

    def toggle_pause(self, _event):
        if self.finished or self.finish_requested:
            return
        self.paused = not self.paused
        if self.paused:
            self._resume.clear()
        else:
            self._pause_active = False
            self._resume.set()
        self._render_status()
        self._request_draw()

    def _request_draw(self):
        if not self._closed:
            self.figure.canvas.draw_idle()

    def _on_close(self, _event):
        if self._closed:
            return
        self._closed = True
        # Tk has already begun destroying the window. Use an off-screen canvas
        # for final snapshots/exports so no new Tk after_idle callback is queued.
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        self._closed_canvas = _event.canvas
        FigureCanvasAgg(self.figure)
        self.finish_search(None)

    def _release_closed_window(self):
        """Release Tk-owned image/variable objects on the UI thread, not by GC
        during a later selection worker's allocation or explicit collection.
        """
        canvas = self._closed_canvas
        if canvas is None:
            return
        if current_thread() is not main_thread():
            raise RuntimeError("Window resources must be released on the main thread")
        if hasattr(canvas, "_tkphoto"):
            canvas._tkphoto = None
            manager = canvas.manager
            if manager is not None and hasattr(manager, "_window_dpi"):
                manager._window_dpi = None
        self._closed_canvas = None

    def finish_search(self, _event):
        if self.finished or self.finish_requested:
            return
        self.finish_requested = True
        self.paused = False
        self._resume.set()
        self.stop_event.set()
        self._render_status()
        self._request_draw()

    def update(self, snapshot):
        was_warming_up = self._warming_up
        self._warming_up = snapshot.stop_reason == "warming_up"
        self._pending_batch_evaluations = getattr(snapshot, "pending_batch_evaluations", 0)
        self._last_evaluations = snapshot.total_evaluations
        spend = snapshot.selection_cost
        if spend is None:
            self._last_spent = "Unavailable"
        elif spend == 0:
            self._last_spent = "$0"
        elif 0 < spend < .0001:
            self._last_spent = "<$0.0001"
        else:
            self._last_spent = f"${spend:.4f}"
        self._estimates_full_dataset_score = getattr(snapshot, "estimates_full_dataset_score",
                                                     self._estimates_full_dataset_score)
        matrix = getattr(snapshot, "matrix", None)
        if self.total_cells is None and matrix is not None:
            self.total_cells = len(matrix.configurations) * len(matrix.question_ids)
        if snapshot.is_final:
            self._finish_message = final_stop_message(snapshot, total_cells=self.total_cells)
        if self.scalar:
            if prefix := getattr(snapshot, "_history_prefix", ()):
                self._score_history = list(prefix)
            previous = self._best
            self._best = snapshot.get_best()
            self._ranked = []
            self._first_stop = getattr(snapshot, "_first_stop", None)
            if self._best is None or previous is None or self._best.model_name != previous.model_name:
                self._legend_offset = 0
            if self._best is not None:
                point = ScoreCheckpoint.from_snapshot(snapshot, self._best)
                count = point.first.samples
                estimated = self._estimates_full_dataset_score and count < self.total_questions
                heading = "ESTIMATED MEAN SCORE" if estimated else "MEAN SCORE"
                kind = "estimated mean score over" if estimated else "mean score on"
                self.score_heading.set_text(heading)
                fully_tested = count == self.total_questions
                if estimated or count == self.total_questions:
                    count = self.total_questions
                    scope = f"All {count:,} question{'s' if count != 1 else ''}"
                else:
                    scope = f"{count:,} tested question{'s' if count != 1 else ''}"
                self.score_scope.set_text(scope)
                self._chart_note.set_text(f"Latest recommendation: {kind} {scope.lower()}")
                self._ranked = [(self._best, point.first)]
                if point.second:
                    row = next(r for r in snapshot.results if r.model_name == point.second.model_name)
                    self._ranked.append((row, point.second))
                if point.first.sd is not None:
                    self._chart_note.set_text("Uncertainty bands: benchmark mean ± 1 posterior std")
                if self._score_history and self._score_history[-1].evaluations == point.evaluations:
                    self._score_history[-1] = point
                else:
                    self._score_history.append(point)
            else:
                self.score_heading.set_text("MEAN SCORE")
                self.score_scope.set_text("")
                self._chart_note.set_text("Waiting for the first recommendation")
        recommendations = sorted([] if self.scalar else snapshot.get_recommendations(),
            key=lambda r: (r.conservative_cost_usd, -r.conservative_accuracy, r.model_name))
        if (not snapshot.is_final and self._initial_target and not self.warm_total
                and not (self._score_history if self.scalar else recommendations)):
            self._warming_up = self._last_evaluations < self._initial_target
        redraw_legend = (self.scalar or recommendations != self._recommendations or self.finished != snapshot.is_final
                         or was_warming_up != self._warming_up)
        self._recommendations = recommendations
        if not any(r.model_name == self._selected_combination for r in recommendations):
            self._selected_combination = None
        self.finished = snapshot.is_final
        if self.finished:
            self.paused = False
            self._pause_active = False
        if not self.finished or self.output is None:
            self._render_snapshot(redraw_legend)
            self._request_draw()
            return

        from matplotlib.backends.backend_agg import FigureCanvasAgg

        self.output.parent.mkdir(parents=True, exist_ok=True)
        window_canvas = self.figure.canvas
        window_size = tuple(self.figure.get_size_inches())
        scroll_offset = self._legend_offset
        export_size = (11.8, 7.2)
        try:
            # A closed Tk window can report zero dimensions. Lay out every
            # artist on the export canvas before measuring text or placing labels.
            FigureCanvasAgg(self.figure)
            self.figure.set_size_inches(export_size, forward=False)
            self._render_snapshot(True)
            self._save_plot()
        finally:
            self.figure.set_size_inches(window_size, forward=False)
            self.figure.set_canvas(window_canvas)
            if min(window_size) > 0:
                if window_size != export_size:
                    self._legend_offset = scroll_offset
                    self._render_snapshot(True)
                self._request_draw()

    def _render_snapshot(self, redraw_legend):
        self._render_chart()
        if redraw_legend:
            self._render_legend()
        self._render_status()

    def _save_plot(self):
        options = dict(format=self._output_format, dpi=160, facecolor=BG)
        # Backends such as PGF can write companion files relative to the final name.
        if self._output_format not in {"png", "jpg", "jpeg", "tif", "tiff", "webp", "pdf"}:
            self.figure.savefig(self.output, **options)
            return
        target = self.output.resolve()
        with NamedTemporaryFile(dir=target.parent, suffix=target.suffix, delete=False) as handle:
            temporary = Path(handle.name)
        try:
            self.figure.savefig(temporary, **options)
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)

    def pump_events(self):
        if not self._closed and self.show_window and self.plt.fignum_exists(self.figure.number):
            self.figure.canvas.flush_events()
            # flush_events can deliver close_event and destroy the Tk widgets.
            if self._closed:
                return
            previous = self._last_status
            self._render_status()
            if previous != self._last_status:
                self._request_draw()

    def run(self, selector, *, parallel=True, max_concurrent=None, on_update=None, warm_start_max_concurrent=None,
            _search=None):
        """Run selection in a worker; render snapshots on Matplotlib's main thread.

        Pausing waits at the next selector update, after the scheduled batch.
        Finishing sets the selector's cooperative stop event. Neither action
        cancels or refunds calls that are already scheduled.
        """
        if current_thread() is not main_thread():
            raise RuntimeError("LiveParetoPlot.run must be called on the main thread")
        if self.scalar != (getattr(selector, "objective_mode", "single") == "single"):
            raise ValueError("Window and selector must use the same objective mode")
        if self.output is not None:
            self.output = self.output.resolve()
        checkpoint = getattr(selector, "checkpoint_path", None)
        if self.output is not None and checkpoint is not None:
            from ..model_selection.checkpoint import checkpoint_paths, require_distinct_paths
            require_distinct_paths({"plot output": self.output, **checkpoint_paths(checkpoint)})
        from ..model_selection.gittins import GittinsModelSelector, _integer
        rolling = isinstance(selector, GittinsModelSelector) and hasattr(selector, "warm_size")
        if max_concurrent is None and not rolling:
            max_concurrent = 4
        if warm_start_max_concurrent is None:
            warm_start_max_concurrent = selector.batch_size if rolling else 1
        warm_start_max_concurrent = _integer(warm_start_max_concurrent, "warm_start_max_concurrent")
        self._budget_limited_warmup = (parallel and warm_start_max_concurrent > 1
                                       and getattr(selector, "max_spend", None) is not None)
        self._score_bounds = getattr(selector, "score_bounds", self._configured_score_bounds)
        self.total_questions = len(selector.dataset)
        combinations = len(selector._all_combos())
        self.total_cells = combinations * self.total_questions
        from ..model_selection.bayesian_optimization import BayesianOptimizationModelSelector
        from ..model_selection.matrix_ucb import MatrixUCBModelSelector, _target_observation_count
        from ..model_selection.random_search import RandomSearchModelSelector
        self.warm_total = combinations * selector.warm_size if rolling else None
        self._initial_target = self.warm_total
        if isinstance(selector, RandomSearchModelSelector):
            self._initial_target = selector.unit_size
        elif isinstance(selector, BayesianOptimizationModelSelector):
            self._initial_target = self.total_questions
        elif isinstance(selector, MatrixUCBModelSelector):
            allowance = _target_observation_count(combinations, self.total_questions, selector.observation_budget_fraction)
            self._initial_target = min(max(1, max_concurrent), self.total_questions, allowance)
        self._estimates_full_dataset_score = rolling
        if self._auto_algorithm:
            self._subtitle.set_text(f"{self._title} · Algorithm: {selector.algorithm_label}")
        self._render_chart()
        self._render_legend()
        self._render_status()
        self._request_draw()
        updates = Queue()
        outcome = {}
        initial_progress = deque(maxlen=1)
        ticks = iter(range(1, (self._initial_target or 0) + 1))

        def sample_scored():
            if (count := next(ticks, None)) is not None:
                initial_progress.append(count)

        def receive(snapshot):
            rendered = Event()
            can_pause = not getattr(selector, '_warm_inflight', 0) and not snapshot.is_final
            self._pause_active = self.paused and can_pause
            updates.put((snapshot, rendered))
            while not rendered.wait(0.05) and not self.stop_event.is_set():
                pass
            if can_pause and not self._resume.is_set():
                self._pause_active = True
                while not self._resume.wait(0.05) and not self.stop_event.is_set():
                    pass
                self._pause_active = False

        def search():
            from ..model_selection.base import _initial_sample_observer
            token = _initial_sample_observer.set(sample_scored if self._initial_target and not rolling else None)
            try:
                run = _search or selector.select_best
                options = {}
                if _search is None and hasattr(selector, "_run_window"):
                    options["show_ui"] = False
                if rolling:
                    options["warm_start_max_concurrent"] = warm_start_max_concurrent
                    options["warm_resume" if _search else "_warm_resume"] = self._resume
                from ..workflow_trace import existing_output_directory
                directory = existing_output_directory(self.output.parent) if _search is None and self.output else nullcontext()
                with directory:
                    outcome["results"] = run(parallel=parallel, max_concurrent=max_concurrent,
                                             on_update=receive, stop_event=self.stop_event, **options)
            except BaseException as exc:
                outcome["error"] = exc
            finally:
                _initial_sample_observer.reset(token)

        worker = Thread(target=search, name="agentopt-live-selection")
        worker.start()
        try:
            while worker.is_alive() or not updates.empty():
                try:
                    snapshot, rendered = updates.get(timeout=0.05)
                except Empty:
                    if self._warming_up and initial_progress and initial_progress[-1] > self._last_evaluations:
                        self._last_evaluations = initial_progress[-1]
                        self._render_chart()
                        self._render_status()
                        self._request_draw()
                    self.pump_events()
                    continue
                if on_update is not None and on_update(snapshot) is False and not snapshot.is_final:
                    self.finish_search(None)
                self.update(snapshot)
                self.pump_events()
                rendered.set()
        except BaseException:
            self.stop_event.set()
            self._resume.set()
            worker.join()
            self._release_closed_window()
            raise
        worker.join()
        self._release_closed_window()
        if "error" in outcome:
            raise outcome["error"]
        return outcome["results"]

    def show_saved_results(self, path):
        """Expose the result file after the caller has saved it successfully."""
        if self.show_window and not self.plt.fignum_exists(self.figure.number):
            return
        self._saved_results = Path(path).resolve()
        for button in (self.open_folder_button, self.open_results_button):
            button.set_active(True)
            button.ax.set_visible(True)
        self._render_status()
        self._request_draw()

    def _open_results(self, _event):
        self._open_path(self._saved_results)

    def _open_results_folder(self, _event):
        self._open_path(self._saved_results.parent)

    def _open_path(self, path):
        try:
            if sys.platform == "win32":
                os.startfile(path)
            else:
                subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(path)])
        except OSError:
            self.detail_text.set_text("Could not open the saved results.\nCheck the output path in the terminal.")
            self._request_draw()

    def wait_for_close(self):
        if not self._closed and self.show_window and self.plt.fignum_exists(self.figure.number):
            self.plt.ioff()
            self.plt.show()
        self._release_closed_window()
