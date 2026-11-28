"""Fixed-size desktop view for live model-selection snapshots."""

from __future__ import annotations

import importlib
import os
import subprocess
import sys
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile
from queue import Empty, Queue
from threading import Event, Thread, current_thread, main_thread
from textwrap import wrap


BG = "#f4f6f5"
PANEL = "#ffffff"
EDGE = "#dce5e2"
TEXT = "#192e35"
MUTED = "#596d70"
MINT = "#147d70"
BLUE = "#2a6d86"
FONT_SMALL = 9
FONT_MEDIUM = 11
FONT_LARGE = 19
_ALL_COMBINATIONS = object()
_MIN_IDENTICAL_POINTS = 5


def local_desktop_available(*, cli=False):
    """Check for a native GUI in a Python prompt or a terminal-launched CLI."""
    if current_thread() is not main_thread() or any(os.getenv(key) for key in ("SSH_CONNECTION", "SSH_TTY", "CI")):
        return False
    if cli:
        if not (sys.stdin and sys.stdin.isatty() and sys.stdout and sys.stdout.isatty()):
            return False
    elif not hasattr(sys, "ps1"):
        # Ordinary scripts may inherit a terminal from an unattended parent.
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
                 algorithm: str = "CC-Gittins",
                 show_window: bool = True, stop_event: Event | None = None):
        try:
            import matplotlib.pyplot as plt
            from matplotlib.font_manager import fontManager
            from matplotlib.patches import FancyBboxPatch, Rectangle
        except ImportError as exc:
            raise RuntimeError("Live plotting requires matplotlib: pip install agentopt-py[plot]") from exc

        if total_questions < 1 or (warm_total is not None and warm_total < 1):
            raise ValueError("Question and warm-start counts must be positive")
        if show_window and plt.get_backend().lower() in {"agg", "pdf", "ps", "svg", "cairo", "template"}:
            raise RuntimeError("Live plotting requires an interactive Matplotlib backend")
        self.plt = plt
        installed = {font.name for font in fontManager.ttflist}
        self.font = "Segoe UI" if "Segoe UI" in installed else "DejaVu Sans"
        self._content_fonts = [family for family in ("Segoe UI", "DejaVu Sans", "Microsoft YaHei",
                     "PingFang SC", "Noto Sans CJK SC", "Noto Sans SC", "Segoe UI Emoji")
                     if family in installed]
        if total_combinations is not None and total_combinations < 1:
            raise ValueError("Combination count must be positive")
        self.total_cells = total_combinations * total_questions if total_combinations is not None else None
        self.total_questions = total_questions
        self.warm_total = warm_total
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
        self._stop_reason = ""
        self._recommendations = []
        self._selected_combination = None
        self._chart_labels = []
        self._markers = None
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
        self._keyboard_focus = None
        # Keep this setting scoped to this window, including its toolbar.
        with plt.rc_context({"toolbar": "None", "font.family": self.font, "font.size": FONT_SMALL}):
            self.figure = plt.figure(figsize=(11.8, 7.2), dpi=100, facecolor=BG)
        self.figure.canvas.manager.set_window_title("AgentOpt · Model selection")
        self.figure.text(.04, .945, "AgentOpt", color=MINT, fontsize=FONT_LARGE, weight="bold", fontfamily=self.font)
        self.figure.text(.04, .899, f"{title} · Algorithm: {algorithm}",
                         color=MUTED, fontsize=FONT_MEDIUM, fontfamily=self._content_fonts, parse_math=False)
        self.status_text = self.figure.text(.96, .942, "", ha="right", color=MINT, fontsize=FONT_MEDIUM,
                                            fontfamily=self.font, weight="bold")
        self.metric_values = []
        for x, label in ((.04, "EVALUATED CELLS"), (.355, "EVALUATION SPEND"), (.67, "PARETO RECOMMENDATIONS")):
            self.figure.add_artist(FancyBboxPatch((x, .759), .29, .103, transform=self.figure.transFigure,
                boxstyle="round,pad=0.006,rounding_size=0.012", facecolor=PANEL, edgecolor=EDGE, linewidth=.8, zorder=0))
            self.figure.text(x+.018, .832, label, color=MUTED, fontsize=FONT_MEDIUM, fontfamily=self.font)
            self.metric_values.append(self.figure.text(x+.018, .783, "—", color=TEXT, fontsize=FONT_LARGE,
                                                       fontfamily=self.font, weight="bold"))
        self.evaluation_count = self.figure.text(.312, .790, "", ha="right", color=MUTED,
                                                 fontsize=FONT_SMALL, fontfamily=self.font)
        self.figure.text(.067, .698, "Estimated Pareto frontier", color=TEXT, fontsize=15,
                         fontfamily=self.font, weight="bold")
        self.figure.text(.067, .666, "Conservative estimates · Click a point, or use Tab and arrow keys", color=MUTED,
                         fontsize=FONT_SMALL, fontfamily=self.font)
        self.axis = self.figure.add_axes((.085, .258, .45, .355), facecolor=BG)
        self.recommendation_axis = self.figure.add_axes((.59, .202, .37, .515), facecolor=PANEL)
        self.recommendation_axis.set_axis_off()
        self.detail_text = self.figure.text(.59, .192, "", va="top", color=MUTED,
                                            fontsize=FONT_MEDIUM, fontfamily=self._content_fonts, parse_math=False)
        footer_y, button_height = .065, .059
        self.figure.text(.085, footer_y + button_height / 2,
                         "Spend = cumulative evaluation cost\nDeployment cost = USD per 1,000 queries",
                         va="center", linespacing=1.25, color=MUTED, fontsize=FONT_MEDIUM,
                         fontfamily=self.font)
        self.progress_axis = self.figure.add_axes((.14, .37, .34, .012), facecolor=EDGE)
        self.progress_axis.set_xlim(0, 1)
        self.progress_axis.set_ylim(0, 1)
        self.progress_axis.set_axis_off()
        self.progress_axis.barh(.5, 1, height=1, color=EDGE)
        self.progress_fill = self.progress_axis.barh(.5, 0, height=1, color=MINT)[0]
        self.empty_title = self.figure.text(.31, .49, "", color=TEXT, fontsize=FONT_LARGE, ha="center", fontfamily=self.font)
        self.empty_detail = self.figure.text(.31, .435, "", color=MUTED, fontsize=FONT_MEDIUM, ha="center", fontfamily=self.font)
        self.scroll_axis = self.figure.add_axes((.946, .245, .012, .400), zorder=5)
        self.scroll_axis.set(xlim=(0, 1), ylim=(0, 1))
        self.scroll_axis.set_axis_off()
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
        self._focus_outline = Rectangle((0, 0), 0, 0, transform=self.figure.transFigure,
                                        facecolor="none", edgecolor=MINT, linewidth=2, zorder=20,
                                        visible=False)
        self.figure.add_artist(self._focus_outline)
        self.figure.canvas.mpl_connect("key_press_event", self._on_key_press)
        self.figure.canvas.mpl_connect("resize_event", self._on_resize)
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
        button = Button(ax, label, color=color, hovercolor="#126c61" if primary else EDGE)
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
        for _, label, name in self._chart_labels:
            if label.get_visible() and label.contains(event)[0]:
                return name
        if not self._recommendations:
            return None
        candidates = []
        positions = self.axis.transData.transform(self._markers.get_offsets())
        for (x, y), recommendation in zip(positions, self._recommendations):
            name = recommendation.model_name
            if not self.axis.bbox.contains(x, y):
                continue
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

    def _keyboard_targets(self):
        targets = {"recommendations": self.recommendation_axis} if self._recommendations else {}
        targets.update((name, button.ax) for name, button, _ in self._keyboard_buttons()
                       if button.active and button.ax.get_visible())
        return targets

    def _keyboard_buttons(self):
        return (
            ("pause", self.pause_button, self.toggle_pause),
            ("finish", self.finish_button, self.finish_search),
            ("folder", self.open_folder_button, self._open_results_folder),
            ("results", self.open_results_button, self._open_results),
        )

    def _render_keyboard_focus(self):
        area = self._keyboard_targets().get(self._keyboard_focus)
        if area is not None:
            self._focus_outline.set_bounds(*area.get_position().bounds)
        self._focus_outline.set_visible(area is not None)

    def _on_key_press(self, event):
        key = event.key
        # Tk can send ISO_Left_Tab or a shifted Tab character.
        tk_key = getattr(event.guiEvent, "keysym", "").lower()
        if tk_key in ("tab", "iso_left_tab"):
            backward = tk_key == "iso_left_tab" or getattr(event.guiEvent, "state", 0) & 1
            key = "shift+tab" if backward else "tab"
        if key in ("tab", "shift+tab"):
            targets = list(self._keyboard_targets())
            if not targets:
                return
            direction = -1 if key == "shift+tab" else 1
            if self._keyboard_focus in targets:
                index = targets.index(self._keyboard_focus) + direction
            else:
                index = -1 if direction < 0 else 0
            self._keyboard_focus = targets[index % len(targets)]
        elif self._keyboard_focus == "recommendations":
            if event.key == "escape" and self._active_group:
                self._active_group = None
                self._legend_offset = 0
                self._render_legend()
            elif event.key in ("up", "down", "home", "end") and self._recommendations:
                names = [r.model_name for r in self._recommendations
                         if self._active_group is None or r.model_name in self._active_group]
                if not names:
                    return
                if event.key in ("home", "end"):
                    index = 0 if event.key == "home" else len(names) - 1
                elif self._selected_combination in names:
                    shift = -1 if event.key == "up" else 1
                    index = max(0, min(len(names) - 1, names.index(self._selected_combination) + shift))
                else:
                    index = 0 if event.key == "down" else len(names) - 1
                self._selected_combination = names[index]
                self._render_chart()
                self._render_legend(reveal_selection=True)
            else:
                return
        elif event.key in ("enter", " ", "space") and self._keyboard_focus in self._keyboard_targets():
            for name, _, action in self._keyboard_buttons():
                if name == self._keyboard_focus:
                    action(event)
                    break
        else:
            return
        self._render_keyboard_focus()
        self._request_draw()

    def _on_scroll(self, event):
        if self._legend_scroll_limit and event.inaxes in (self.recommendation_axis, self.scroll_axis):
            step = 1 if event.button == "down" else -1
            self._scroll_to(self._legend_offset + .09 * step)

    def _place_groups(self, scale, occupied):
        """Group exact ties in the original data, independently of display scale."""
        for badge in self._group_labels.values():
            badge.remove()
        self._group_labels.clear()
        self._point_groups.clear()
        by_coordinate = {}
        for rec in self._recommendations:
            key = (rec.conservative_cost_usd, rec.conservative_accuracy)
            by_coordinate.setdefault(key, []).append(rec.model_name)
        for (cost, score), names in by_coordinate.items():
            if len(names) < _MIN_IDENTICAL_POINTS:
                continue
            group = frozenset(names)
            self._point_groups.update((name, group) for name in group)
            label = self.axis.annotate(f"{len(group)} combinations", (cost * 1000, score),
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
                dx = max(0, bounds.x0-box.x0) - max(0, box.x1-bounds.x1)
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

    def _on_resize(self, _event):
        self._layout_chart_labels()
        self._render_legend()
        self._render_status()

    def _layout_chart_labels(self, *, prioritize_selected=False):
        """Keep numbers near their own markers, with room to click each target."""
        from matplotlib.path import Path
        from matplotlib.transforms import Bbox

        labels = self._chart_labels
        if not labels:
            return
        bbox = self.axis.bbox
        scale = self.figure.dpi / 72
        points = [self.axis.transData.transform(point) for point, _, _ in labels]
        marker_positions = self.axis.transData.transform(self._markers.get_offsets())
        frontier = Path(marker_positions)
        occupied = [Bbox.from_bounds(x-6*scale, y-6*scale, 12*scale, 12*scale)
                    for x, y in set(map(tuple, marker_positions))]
        self._place_groups(scale, occupied)
        order = range(len(labels))
        if prioritize_selected:
            order = sorted(order, key=lambda i: labels[i][2] != self._selected_combination)
        for i in order:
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
        detail_width = max(12, min(54, int(self.recommendation_axis.bbox.width * 72 / (self.figure.dpi * FONT_MEDIUM * .55))))
        status = (phase, self.total_cells, self._last_evaluations, self._last_spent, len(self._recommendations), self._stop_reason, self._saved_results, self._pending_batch_evaluations, detail_width)
        if status == self._last_status:
            return
        self._last_status = status
        self.status_text.set_text(phase)
        self.status_text.set_color("#875a19" if self.paused and not self.finished else MINT)
        coverage = f"{100 * self._last_evaluations / self.total_cells:.2f}%" if self.total_cells else "—"
        count = f"{self._last_evaluations:,} / {self.total_cells:,}" if self.total_cells else f"{self._last_evaluations:,} completed"
        self.evaluation_count.set_text(count)
        for artist, value in zip(self.metric_values, (coverage, self._last_spent, str(len(self._recommendations)))):
            artist.set_text(value)
        detail = "Recommendations update after each completed evaluation batch."
        if self.finished:
            detail = {
                "user_stopped": "Stopped by user",
                "direction_eta_numerical_floor": "CC-Gittins reached its stopping criterion. Recommendations are ready.",
            }.get(self._stop_reason, (self._stop_reason or "completed").replace("_", " ").capitalize())
        elif self.finish_requested:
            detail = "Finishing scheduled evaluations. Results will be saved when they complete."
        elif self._pause_active:
            detail = "Search paused. Continue resumes from this point."
        elif self.paused:
            detail = "Pause requested. Waiting for the current evaluation batch to complete."
        elif self._warming_up:
            detail = ("Warm-up concurrency adjusts to the remaining budget."
                      if self._budget_limited_warmup else
                      "Sampling each model combination before estimating the first frontier.")
        if self._pending_batch_evaluations:
            detail += f" Interrupted batch: {self._pending_batch_evaluations} evaluations pending."
        lines = wrap(detail, width=detail_width)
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
        self._render_keyboard_focus()

    def _render_chart(self):
        from matplotlib.ticker import FuncFormatter, MaxNLocator

        ax = self.axis
        has_points = bool(self._recommendations)
        ax.set_visible(has_points)
        self.empty_title.set_visible(not has_points)
        self.empty_detail.set_visible(not has_points)
        self.progress_axis.set_visible(not has_points and self._warming_up and not self.finished and self.warm_total is not None)
        self._chart_labels.clear()
        self._chart_leaders.clear()
        self._group_labels.clear()
        self._point_groups.clear()
        if not has_points:
            self._active_group = None
            heading = "No recommendation available" if self.finished else (
                "Collecting initial samples" if self._warming_up else "Evaluating combinations")
            self.empty_title.set_text(heading)
            progress = f"{self._last_evaluations:,} completed"
            if self._warming_up and not self.finished and self.warm_total:
                fraction = min(1, self._last_evaluations / self.warm_total)
                self.progress_fill.set_width(fraction)
                progress = f"{self._last_evaluations:,} / {self.warm_total:,} evaluations   ·   {fraction:.0%}"
            self.empty_detail.set_text(progress)
            return
        ax.clear()
        costs = [r.conservative_cost_usd * 1000 for r in self._recommendations]
        scores = [r.conservative_accuracy for r in self._recommendations]
        ax.plot(costs, scores, color=MINT, linewidth=2, zorder=2)
        dense = len(costs) > 64
        self._markers = ax.scatter(costs, scores, color=BLUE, edgecolor="none" if dense else BG,
                                   linewidth=1.5, s=14 if dense else 70, zorder=3)
        # A sparse set of ranks leaves the curve readable. All markers remain selectable.
        stride = max(1, (len(costs) + 11) // 12) if dense else 1
        ax.set_ylim(min(-.03, min(scores)-.08), max(1.03, max(scores)+.08))
        ax.margins(x=.14)
        for number, (cost, score, recommendation) in enumerate(zip(costs, scores, self._recommendations), 1):
            selected = recommendation.model_name == self._selected_combination
            if not selected and number != len(costs) and (number - 1) % stride:
                continue
            if selected:
                ax.scatter([cost], [score], facecolor=BLUE, edgecolor=MINT, linewidth=2,
                           s=115, zorder=4)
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
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"${value:.3g}"))
        ax.set_xlabel("Deployment cost · USD / 1,000 queries", color=MUTED, fontsize=FONT_MEDIUM, labelpad=13, fontfamily=self.font)
        ax.set_ylabel("Estimated quality", color=MUTED, fontsize=FONT_MEDIUM, labelpad=12, fontfamily=self.font)
        for label in ax.get_xticklabels() + ax.get_yticklabels():
            label.set_fontfamily(self.font)
        for axis in (ax.xaxis, ax.yaxis):
            axis.get_offset_text().set(fontfamily=self.font, fontsize=FONT_MEDIUM, color=MUTED)

        # Tick setup above resolves the lazy autoscale limits before we use transData.
        ax.get_xlim()
        self._layout_chart_labels()

    def _render_legend(self, *, reveal_selection=False):
        from matplotlib.patches import FancyBboxPatch, Rectangle

        ax = self.recommendation_axis
        self._card_regions.clear()
        self._back_label = None
        ax.clear()
        ax.set(xlim=(0, 1), ylim=(0, 1))
        ax.set_axis_off()
        ax.add_patch(FancyBboxPatch((.002, .035), .996, .963, transform=ax.transAxes,
            boxstyle="round,pad=0,rounding_size=0.025", facecolor=PANEL, edgecolor=EDGE))
        heading = f"{len(self._active_group)} combinations" if self._active_group else "Recommended combinations"
        heading_size = min(15, .04 * ax.bbox.width * 100 / self.figure.dpi)
        ax.text(.055, .913, heading, color=TEXT, fontsize=heading_size,
                va="center", weight="bold", fontfamily=self.font, transform=ax.transAxes)
        if self._active_group:
            self._back_label = ax.text(.948, .913, "Show all", ha="right", va="center",
                fontsize=FONT_MEDIUM, color=MINT, fontfamily=self.font, transform=ax.transAxes)
        if not self._recommendations:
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
        from matplotlib.text import Text

        text_left = .135
        role_font_size = 10
        available_width = (.95 - text_left) * ax.bbox.width
        line_step = max(.048, 1.25 * role_font_size * self.figure.dpi / 72 / max(1, float(ax.bbox.height)))
        measure = Text(fontfamily=self._content_fonts, fontsize=role_font_size, parse_math=False)
        measure.set_figure(self.figure)

        @lru_cache(maxsize=512)
        def role_lines_for(label):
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

        cards = []
        for rank, recommendation in enumerate(self._recommendations, 1):
            if self._active_group and recommendation.model_name not in self._active_group:
                continue
            role_lines = []
            for role, model in recommendation.combo.items():
                role_lines.extend(role_lines_for(f"{role.replace('_', ' ').title()}: {model}"))
            metrics = role_lines_for(f"Quality {recommendation.conservative_accuracy:.3f}  ·  "
                                     f"${recommendation.conservative_cost_usd*1000:.3f} / 1k  ·  "
                                     f"{recommendation.observed_samples}/{self.total_questions} tested")
            height = .098 + line_step * (len(role_lines) + len(metrics) - 1)
            cards.append((rank, recommendation, role_lines, metrics, height))

        viewport_top, viewport_bottom = .86, .084
        viewport_height = viewport_top - viewport_bottom
        content_height = sum(height for _, _, _, _, height in cards)
        self._legend_scroll_limit = max(0.0, content_height - viewport_height)
        self._legend_offset = min(self._legend_offset, self._legend_scroll_limit)
        if reveal_selection:
            start = 0.0
            for _, recommendation, _, _, height in cards:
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
        for index, recommendation, role_lines, metrics, height in cards:
            bottom = top - height
            if top <= viewport_bottom:
                break
            if bottom < viewport_top:
                selected = recommendation.model_name == self._selected_combination
                card = FancyBboxPatch((.035, bottom), .93, height-.012,
                    boxstyle="round,pad=0,rounding_size=.018",
                    facecolor="#e4f3ed" if selected else "#f3f7f5",
                    edgecolor=MINT if selected else EDGE, linewidth=1.3 if selected else .7)
                ax.add_patch(card)
                self._card_regions.append((card, viewport, recommendation.model_name))
                first_text = len(ax.texts)
                rank_y = (bottom + top - .012) / 2
                ax.text(.087, rank_y, str(index), ha="center", va="center",
                        color=BLUE, weight="bold", fontsize=12, fontfamily=self.font)
                for line_index, line in enumerate(role_lines):
                    ax.text(text_left, top-.039-line_step*line_index, line, va="top", color=TEXT,
                            fontsize=role_font_size, fontfamily=self._content_fonts, parse_math=False)
                for line_index, line in enumerate(reversed(metrics)):
                    ax.text(text_left, bottom+.026+line_step*line_index, line,
                            color=MINT, fontsize=10, fontfamily=self.font, parse_math=False)
                for artist in (card, *ax.texts[first_text:]):
                    artist.set_clip_on(True)
                    artist.set_clip_path(outline_viewport if selected and artist is card else viewport)
            top = bottom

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
        self._stop_reason = snapshot.stop_reason
        self._pending_batch_evaluations = getattr(snapshot, "pending_batch_evaluations", 0)
        self._last_evaluations = snapshot.total_evaluations
        if snapshot.selection_cost is None:
            self._last_spent = "Unavailable"
        else:
            prefix = "≥" if getattr(snapshot, "unmeasured_failed_attempts", 0) else ""
            self._last_spent = f"{prefix}${snapshot.selection_cost:.4f}"
        recommendations = sorted(snapshot.get_recommendations(),
            key=lambda r: (r.conservative_cost_usd, -r.conservative_accuracy, r.model_name))
        redraw_legend = (recommendations != self._recommendations or self.finished != snapshot.is_final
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
        if redraw_legend or not self._recommendations:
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

    def run(self, selector, *, parallel=True, max_concurrent=None, on_update=None, warm_start_max_concurrent=None):
        """Run selection in a worker; render snapshots on Matplotlib's main thread.

        Pausing waits at the next selector update, after the scheduled batch.
        Finishing sets the selector's cooperative stop event. Neither action
        cancels or refunds calls that are already scheduled.
        """
        if current_thread() is not main_thread():
            raise RuntimeError("LiveParetoPlot.run must be called on the main thread")
        if getattr(selector, "objective_mode", None) != "multi":
            raise ValueError("Live Pareto plotting requires a multi-objective Gittins selector")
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
        self.total_questions = len(selector.dataset)
        self.total_cells = len(selector._all_combos()) * self.total_questions
        self._render_status()
        updates = Queue()
        outcome = {}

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
            try:
                outcome["results"] = selector.select_best(
                    parallel=parallel, max_concurrent=max_concurrent,
                    on_update=receive, stop_event=self.stop_event,
                    **({"show_ui": False, "warm_start_max_concurrent": warm_start_max_concurrent, "_warm_resume": self._resume}
                       if rolling else {}),
                )
            except BaseException as exc:
                outcome["error"] = exc

        worker = Thread(target=search, name="agentopt-live-selection")
        worker.start()
        try:
            while worker.is_alive() or not updates.empty():
                try:
                    snapshot, rendered = updates.get(timeout=0.05)
                except Empty:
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
        else:
            self._last_status = None
            self._render_status()
        self._request_draw()

    def wait_for_close(self):
        if not self._closed and self.show_window and self.plt.fignum_exists(self.figure.number):
            self.plt.ioff()
            self.plt.show()
        self._release_closed_window()
