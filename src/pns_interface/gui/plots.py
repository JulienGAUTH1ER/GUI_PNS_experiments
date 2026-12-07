"""Minimal 2D plotting on a plain Tk Canvas -- no matplotlib/pyqtgraph.

Only draws what this app needs: axes with numeric tick labels, a line,
and coloured point series.
"""

import math
import tkinter as tk

class CanvasPlot(tk.Canvas):

    PADDING_LEFT = 55
    PADDING_BOTTOM = 45
    PADDING_TOP = 15
    PADDING_RIGHT = 15

    def __init__(self, master, x_label="", y_label="", x_range=(0, 1), y_range=(0, 1), **kwargs):
        kwargs.setdefault("bg", "white")
        kwargs.setdefault("width", 420)
        kwargs.setdefault("height", 260)
        kwargs.setdefault("highlightthickness", 1)
        kwargs.setdefault("highlightbackground", "#999999")
        super().__init__(master, **kwargs)

        self.x_label = x_label
        self.y_label = y_label
        self.x_range = x_range
        self.y_range = y_range
        self._series = []  # list of {points, kind, color}

        self.bind("<Configure>", lambda event: self._redraw())

    def set_data(self, series, x_range=None, y_range=None):
        """series: list of {"points": [(x, y), ...], "kind": "line"|"points", "color": str}"""
        self._series = series
        if x_range is not None:
            self.x_range = x_range
        if y_range is not None:
            self.y_range = y_range
        self._redraw()

    def clear_data(self):
        self._series = []
        self._redraw()

    def _to_pixel(self, x, y, width, height):
        x0, x1 = self.x_range
        y0, y1 = self.y_range

        usable_w = max(width - self.PADDING_LEFT - self.PADDING_RIGHT, 1)
        usable_h = max(height - self.PADDING_TOP - self.PADDING_BOTTOM, 1)

        px = self.PADDING_LEFT + ((x - x0) / (x1 - x0) * usable_w if x1 != x0 else 0)
        py = height - self.PADDING_BOTTOM - ((y - y0) / (y1 - y0) * usable_h if y1 != y0 else 0)

        return px, py

    @staticmethod
    def _nice_ticks(vmin, vmax, target_count=5):
        """Pick a handful of round tick values covering [vmin, vmax],
        the same way most plotting libraries choose axis ticks.
        """
        if vmax <= vmin:
            return [vmin]

        span = vmax - vmin
        raw_step = span / target_count
        magnitude = 10 ** math.floor(math.log10(raw_step))
        residual = raw_step / magnitude

        if residual > 5:
            step = 10 * magnitude
        elif residual > 2:
            step = 5 * magnitude
        elif residual > 1:
            step = 2 * magnitude
        else:
            step = magnitude

        ticks = []
        value = math.ceil(vmin / step) * step
        while value <= vmax + step * 1e-6:
            ticks.append(round(value, 10))
            value += step
        return ticks

    @staticmethod
    def _format_tick(value):
        if abs(value - round(value)) < 1e-9:
            return str(int(round(value)))
        return f"{value:g}"

    def _redraw(self):
        self.delete("all")

        width = self.winfo_width() or int(self["width"])
        height = self.winfo_height() or int(self["height"])

        plot_left = self.PADDING_LEFT
        plot_right = width - self.PADDING_RIGHT
        plot_top = self.PADDING_TOP
        plot_bottom = height - self.PADDING_BOTTOM

        # light gridlines + tick marks + tick value labels
        for x in self._nice_ticks(*self.x_range):
            px, _ = self._to_pixel(x, self.y_range[0], width, height)
            self.create_line(px, plot_top, px, plot_bottom, fill="#eeeeee")
            self.create_line(px, plot_bottom, px, plot_bottom + 4, fill="black")
            self.create_text(px, plot_bottom + 14, text=self._format_tick(x), fill="black")

        for y in self._nice_ticks(*self.y_range):
            _, py = self._to_pixel(self.x_range[0], y, width, height)
            self.create_line(plot_left, py, plot_right, py, fill="#eeeeee")
            self.create_line(plot_left - 4, py, plot_left, py, fill="black")
            self.create_text(plot_left - 10, py, text=self._format_tick(y), fill="black", anchor="e")

        # axes
        self.create_line(plot_left, plot_bottom, plot_right, plot_bottom, fill="black")
        self.create_line(plot_left, plot_top, plot_left, plot_bottom, fill="black")

        self.create_text(width / 2, height - 8, text=self.x_label, fill="black")
        self.create_text(12, height / 2, text=self.y_label, fill="black", angle=90)

        for series in self._series:
            points = series.get("points", [])
            color = series.get("color", "blue")
            kind = series.get("kind", "points")

            if not points:
                continue

            if kind == "line":
                coords = []
                for x, y in points:
                    px, py = self._to_pixel(x, y, width, height)
                    coords.extend([px, py])
                if len(coords) >= 4:
                    self.create_line(*coords, fill=color, width=2, smooth=False)
            elif kind == "area":
                coords = []
                for x, y in points:
                    px, py = self._to_pixel(x, y, width, height)
                    coords.extend([px, py])
                if len(coords) >= 6:
                    stipple = series.get("stipple", "")  # "" = full, "gray50"/"gray25"/"gray12" = transparence
                    self.create_polygon(*coords, fill=color, outline="", stipple=stipple)
            elif kind == "stem":
                # vertical line from y = 0 to y, with a dot on top
                base = series.get("base", 0)
                for x, y in points:
                    px, py = self._to_pixel(x, y, width, height)
                    _, p0 = self._to_pixel(x, base, width, height)
                    self.create_line(px, p0, px, py, fill=color, width=series.get("width", 2))
                    self.create_oval(px - 3, py - 3, px + 3, py + 3, fill=color, outline="")
            elif kind == "text":
                for x, y in points:
                    px, py = self._to_pixel(x, y, width, height)
                    self.create_text(
                        px, py,
                        text=series.get("text", ""),
                        fill=color,
                        anchor=series.get("anchor", "center"),
                        font=series.get("font", ("TkDefaultFont", 8)),
                    )
            else:
                for x, y in points:
                    px, py = self._to_pixel(x, y, width, height)
                    r = 4
                    self.create_oval(px - r, py - r, px + r, py + r, fill=color, outline="")
                    
    def _blend_with_background(self, hex_color, alpha, background="#ffffff"):
        """Simule une couleur semi-transparente en la mélangeant avec le fond."""
        def to_rgb(h):
            h = h.lstrip("#")
            return tuple(int(h[i:i+2], 16) for i in (0, 2, 4))

        fg = to_rgb(hex_color)
        bg = to_rgb(background)
        blended = tuple(int(alpha * f + (1 - alpha) * b) for f, b in zip(fg, bg))
        return "#{:02x}{:02x}{:02x}".format(*blended)