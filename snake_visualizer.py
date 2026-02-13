from __future__ import annotations

import time
import tkinter as tk
from typing import Deque, Tuple


Coord = Tuple[int, int]


class SnakeVisualizer:
    """Simple training visualizer inspired by RL dashboard overlays."""

    def __init__(self, grid_size: int, cell_px: int = 28):
        self.grid_size = grid_size
        self.cell_px = cell_px
        self.grid_px = grid_size * cell_px
        self.panel_width = 260
        self.frame = 0

        self.enabled = True
        self._last_draw_time = 0.0

        try:
            self.root = tk.Tk()
            self.root.title("Snake PPO Trainer")
            self.root.configure(bg="#0f1117")
            self.canvas = tk.Canvas(
                self.root,
                width=self.grid_px + self.panel_width,
                height=self.grid_px,
                bg="#0f1117",
                highlightthickness=0,
            )
            self.canvas.pack()
        except tk.TclError:
            self.enabled = False
            return

        self.colors = {
            "bg": "#0f1117",
            "grid": "#1b2230",
            "food": "#ff4d6d",
            "head": "#84f7a6",
            "snake": "#3ecf8e",
            "text": "#e6edf3",
            "muted": "#94a3b8",
            "accent": "#5cc8ff",
            "bar_bg": "#1f2937",
        }

    def close(self):
        if self.enabled:
            self.root.destroy()

    def _draw_grid(self):
        for i in range(self.grid_size + 1):
            x = i * self.cell_px
            self.canvas.create_line(x, 0, x, self.grid_px, fill=self.colors["grid"])
            y = i * self.cell_px
            self.canvas.create_line(0, y, self.grid_px, y, fill=self.colors["grid"])

    def _lerp_color(self, t: float) -> str:
        # Dark-to-bright green blend for body segments.
        r0, g0, b0 = (43, 112, 83)
        r1, g1, b1 = (62, 207, 142)
        r = int(r0 + (r1 - r0) * t)
        g = int(g0 + (g1 - g0) * t)
        b = int(b0 + (b1 - b0) * t)
        return f"#{r:02x}{g:02x}{b:02x}"

    def _draw_panel(self, stats: dict):
        x0 = self.grid_px + 20
        self.canvas.create_text(
            x0,
            34,
            text="PPO Training Monitor",
            fill=self.colors["text"],
            font=("Helvetica", 14, "bold"),
            anchor="w",
        )

        rows = [
            ("Update", str(stats.get("update", 0))),
            ("Step", str(stats.get("global_step", 0))),
            ("Episode", str(stats.get("episode_count", 0))),
            ("Length", str(stats.get("length", 0))),
            ("Best Length", str(stats.get("best_length", 0))),
            ("Loss", f"{stats.get('loss', 0.0):.4f}"),
            ("Reward", f"{stats.get('episode_reward', 0.0):.2f}"),
        ]
        y = 72
        for label, value in rows:
            self.canvas.create_text(
                x0,
                y,
                text=label,
                fill=self.colors["muted"],
                font=("Helvetica", 10),
                anchor="w",
            )
            self.canvas.create_text(
                x0 + 120,
                y,
                text=value,
                fill=self.colors["text"],
                font=("Helvetica", 10, "bold"),
                anchor="w",
            )
            y += 28

        # Progress bars
        max_cells = max(1, stats.get("max_cells", 1))
        length = stats.get("length", 0)
        best_length = stats.get("best_length", 0)
        self._draw_bar(x0, y + 12, "Current Fill", length / max_cells, self.colors["snake"])
        self._draw_bar(
            x0,
            y + 52,
            "Best Fill",
            best_length / max_cells,
            self.colors["accent"],
        )

    def _draw_bar(self, x: int, y: int, label: str, value: float, color: str):
        width = self.panel_width - 40
        height = 14
        fill_w = int(max(0.0, min(1.0, value)) * width)
        self.canvas.create_text(
            x,
            y - 12,
            text=f"{label}: {value * 100:.1f}%",
            fill=self.colors["muted"],
            font=("Helvetica", 9),
            anchor="w",
        )
        self.canvas.create_rectangle(x, y, x + width, y + height, fill=self.colors["bar_bg"], outline="")
        self.canvas.create_rectangle(x, y, x + fill_w, y + height, fill=color, outline="")

    def render(self, snake: Deque[Coord], food: Coord, stats: dict, fps_limit: int = 30):
        if not self.enabled:
            return

        now = time.time()
        if now - self._last_draw_time < 1.0 / fps_limit:
            return
        self._last_draw_time = now

        self.frame += 1
        self.canvas.delete("all")
        self._draw_grid()

        food_r, food_c = food
        pulse = 3 if self.frame % 20 < 10 else 1
        fx0 = food_c * self.cell_px + pulse
        fy0 = food_r * self.cell_px + pulse
        fx1 = (food_c + 1) * self.cell_px - pulse
        fy1 = (food_r + 1) * self.cell_px - pulse
        self.canvas.create_oval(fx0, fy0, fx1, fy1, fill=self.colors["food"], outline="")

        n = max(1, len(snake) - 1)
        for i, (r, c) in enumerate(snake):
            t = i / n
            color = self._lerp_color(t)
            pad = 3
            x0 = c * self.cell_px + pad
            y0 = r * self.cell_px + pad
            x1 = (c + 1) * self.cell_px - pad
            y1 = (r + 1) * self.cell_px - pad
            self.canvas.create_rectangle(x0, y0, x1, y1, fill=color, outline="")

        hr, hc = snake[-1]
        pad = 2
        self.canvas.create_rectangle(
            hc * self.cell_px + pad,
            hr * self.cell_px + pad,
            (hc + 1) * self.cell_px - pad,
            (hr + 1) * self.cell_px - pad,
            fill=self.colors["head"],
            outline="",
        )

        self._draw_panel(stats)
        self.root.update_idletasks()
        self.root.update()
