"""Matplotlib animation of recorded runs (GIF or MP4), one or more panels side by side.

Grid shading:
  * If the sim recorded grid snapshots (SimConfig.record_grid_every > 0), cells
    are shaded by *freshness*: dark = seen recently, fading to white as the
    time since the last visit approaches `fresh_horizon`. This is what shows a
    lost drone's area going stale.
  * Otherwise (Week 1 demo), cells are shaded by first-seen coverage.

Drone markers: filled circle = healthy; large X in the drone's colour = battery
death (crashed); hollow circle = comms lost (flying home, invisible to the team).
Small red dots = where the target was when it was detected.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Circle

COLOURS = ["tab:blue", "tab:orange", "tab:green", "tab:purple", "tab:brown"]


class _Panel:
    """Everything drawn for one simulation on one axes."""

    def __init__(self, ax, sim, label: str, fresh_horizon: float, declared: dict | None):
        self.sim, self.label, self.horizon = sim, label, fresh_horizon
        self.declared = declared or {}
        h, cfg, grid = sim.history, sim.cfg, sim.grid
        self.h = h
        self.pos = np.array(h.drone_pos)
        self.n = len(sim.drones)
        self.fresh_mode = bool(h.grid_last_seen)
        self.snap_keys = np.array(sorted(h.grid_last_seen)) if self.fresh_mode else None

        ax.set_xlim(0, cfg.width)
        ax.set_ylim(0, cfg.height)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        self.img = ax.imshow(
            np.zeros((grid.ny, grid.nx)), origin="lower", extent=(0, cfg.width, 0, cfg.height),
            cmap="Greys", vmin=0, vmax=1.6 if self.fresh_mode else 3, alpha=0.6,
        )
        c = [COLOURS[i % len(COLOURS)] for i in range(self.n)]
        self.trails = [ax.plot([], [], "-", lw=0.6, color=c[i], alpha=0.5)[0] for i in range(self.n)]
        self.footprints = [
            ax.add_patch(Circle((0, 0), sim.sensor.radius, fill=False, color=c[i], lw=1))
            for i in range(self.n)
        ]
        self.markers = [ax.plot([], [], "o", ms=7, color=c[i], zorder=3)[0] for i in range(self.n)]
        self.target = ax.scatter([0], [0], marker="*", c="red", s=140, zorder=4)
        self.det_marks = ax.scatter([], [], marker=".", c="red", s=12, alpha=0.6, zorder=2)
        self.title = ax.set_title("", fontsize=9)
        self.note = ax.text(0.02, 0.97, "", transform=ax.transAxes, va="top", fontsize=8,
                            bbox={"facecolor": "white", "alpha": 0.8, "lw": 0})
        self.det_t = np.array([d.t for d in sim.detections])
        self.det_xy = np.array([d.target_pos for d in sim.detections]).reshape(-1, 2)
        self.first_seen = np.nan_to_num(grid.first_seen, nan=np.inf)

    def update(self, k: int):
        h, t = self.h, self.h.t[k]
        if self.fresh_mode:
            snap = self.snap_keys[np.searchsorted(self.snap_keys, k, side="right") - 1]
            age = t - h.grid_last_seen[snap]
            shade = np.clip(1.0 - age / self.horizon, 0.0, 1.0)
            self.img.set_data(np.nan_to_num(shade, nan=0.0))
            fresh = np.nansum(age <= self.horizon) / age.size
            stat = f"fresh coverage {fresh * 100:5.1f}%"
        else:
            self.img.set_data((self.first_seen <= t).astype(float))
            stat = f"coverage {h.coverage[k] * 100:5.1f}%"
        for i in range(self.n):
            self.trails[i].set_data(self.pos[max(0, k - 400): k + 1, i, 0],
                                    self.pos[max(0, k - 400): k + 1, i, 1])
            alive, link = bool(h.drone_alive[k][i]), bool(h.drone_link[k][i])
            m = self.markers[i]
            m.set_data([self.pos[k, i, 0]], [self.pos[k, i, 1]])
            if not alive:
                m.set_marker("X")
                m.set_markersize(13)
                m.set_markeredgecolor("black")
            elif not link:
                m.set_marker("o")
                m.set_markerfacecolor("none")
            self.footprints[i].center = self.pos[k, i]
            self.footprints[i].set_visible(alive and link)
        self.target.set_offsets([h.target_pos[k]])
        shown = self.det_xy[self.det_t <= t] if len(self.det_t) else np.empty((0, 2))
        self.det_marks.set_offsets(shown if len(shown) else np.empty((0, 2)))
        self.title.set_text(f"{self.label}\nt={t:4.0f}s  {stat}")
        lines = []
        for f in self.sim.failure_log:
            if f.t <= t:
                what = "battery died" if f.kind == "battery" else "lost comms"
                lines.append(f"t={f.t:.0f}s drone {f.drone_id} {what}")
                if f.drone_id in self.declared and self.declared[f.drone_id] <= t:
                    lines.append(f"t={self.declared[f.drone_id]:.0f}s detected -> re-planned")
        self.note.set_text("\n".join(lines))
        self.note.set_visible(bool(lines))


def animate_compare(sims, labels, path: str, every: int = 4, fps: int = 20,
                    fresh_horizon: float = 300.0, declared=None, dpi: int = 100) -> None:
    """Render several runs of the same length side by side. `declared` is an optional
    list (one per sim) of {drone_id: time declared failed} dicts for the captions."""
    declared = declared or [None] * len(sims)
    n_frames = min(len(s.history.t) for s in sims)
    frames = list(range(0, n_frames, every))
    if frames[-1] != n_frames - 1:
        frames.append(n_frames - 1)
    fig, axes = plt.subplots(1, len(sims), figsize=(4.2 * len(sims), 5.0), squeeze=False)
    panels = [_Panel(ax, s, lab, fresh_horizon, d)
              for ax, s, lab, d in zip(axes[0], sims, labels, declared)]
    key = "● drone   ✕ crashed drone   ★ target   red dots: detections"
    if panels[0].fresh_mode:
        key += f"   shading: dark = seen recently, white = not seen for {fresh_horizon:.0f} s"
    fig.text(0.5, 0.015, key, ha="center", fontsize=7)
    fig.tight_layout(rect=(0, 0.04, 1, 1))

    def update(k):
        for p in panels:
            p.update(k)
        return []

    anim = FuncAnimation(fig, update, frames=frames, blit=False)
    if path.endswith(".gif"):
        anim.save(path, writer=PillowWriter(fps=fps), dpi=dpi)
    else:
        anim.save(path, fps=fps, dpi=dpi)
    plt.close(fig)


def animate(sim, path: str, every: int = 4, fps: int = 20) -> None:
    """Render one run (kept for the Week 1 demo)."""
    first = sim.first_detection_time
    label = "first detection " + ("none" if first is None else f"t={first:.0f}s")
    animate_compare([sim], [label], path, every=every, fps=fps)
