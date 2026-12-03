"""Matplotlib animation of a recorded run (GIF or MP4)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Circle

COLOURS = ["tab:blue", "tab:orange", "tab:green", "tab:purple", "tab:brown"]


def animate(sim, path: str, every: int = 4, fps: int = 20) -> None:
    """Render sim.history to `path`. `every` = keep one frame per N sim steps."""
    h, cfg, grid = sim.history, sim.cfg, sim.grid
    frames = list(range(0, len(h.t), every))
    if frames[-1] != len(h.t) - 1:
        frames.append(len(h.t) - 1)
    n = len(sim.drones)

    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.set_xlim(0, cfg.width)
    ax.set_ylim(0, cfg.height)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")

    # Coverage at frame k = cells first seen at or before t_k.
    cov_img = ax.imshow(
        np.zeros((grid.ny, grid.nx)), origin="lower", extent=(0, cfg.width, 0, cfg.height),
        cmap="Greys", vmin=0, vmax=3, alpha=0.6,
    )
    trails = [ax.plot([], [], "-", lw=0.8, color=COLOURS[i % 5], alpha=0.6)[0] for i in range(n)]
    footprints = [
        ax.add_patch(Circle((0, 0), sim.sensor.radius, fill=False, color=COLOURS[i % 5], lw=1))
        for i in range(n)
    ]
    drones = ax.scatter(np.zeros(n), np.zeros(n), c=[COLOURS[i % 5] for i in range(n)], s=40, zorder=3)
    target = ax.scatter([0], [0], marker="*", c="red", s=140, zorder=4)
    det_marks = ax.scatter([], [], marker="x", c="black", s=40, zorder=5)
    title = ax.set_title("")

    det_t = np.array([d.t for d in sim.detections]) if sim.detections else np.array([])
    det_xy = np.array([d.target_pos for d in sim.detections]) if sim.detections else np.empty((0, 2))
    seen_t = np.nan_to_num(grid.first_seen, nan=np.inf)
    pos = np.array(h.drone_pos)

    def update(k):
        t = h.t[k]
        cov_img.set_data((seen_t <= t).astype(float))
        for i in range(n):
            trails[i].set_data(pos[: k + 1, i, 0], pos[: k + 1, i, 1])
            footprints[i].center = pos[k, i]
            footprints[i].set_visible(bool(h.drone_alive[k][i]))
        drones.set_offsets(pos[k])
        drones.set_alpha(None)
        target.set_offsets([h.target_pos[k]])
        shown = det_xy[det_t <= t] if len(det_t) else np.empty((0, 2))
        det_marks.set_offsets(shown if len(shown) else np.empty((0, 2)))
        first = sim.first_detection_time
        found = f" | first detection t={first:.0f}s" if first is not None and first <= t else ""
        title.set_text(f"t={t:5.0f}s  coverage={h.coverage[k]*100:4.1f}%{found}")
        return [cov_img, *trails, *footprints, drones, target, det_marks, title]

    anim = FuncAnimation(fig, update, frames=frames, blit=False)
    if path.endswith(".gif"):
        anim.save(path, writer=PillowWriter(fps=fps))
    else:
        anim.save(path, fps=fps)
    plt.close(fig)
