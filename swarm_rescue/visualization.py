"""
visualization.py — Professional Simulation Visualisation
=========================================================
Provides:
  - Live animated simulation view
  - Publication-quality result plots
  - Animation saving (GIF / MP4)
  - Final map snapshot
  - All plots saved as PNG + PDF
"""

from __future__ import annotations
import os
import math
from typing import Dict, List, Optional, Tuple
import numpy as np
import matplotlib
matplotlib.use("Agg")  # headless; switch to "TkAgg" for live display
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.colors as mcolors
from matplotlib.animation import FuncAnimation, PillowWriter, FFMpegWriter
import pandas as pd

from .environment import Cell
from .robot import State


# ── Colour Scheme ─────────────────────────────────────────────────────────────

CELL_COLORS = {
    Cell.UNKNOWN:  "#1a1a2e",   # very dark blue
    Cell.FREE:     "#e8e8e8",   # light grey
    Cell.OBSTACLE: "#2d2d2d",   # dark charcoal
    Cell.VICTIM:   "#ff6b35",   # orange-red
    Cell.BASE:     "#00b4d8",   # cyan
}

STATE_COLORS = {
    State.EXPLORING:          "#4cc9f0",   # bright blue
    State.MOVING_TO_FRONTIER: "#4361ee",   # indigo
    State.RELAY_MODE:         "#7209b7",   # purple
    State.LOW_POWER_HELP:     "#f72585",   # hot pink
    State.HELPER_CANDIDATE:   "#ffd60a",   # yellow
    State.MOVING_TO_RESCUE:   "#f77f00",   # orange
    State.ENERGY_TRANSFER:    "#06d6a0",   # mint green
    State.RECOVERED:          "#95d5b2",   # light green
    State.DEAD:               "#6c757d",   # grey
}

STATE_MARKERS = {
    State.EXPLORING:          "o",
    State.MOVING_TO_FRONTIER: "o",
    State.RELAY_MODE:         "s",   # square
    State.LOW_POWER_HELP:     "*",   # star
    State.HELPER_CANDIDATE:   "D",   # diamond
    State.MOVING_TO_RESCUE:   "^",   # triangle
    State.ENERGY_TRANSFER:    "P",   # plus
    State.RECOVERED:          "v",   # down triangle
    State.DEAD:               "x",
}


# ── Snapshot Renderer ─────────────────────────────────────────────────────────

class SimulationRenderer:
    """
    Renders a single frame of the simulation to a matplotlib figure.
    Reusable across timesteps for animation.
    """

    def __init__(self, config, environment, figsize=(14, 7)):
        self.config = config
        self.environment = environment
        self.fig, (self.ax_map, self.ax_info) = plt.subplots(
            1, 2, figsize=figsize,
            gridspec_kw={"width_ratios": [3, 1]},
            facecolor="#0d1117",
        )
        self.ax_map.set_facecolor(CELL_COLORS[Cell.UNKNOWN])
        self.ax_info.set_facecolor("#0d1117")
        plt.tight_layout(pad=1.5)
        self._img = None
        self._init_map()

    def _init_map(self):
        """Pre-render the static ground-truth obstacle layer."""
        H, W = self.environment.H, self.environment.W
        # We'll overlay the explored map + obstacles each frame
        self.ax_map.set_xlim(-0.5, W - 0.5)
        self.ax_map.set_ylim(H - 0.5, -0.5)  # row 0 at top
        self.ax_map.set_aspect("equal")
        self.ax_map.axis("off")

    def render_frame(self, timestep: int, robots, comm_system,
                     merged_map: np.ndarray):
        """Draw a complete frame. Returns the figure."""
        self.ax_map.cla()
        self.ax_info.cla()
        self._draw_map(merged_map)
        self._draw_comm_links(robots, comm_system)
        self._draw_robots(robots, timestep)
        self._draw_info_panel(timestep, robots, comm_system)
        self.fig.suptitle(
            f"Swarm Rescue Simulation  |  t={timestep}  |  Policy: {self.config.rescue_policy}",
            color="white", fontsize=11, y=1.01,
        )
        self.fig.tight_layout()
        return self.fig

    def _draw_map(self, merged_map: np.ndarray):
        ax = self.ax_map
        H, W = merged_map.shape
        # Build RGBA image
        rgba = np.zeros((H, W, 4), dtype=np.float32)
        for cell_val, hex_color in CELL_COLORS.items():
            rgb = mcolors.to_rgb(hex_color)
            mask = merged_map == cell_val
            rgba[mask, :3] = rgb
            rgba[mask, 3] = 1.0
        # UNKNOWN cells are semi-transparent
        rgba[merged_map == Cell.UNKNOWN, 3] = 0.85
        ax.imshow(rgba, origin="upper", interpolation="nearest")
        # Overlay ground-truth obstacles that haven't been discovered yet
        obs_mask = (self.environment.grid == Cell.OBSTACLE) & \
                   (merged_map == Cell.UNKNOWN)
        if obs_mask.any():
            rows, cols = np.where(obs_mask)
            ax.scatter(cols, rows, c="#2d2d2d", s=4, marker="s",
                       linewidths=0, alpha=0.3, zorder=1)
        ax.set_xlim(-0.5, W - 0.5)
        ax.set_ylim(H - 0.5, -0.5)
        ax.set_aspect("equal")
        ax.axis("off")

    def _draw_comm_links(self, robots, comm_system):
        ax = self.ax_map
        live = [r for r in robots if r.state != State.DEAD]
        drawn = set()
        for r in live:
            for nb_id in comm_system.direct_neighbors(r.id):
                key = tuple(sorted([r.id, nb_id]))
                if key in drawn:
                    continue
                drawn.add(key)
                nb = _find(robots, nb_id)
                if nb is None:
                    continue
                color = "#f72585" if (r.state == State.LOW_POWER_HELP or
                                      nb.state == State.LOW_POWER_HELP) else "#ffffff22"
                lw = 1.5 if "#f72585" == color else 0.4
                ax.plot([r.pos[1], nb.pos[1]], [r.pos[0], nb.pos[0]],
                        color=color, lw=lw, zorder=2)

    def _draw_robots(self, robots, timestep):
        ax = self.ax_map
        for r in robots:
            color = STATE_COLORS.get(r.state, "#ffffff")
            marker = STATE_MARKERS.get(r.state, "o")
            size = 80 if r.state != State.DEAD else 40
            ax.scatter(r.pos[1], r.pos[0], c=color, s=size, marker=marker,
                       edgecolors="white" if r.state != State.DEAD else "none",
                       linewidths=0.8, zorder=5)
            # Battery bar
            if r.state != State.DEAD:
                frac = r.battery.fraction
                bar_color = "#06d6a0" if frac > 0.4 else "#ffd60a" if frac > 0.2 else "#f72585"
                ax.plot([r.pos[1]-0.4, r.pos[1]-0.4 + 0.8*frac],
                        [r.pos[0]+0.7, r.pos[0]+0.7],
                        color=bar_color, lw=2.5, solid_capstyle="round", zorder=6)
            # Robot ID label
            ax.text(r.pos[1], r.pos[0]-0.8, str(r.id),
                    ha="center", va="bottom", fontsize=5, color="white",
                    fontweight="bold", zorder=7)
            # Rescue path highlight
            if r.state == State.MOVING_TO_RESCUE and r.path:
                xs = [r.pos[1]] + [p[1] for p in r.path]
                ys = [r.pos[0]] + [p[0] for p in r.path]
                ax.plot(xs, ys, color="#f77f00", lw=1.2, linestyle="--",
                        alpha=0.8, zorder=4)
            # Energy transfer glow
            if r.state == State.ENERGY_TRANSFER:
                circle = plt.Circle((r.pos[1], r.pos[0]), 1.2,
                                    color="#06d6a0", alpha=0.25, zorder=3)
                ax.add_patch(circle)

    def _draw_info_panel(self, timestep, robots, comm_system):
        ax = self.ax_info
        ax.set_facecolor("#0d1117")
        ax.axis("off")

        live = [r for r in robots if r.state != State.DEAD]
        dead = [r for r in robots if r.state == State.DEAD]
        batteries = [r.battery.fraction for r in live] if live else [0.0]

        lines = [
            ("LEGEND", "", True),
            ("", "", False),
        ]
        for state, color in STATE_COLORS.items():
            lines.append((f"  {state.replace('_MODE','').replace('_TO_','→')}", color, False))

        lines += [
            ("", "", False),
            ("METRICS", "", True),
            (f"Timestep: {timestep}", "white", False),
            (f"Live: {len(live)} / Dead: {len(dead)}", "white", False),
            (f"Avg battery: {np.mean(batteries)*100:.0f}%", "white", False),
            (f"Min battery: {np.min(batteries)*100:.0f}%", "white", False),
            (f"Connectivity: {comm_system.connectivity_ratio(robots):.0%}", "white", False),
            (f"Msgs delivered: {comm_system.total_delivered}", "white", False),
            (f"MDR: {comm_system.message_delivery_ratio():.2%}", "white", False),
        ]

        y = 0.98
        for text, color, bold in lines:
            if not text:
                y -= 0.025
                continue
            if bold:
                ax.text(0.02, y, text, transform=ax.transAxes,
                        color="#4cc9f0", fontsize=8, fontweight="bold",
                        va="top")
            else:
                # Draw colour swatch for state entries
                if color and color != "white":
                    rect = mpatches.FancyBboxPatch(
                        (0.02, y-0.018), 0.08, 0.016,
                        boxstyle="round,pad=0.001",
                        transform=ax.transAxes, color=color,
                        clip_on=False,
                    )
                    ax.add_patch(rect)
                    ax.text(0.13, y-0.002, text.strip(), transform=ax.transAxes,
                            color="white", fontsize=6.5, va="top")
                else:
                    ax.text(0.02, y, text, transform=ax.transAxes,
                            color=color or "white", fontsize=7, va="top")
            y -= 0.045 if bold else 0.038


# ── Animation Builder ─────────────────────────────────────────────────────────

class AnimationBuilder:
    """Accumulates frames and saves as GIF or MP4."""

    def __init__(self, config, environment):
        self.config = config
        self.renderer = SimulationRenderer(config, environment)
        self.frames: List = []

    def capture(self, timestep, robots, comm_system, merged_map):
        """Capture current frame into a buffer."""
        self.renderer.render_frame(timestep, robots, comm_system, merged_map)
        self.frames.append(_fig_to_array(self.renderer.fig))

    def save(self, output_dir: str, filename: str = "simulation"):
        os.makedirs(output_dir, exist_ok=True)
        fmt = self.config.animation_format.lower()
        path = os.path.join(output_dir, f"{filename}.{fmt}")

        fig, ax = plt.subplots(figsize=(14, 7), facecolor="#0d1117")
        ax.axis("off")
        img = ax.imshow(self.frames[0])

        def update(i):
            img.set_data(self.frames[i])
            return [img]

        anim = FuncAnimation(fig, update, frames=len(self.frames),
                             interval=1000//self.config.animation_fps, blit=True)
        if fmt == "gif":
            writer = PillowWriter(fps=self.config.animation_fps)
            anim.save(path, writer=writer, dpi=90)
        elif fmt == "mp4":
            writer = FFMpegWriter(fps=self.config.animation_fps,
                                  metadata={"title": "Swarm Rescue Sim"})
            anim.save(path, writer=writer, dpi=120)
        plt.close(fig)
        print(f"  Animation saved → {path}")
        return path


# ── Publication Plots ─────────────────────────────────────────────────────────

def plot_results(
    all_timeseries: Dict[str, pd.DataFrame],  # policy → DataFrame
    output_dir: str,
    experiment_name: str = "experiment",
):
    """
    Generate all publication-quality plots.
    all_timeseries: dict mapping policy name → concatenated timeseries DataFrame
                    (with mean and std columns if multiple seeds).
    """
    os.makedirs(output_dir, exist_ok=True)
    _style_setup()

    _plot_coverage_vs_time(all_timeseries, output_dir, experiment_name)
    _plot_dead_robots_vs_time(all_timeseries, output_dir, experiment_name)
    _plot_connectivity_vs_time(all_timeseries, output_dir, experiment_name)
    _plot_avg_battery_vs_time(all_timeseries, output_dir, experiment_name)
    _plot_message_delivery_ratio(all_timeseries, output_dir, experiment_name)
    _plot_state_distribution(all_timeseries, output_dir, experiment_name)


def plot_rescue_response_times(
    rescue_events_by_policy: Dict[str, List[float]],
    output_dir: str,
    experiment_name: str = "experiment",
):
    _style_setup()
    policies = list(rescue_events_by_policy.keys())
    means = [np.mean(v) if v else 0 for v in rescue_events_by_policy.values()]
    stds = [np.std(v) if v else 0 for v in rescue_events_by_policy.values()]
    colors = [f"C{i}" for i in range(len(policies))]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(policies, means, yerr=stds, capsize=5, color=colors,
                  edgecolor="white", linewidth=0.8, error_kw={"ecolor": "white"})
    ax.set_xlabel("Rescue Policy")
    ax.set_ylabel("Average Response Time (timesteps)")
    ax.set_title("Rescue Response Time by Policy")
    ax.yaxis.grid(True, alpha=0.3)
    _save_fig(fig, output_dir, f"{experiment_name}_rescue_response_time")


def plot_comparison_bar(
    comparison_df: pd.DataFrame,
    metric_col: str,
    std_col: Optional[str],
    ylabel: str,
    title: str,
    output_dir: str,
    filename: str,
):
    """Generic bar chart for comparison table."""
    _style_setup()
    if comparison_df.empty or metric_col not in comparison_df.columns:
        return
    fig, ax = plt.subplots(figsize=(9, 5))
    policies = comparison_df["policy"].values
    vals = comparison_df[metric_col].values
    errs = comparison_df[std_col].values if std_col and std_col in comparison_df.columns else None
    colors = plt.cm.tab10(np.linspace(0, 1, len(policies)))
    ax.bar(policies, vals, yerr=errs, capsize=5, color=colors,
           edgecolor="white", linewidth=0.8)
    ax.set_xlabel("Policy")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.yaxis.grid(True, alpha=0.3)
    _save_fig(fig, output_dir, filename)


def plot_ablation(
    ablation_results: Dict[str, Dict],  # param_value → summary_dict
    param_name: str,
    metric_name: str,
    output_dir: str,
    experiment_name: str = "ablation",
):
    """Ablation study: one parameter vs one metric."""
    _style_setup()
    xs = sorted(ablation_results.keys())
    ys = [ablation_results[x].get(metric_name, 0) for x in xs]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(xs, ys, "o-", color="C0", linewidth=2, markersize=7)
    ax.set_xlabel(param_name)
    ax.set_ylabel(metric_name.replace("_", " ").title())
    ax.set_title(f"Ablation: {param_name} vs {metric_name}")
    ax.yaxis.grid(True, alpha=0.3)
    _save_fig(fig, output_dir, f"{experiment_name}_{param_name}_ablation")


# ── Per-Metric Plots ──────────────────────────────────────────────────────────

def _plot_coverage_vs_time(tsd, out, name):
    fig, ax = plt.subplots(figsize=(9, 5))
    for policy, df in tsd.items():
        if "coverage_fraction_mean" in df.columns:
            t, y, e = df["timestep"], df["coverage_fraction_mean"], df["coverage_fraction_std"]
            ax.plot(t, y, label=policy, linewidth=2)
            ax.fill_between(t, y-e, y+e, alpha=0.15)
        elif "coverage_fraction" in df.columns:
            ax.plot(df["timestep"], df["coverage_fraction"], label=policy, linewidth=2)
    ax.set_xlabel("Timestep")
    ax.set_ylabel("Explored Fraction")
    ax.set_title("Area Coverage Over Time")
    ax.legend(fontsize=8)
    ax.yaxis.grid(True, alpha=0.3)
    ax.set_ylim(0, 1.05)
    _save_fig(fig, out, f"{name}_coverage_vs_time")


def _plot_dead_robots_vs_time(tsd, out, name):
    fig, ax = plt.subplots(figsize=(9, 5))
    for policy, df in tsd.items():
        col = "num_dead_mean" if "num_dead_mean" in df.columns else "num_dead"
        if col in df.columns:
            ax.plot(df["timestep"], df[col], label=policy, linewidth=2)
    ax.set_xlabel("Timestep")
    ax.set_ylabel("Number of Dead Robots")
    ax.set_title("Robot Deaths Over Time")
    ax.legend(fontsize=8)
    ax.yaxis.grid(True, alpha=0.3)
    _save_fig(fig, out, f"{name}_dead_robots_vs_time")


def _plot_connectivity_vs_time(tsd, out, name):
    fig, ax = plt.subplots(figsize=(9, 5))
    for policy, df in tsd.items():
        col = "connectivity_ratio_mean" if "connectivity_ratio_mean" in df.columns \
              else "connectivity_ratio"
        if col in df.columns:
            ax.plot(df["timestep"], df[col], label=policy, linewidth=2)
    ax.set_xlabel("Timestep")
    ax.set_ylabel("Connectivity Ratio")
    ax.set_title("Network Connectivity Over Time")
    ax.legend(fontsize=8)
    ax.yaxis.grid(True, alpha=0.3)
    ax.set_ylim(0, 1.05)
    _save_fig(fig, out, f"{name}_connectivity_vs_time")


def _plot_avg_battery_vs_time(tsd, out, name):
    fig, ax = plt.subplots(figsize=(9, 5))
    for policy, df in tsd.items():
        col = "avg_battery_mean" if "avg_battery_mean" in df.columns else "avg_battery"
        if col in df.columns:
            ax.plot(df["timestep"], df[col], label=policy, linewidth=2)
    ax.set_xlabel("Timestep")
    ax.set_ylabel("Average Battery Level")
    ax.set_title("Average Battery Over Time")
    ax.legend(fontsize=8)
    ax.yaxis.grid(True, alpha=0.3)
    _save_fig(fig, out, f"{name}_avg_battery_vs_time")


def _plot_message_delivery_ratio(tsd, out, name):
    fig, ax = plt.subplots(figsize=(9, 5))
    for policy, df in tsd.items():
        col = "message_delivery_ratio_mean" if "message_delivery_ratio_mean" in df.columns \
              else "message_delivery_ratio"
        if col in df.columns:
            ax.plot(df["timestep"], df[col], label=policy, linewidth=2)
    ax.set_xlabel("Timestep")
    ax.set_ylabel("Message Delivery Ratio")
    ax.set_title("Message Delivery Ratio Over Time")
    ax.legend(fontsize=8)
    ax.yaxis.grid(True, alpha=0.3)
    ax.set_ylim(0, 1.05)
    _save_fig(fig, out, f"{name}_message_delivery_ratio")


def _plot_state_distribution(tsd, out, name):
    """Stacked area chart of robot state distribution for each policy."""
    state_cols = ["n_exploring", "n_relay", "n_low_power",
                  "n_moving_to_rescue", "n_energy_transfer", "num_dead"]
    state_labels = ["Exploring", "Relay", "Low Power",
                    "Moving to Rescue", "Energy Transfer", "Dead"]
    colors = ["#4cc9f0", "#7209b7", "#f72585", "#f77f00", "#06d6a0", "#6c757d"]

    for policy, df in tsd.items():
        available = [c for c in state_cols if c in df.columns]
        if not available:
            continue
        fig, ax = plt.subplots(figsize=(9, 5))
        ys = [df[c].values if c in df.columns else np.zeros(len(df))
              for c in state_cols]
        ax.stackplot(df["timestep"], ys,
                     labels=state_labels, colors=colors, alpha=0.85)
        ax.set_xlabel("Timestep")
        ax.set_ylabel("Number of Robots")
        ax.set_title(f"Robot State Distribution — {policy}")
        ax.legend(loc="upper right", fontsize=7)
        ax.yaxis.grid(True, alpha=0.3)
        _save_fig(fig, out, f"{name}_state_dist_{policy}")


# ── Final Map Snapshot ────────────────────────────────────────────────────────

def save_final_map(environment, merged_map, robots, output_dir, filename="final_map"):
    _style_setup()
    fig, ax = plt.subplots(figsize=(10, 10), facecolor="#0d1117")
    ax.set_facecolor(CELL_COLORS[Cell.UNKNOWN])
    H, W = merged_map.shape
    rgba = np.zeros((H, W, 4), dtype=np.float32)
    for cell_val, hex_color in CELL_COLORS.items():
        rgb = mcolors.to_rgb(hex_color)
        mask = merged_map == cell_val
        rgba[mask, :3] = rgb
        rgba[mask, 3] = 1.0
    rgba[merged_map == Cell.UNKNOWN, 3] = 0.7
    ax.imshow(rgba, origin="upper")
    for r in robots:
        color = STATE_COLORS.get(r.state, "#ffffff")
        ax.scatter(r.pos[1], r.pos[0], c=color, s=60,
                   marker=STATE_MARKERS.get(r.state, "o"),
                   edgecolors="white", linewidths=0.7, zorder=5)
    ax.set_title(f"Final Map State — Policy: {robots[0].config.rescue_policy if robots else ''}",
                 color="white", fontsize=12)
    ax.axis("off")
    _save_fig(fig, output_dir, filename)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _style_setup():
    plt.rcParams.update({
        "figure.facecolor":  "#0d1117",
        "axes.facecolor":    "#161b22",
        "axes.edgecolor":    "#30363d",
        "axes.labelcolor":   "#c9d1d9",
        "xtick.color":       "#c9d1d9",
        "ytick.color":       "#c9d1d9",
        "text.color":        "#c9d1d9",
        "legend.facecolor":  "#161b22",
        "legend.edgecolor":  "#30363d",
        "grid.color":        "#21262d",
        "axes.prop_cycle":   plt.cycler(color=[
            "#4cc9f0","#f72585","#06d6a0","#ffd60a",
            "#f77f00","#7209b7","#4361ee","#95d5b2",
        ]),
    })


def _save_fig(fig, output_dir: str, name: str):
    os.makedirs(output_dir, exist_ok=True)
    for ext in ("png", "pdf"):
        path = os.path.join(output_dir, f"{name}.{ext}")
        fig.savefig(path, dpi=150, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
    plt.close(fig)


def _fig_to_array(fig) -> np.ndarray:
    fig.canvas.draw()
    # tostring_rgb removed in newer matplotlib; use buffer_rgba instead
    try:
        buf = fig.canvas.tostring_rgb()
        w, h = fig.canvas.get_width_height()
        return np.frombuffer(buf, dtype=np.uint8).reshape(h, w, 3)
    except AttributeError:
        buf = np.asarray(fig.canvas.buffer_rgba())
        return buf[:, :, :3]  # drop alpha channel


def _find(robots, robot_id):
    for r in robots:
        if r.id == robot_id:
            return r
    return None
