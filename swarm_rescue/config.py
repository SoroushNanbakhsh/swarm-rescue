"""
config.py — Simulation Configuration
=====================================
All parameters for the swarm rescue simulation.
Load from YAML or use defaults programmatically.
"""

from __future__ import annotations
from dataclasses import dataclass, field, asdict
from typing import Optional
import yaml
import json
import os


@dataclass
class Config:
    # ── Environment ──────────────────────────────────────────────────────────
    map_width: int = 80
    map_height: int = 80
    obstacle_density: float = 0.18
    num_victims: int = 8
    num_bases: int = 1
    map_type: str = "disaster"      # "disaster" | "maze" | "open" | "random"

    # ── Robots ───────────────────────────────────────────────────────────────
    num_robots: int = 10
    robot_speed: int = 1            # cells per timestep

    # ── Communication ────────────────────────────────────────────────────────
    comm_range: float = 14.0        # cells
    msg_loss_prob: float = 0.03     # probability a direct-link message is dropped
    max_relay_hops: int = 6         # TTL for relayed messages
    bid_window: int = 20            # timesteps to collect bids before deciding

    # ── Sensing ──────────────────────────────────────────────────────────────
    sense_range: float = 5.0        # cells (line-of-sight radius)

    # ── Battery ──────────────────────────────────────────────────────────────
    battery_capacity: float = 1000.0
    move_energy_cost: float = 2.0       # per cell moved
    comm_energy_cost: float = 0.3       # per message sent
    sense_energy_cost: float = 0.1      # per timestep while sensing
    relay_energy_cost: float = 0.4      # per timestep in RELAY_MODE
    low_power_energy_cost: float = 0.15 # per timestep in LOW_POWER_HELP_MODE
    idle_energy_cost: float = 0.05      # per timestep standing still
    critical_battery_threshold: float = 150.0   # enter LOW_POWER_HELP_MODE
    helper_min_battery: float = 380.0           # minimum to offer help
    energy_transfer_amount: float = 280.0       # donated per rescue event
    energy_transfer_efficiency: float = 0.85    # fraction received by rescued robot
    energy_transfer_overhead: float = 25.0      # fixed overhead to helper
    energy_transfer_duration: int = 12          # timesteps for transfer

    # ── Helper Selection Weights (utility-based) ──────────────────────────────
    w_battery: float = 1.5          # own battery level (higher → more willing)
    w_distance: float = 2.0         # distance to target (higher → penalise far away)
    w_mission_cost: float = 0.5     # cost of abandoning current task
    w_energy_cost: float = 1.0      # estimated energy to travel+transfer
    w_relay_importance: float = 0.8 # how important target is as relay
    w_connectivity: float = 0.6     # connectivity benefit of rescuing

    # ── Battery Variance (stagger initial depletion for realistic scenarios) ─────
    battery_init_variance: float = 0.25  # each robot i starts at (1 - i/N * variance) * capacity

    # ── Exploration ───────────────────────────────────────────────────────────
    frontier_strategy: str = "nearest"  # "nearest" | "random" | "informative"
    replan_interval: int = 8
    map_share_interval: int = 15    # share local map with neighbours every N steps

    # ── Simulation ────────────────────────────────────────────────────────────
    max_timesteps: int = 2000
    random_seed: int = 42
    dt: float = 1.0

    # ── Rescue Policy ─────────────────────────────────────────────────────────
    rescue_policy: str = "utility"
    # Options: utility | nearest | highest_battery | random |
    #          no_rescue | return_to_base | oracle

    # ── Visualization ────────────────────────────────────────────────────────
    visualize: bool = False
    viz_interval: int = 10
    save_animation: bool = False
    animation_fps: int = 8
    animation_format: str = "gif"   # "gif" | "mp4"
    save_plots: bool = True
    output_dir: str = "results"

    # ── Experiment ────────────────────────────────────────────────────────────
    experiment_name: str = "default"

    # ── Derived (read-only) ──────────────────────────────────────────────────
    @property
    def map_area(self) -> int:
        return self.map_width * self.map_height

    # ── I/O ──────────────────────────────────────────────────────────────────
    @classmethod
    def from_yaml(cls, path: str) -> "Config":
        with open(path) as f:
            data = yaml.safe_load(f) or {}
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})

    @classmethod
    def from_dict(cls, d: dict) -> "Config":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})

    def to_yaml(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        with open(path, "w") as f:
            yaml.dump(asdict(self), f, default_flow_style=False)

    def to_dict(self) -> dict:
        return asdict(self)

    def copy(self, **overrides) -> "Config":
        d = asdict(self)
        d.update(overrides)
        return Config.from_dict(d)
