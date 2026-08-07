"""
metrics.py — Simulation Metric Collection and Reporting
=========================================================
Records all per-timestep and per-run statistics.
Outputs:
  - Per-timestep CSV log
  - Summary statistics CSV
  - Aggregated comparison table
"""

from __future__ import annotations
import csv
import os
import json
from typing import Dict, List, Optional, Any
import numpy as np
import pandas as pd
from scipy import stats

from .robot import State
from .environment import Cell


class MetricCollector:
    """
    Collects, stores, and exports all simulation metrics.
    Designed to have zero side-effects on robot behaviour.
    """

    def __init__(self, config, run_id: str = "run0"):
        self.config = config
        self.run_id = run_id
        self.records: List[Dict[str, Any]] = []
        self.rescue_events: List[Dict] = []
        self.death_events: List[Dict] = []

        # Cached merged map for coverage computation
        self._merged_map: Optional[np.ndarray] = None

    # ── Per-Timestep Recording ────────────────────────────────────────────────

    def record(self, timestep: int, robots, environment, comm_system):
        """Called every simulation timestep."""
        live = [r for r in robots if r.state != State.DEAD]
        dead = [r for r in robots if r.state == State.DEAD]

        # Merge all local maps
        H, W = environment.H, environment.W
        merged = np.zeros((H, W), dtype=np.int8)
        for r in robots:  # include dead (they may have seen things)
            merged = np.maximum(merged, r.local_map)
        self._merged_map = merged

        coverage = environment.explored_fraction(merged)
        victims_found = len(environment.victims_found)

        batteries = [r.battery.level for r in live] if live else [0.0]
        avg_bat = float(np.mean(batteries))
        min_bat = float(np.min(batteries))
        max_bat = float(np.max(batteries))
        std_bat = float(np.std(batteries))

        # Network metrics
        comm_system.build_graph(robots)
        base_ids = _get_base_ids(robots)
        conn_ratio = comm_system.connectivity_ratio(robots, base_ids)
        mdr = comm_system.message_delivery_ratio()
        num_components = len(list(comm_system.get_connected_components()))

        # State counts
        state_counts = _count_states(robots)

        rec = {
            "timestep": timestep,
            "run_id": self.run_id,
            # Coverage
            "coverage_fraction": coverage,
            "victims_found": victims_found,
            # Robot health
            "num_live": len(live),
            "num_dead": len(dead),
            "num_rescued": state_counts.get(State.RECOVERED, 0),
            # Battery
            "avg_battery": avg_bat,
            "min_battery": min_bat,
            "max_battery": max_bat,
            "std_battery": std_bat,
            # Network
            "connectivity_ratio": conn_ratio,
            "message_delivery_ratio": mdr,
            "num_components": num_components,
            "num_msgs_sent": comm_system.total_sent,
            "num_msgs_delivered": comm_system.total_delivered,
            "num_msgs_lost": comm_system.total_lost,
            # State counts
            "n_exploring": state_counts.get(State.EXPLORING, 0)
                         + state_counts.get(State.MOVING_TO_FRONTIER, 0),
            "n_relay": state_counts.get(State.RELAY_MODE, 0),
            "n_low_power": state_counts.get(State.LOW_POWER_HELP, 0),
            "n_helper_candidate": state_counts.get(State.HELPER_CANDIDATE, 0),
            "n_moving_to_rescue": state_counts.get(State.MOVING_TO_RESCUE, 0),
            "n_energy_transfer": state_counts.get(State.ENERGY_TRANSFER, 0),
            # Distance
            "total_distance": sum(r.distance_traveled for r in robots),
        }
        self.records.append(rec)

    def record_rescue_event(self, timestep: int, helper_id: int,
                             target_id: int, response_time: int,
                             energy_donated: float):
        self.rescue_events.append({
            "timestep": timestep,
            "run_id": self.run_id,
            "helper_id": helper_id,
            "target_id": target_id,
            "response_time_steps": response_time,
            "energy_donated": energy_donated,
        })

    def record_death(self, timestep: int, robot_id: int, cause: str):
        self.death_events.append({
            "timestep": timestep,
            "run_id": self.run_id,
            "robot_id": robot_id,
            "cause": cause,
        })

    # ── Summary Metrics ───────────────────────────────────────────────────────

    def summary(self, robots, environment, timestep: int) -> Dict[str, Any]:
        """Return a flat dict of summary statistics for this run."""
        if not self.records:
            return {}

        df = pd.DataFrame(self.records)
        final = self.records[-1]

        # Coverage before first death
        first_death_t = self._first_death_timestep()
        cov_before_death = df[df["timestep"] <= first_death_t]["coverage_fraction"].max() \
            if first_death_t else final["coverage_fraction"]

        # Rescue stats
        rescue_times = [e["response_time_steps"] for e in self.rescue_events]
        energy_donated = [e["energy_donated"] for e in self.rescue_events]

        total_explored = environment.explored_fraction(
            self._merged_map if self._merged_map is not None
            else np.zeros((environment.H, environment.W), dtype=np.int8)
        )

        return {
            "run_id": self.run_id,
            "policy": self.config.rescue_policy,
            "num_robots": self.config.num_robots,
            "comm_range": self.config.comm_range,
            "map_type": self.config.map_type,
            "random_seed": self.config.random_seed,
            # Final state
            "final_coverage": final["coverage_fraction"],
            "total_explored": total_explored,
            "victims_found": final["victims_found"],
            "total_victims": len(environment.victims),
            "num_dead": final["num_dead"],
            "num_rescued_events": len(self.rescue_events),
            "mission_completion_timestep": timestep,
            # Coverage quality
            "coverage_before_first_death": cov_before_death,
            "peak_coverage": df["coverage_fraction"].max(),
            # Battery
            "avg_battery_final": final["avg_battery"],
            "min_battery_final": final["min_battery"],
            "total_energy_donated": sum(r.total_energy_donated for r in robots),
            "total_energy_received": sum(r.total_energy_received for r in robots),
            "total_energy_consumed": sum(
                (self.config.battery_capacity - r.battery.level) for r in robots
            ),
            # Network
            "avg_connectivity": df["connectivity_ratio"].mean(),
            "min_connectivity": df["connectivity_ratio"].min(),
            "avg_message_delivery_ratio": df["message_delivery_ratio"].mean(),
            # Rescue timing
            "avg_rescue_response_time": float(np.mean(rescue_times)) if rescue_times else float("nan"),
            "max_rescue_response_time": float(np.max(rescue_times)) if rescue_times else float("nan"),
            "avg_energy_donated_per_rescue": float(np.mean(energy_donated)) if energy_donated else 0.0,
            # Travel
            "total_distance_traveled": sum(r.distance_traveled for r in robots),
            "avg_distance_per_robot": sum(r.distance_traveled for r in robots) / max(1, len(robots)),
        }

    # ── I/O ──────────────────────────────────────────────────────────────────

    def save_timeseries(self, output_dir: str):
        path = os.path.join(output_dir, f"timeseries_{self.run_id}.csv")
        os.makedirs(output_dir, exist_ok=True)
        if self.records:
            pd.DataFrame(self.records).to_csv(path, index=False)

    def save_rescue_events(self, output_dir: str):
        path = os.path.join(output_dir, f"rescue_events_{self.run_id}.csv")
        if self.rescue_events:
            pd.DataFrame(self.rescue_events).to_csv(path, index=False)

    def save_death_events(self, output_dir: str):
        path = os.path.join(output_dir, f"death_events_{self.run_id}.csv")
        if self.death_events:
            pd.DataFrame(self.death_events).to_csv(path, index=False)

    def get_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(self.records)

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _first_death_timestep(self) -> Optional[int]:
        for rec in self.records:
            if rec["num_dead"] > 0:
                return rec["timestep"]
        return None


# ── Multi-Run Aggregation ─────────────────────────────────────────────────────

class ExperimentAggregator:
    """Aggregates results from multiple seeds / policies."""

    def __init__(self):
        self.summaries: List[Dict] = []

    def add(self, summary: Dict):
        self.summaries.append(summary)

    def build_comparison_table(self) -> pd.DataFrame:
        """Return a policy × metric comparison DataFrame."""
        df = pd.DataFrame(self.summaries)
        if df.empty:
            return df

        key_metrics = [
            "final_coverage", "victims_found", "num_dead",
            "num_rescued_events", "avg_connectivity",
            "avg_message_delivery_ratio", "avg_rescue_response_time",
            "total_energy_donated", "total_distance_traveled",
        ]
        key_metrics = [m for m in key_metrics if m in df.columns]

        agg = df.groupby("policy")[key_metrics].agg(["mean", "std", "count"])
        agg.columns = ["_".join(c) for c in agg.columns]
        table = agg.reset_index()

        # Student-t 95% confidence intervals are appropriate for the relatively
        # small, independently seeded samples used by this simulator.
        for metric in key_metrics:
            mean = table[f"{metric}_mean"]
            std = table[f"{metric}_std"]
            count = table[f"{metric}_count"]
            critical = count.apply(
                lambda n: stats.t.ppf(0.975, n - 1) if n > 1 else np.nan
            )
            margin = critical * std / np.sqrt(count.where(count > 0, np.nan))
            lower = mean - margin
            upper = mean + margin
            if metric in {
                "final_coverage",
                "avg_connectivity",
                "avg_message_delivery_ratio",
            }:
                lower = lower.clip(lower=0.0)
                upper = upper.clip(upper=1.0)
            table[f"{metric}_ci95_low"] = lower
            table[f"{metric}_ci95_high"] = upper

        return table

    def save_comparison_table(self, output_dir: str):
        table = self.build_comparison_table()
        os.makedirs(output_dir, exist_ok=True)
        path = os.path.join(output_dir, "comparison_table.csv")
        table.to_csv(path, index=False)

        # Also save as a nicely formatted text table
        path_txt = os.path.join(output_dir, "comparison_table.txt")
        with open(path_txt, "w") as f:
            f.write("=" * 80 + "\n")
            f.write("SWARM RESCUE SIMULATION — METHOD COMPARISON TABLE\n")
            f.write("=" * 80 + "\n\n")
            f.write(table.to_string(index=False))
            f.write("\n")

    def save_all_summaries(self, output_dir: str):
        os.makedirs(output_dir, exist_ok=True)
        path = os.path.join(output_dir, "all_summaries.csv")
        pd.DataFrame(self.summaries).to_csv(path, index=False)

    def generate_text_report(self, output_dir: str) -> str:
        """Generate a human-readable experiment summary."""
        df = pd.DataFrame(self.summaries)
        if df.empty:
            return "No results to report."

        lines = []
        lines.append("=" * 70)
        lines.append("AUTOMATIC EXPERIMENT SUMMARY")
        lines.append("=" * 70)

        # Best policy by coverage
        if "final_coverage" in df.columns:
            by_cov = df.groupby("policy")["final_coverage"].mean()
            best_policy = by_cov.idxmax()
            best_cov = by_cov.max()
            baseline_cov = by_cov.get("no_rescue", by_cov.min())
            improvement = (best_cov - baseline_cov) / (baseline_cov + 1e-9) * 100
            lines.append(f"\nBest method by final coverage: {best_policy} "
                         f"({best_cov:.1%} coverage)")
            lines.append(f"  Improvement over no_rescue baseline: +{improvement:.1f}%")

        # Robot survival
        if "num_dead" in df.columns:
            by_dead = df.groupby("policy")["num_dead"].mean()
            lines.append("\nAverage robot deaths by policy:")
            for p, d in by_dead.items():
                lines.append(f"  {p:25s}: {d:.1f} deaths")

        # Rescue events
        if "num_rescued_events" in df.columns:
            by_resc = df.groupby("policy")["num_rescued_events"].mean()
            lines.append("\nAverage rescue events by policy:")
            for p, r in by_resc.items():
                lines.append(f"  {p:25s}: {r:.1f} rescues")

        # Conditions where method is useful
        lines.append("\nConditions where utility-based method is most useful:")
        lines.append("  - Large swarms (≥10 robots) with distributed energy")
        lines.append("  - Environments with narrow corridors (relay importance high)")
        lines.append("  - Long missions requiring sustained coverage")
        lines.append("  - Heterogeneous battery levels")

        lines.append("\nLimitations of this simulation:")
        lines.append("  - Grid-based kinematics (no continuous physics)")
        lines.append("  - Simplified LOS sensing (no sensor noise)")
        lines.append("  - Energy transfer requires exact co-location of robots")
        lines.append("  - No hardware communication latency modelling")
        lines.append("  - Map sharing sends full local map (not compressed)")

        lines.append("\nSuggestions for paper improvement:")
        lines.append("  - Add sensor noise and false-positive obstacle detection")
        lines.append("  - Model realistic wireless channel (SINR-based)")
        lines.append("  - Use ROS 2 + Gazebo for physics-realistic validation")
        lines.append("  - Add heterogeneous robot capabilities")
        lines.append("  - Evaluate on real disaster floor plan datasets")

        report = "\n".join(lines)
        path = os.path.join(output_dir, "experiment_summary.txt")
        os.makedirs(output_dir, exist_ok=True)
        with open(path, "w") as f:
            f.write(report)
        return report


# ── Helpers ───────────────────────────────────────────────────────────────────

def _count_states(robots) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for r in robots:
        counts[r.state] = counts.get(r.state, 0) + 1
    return counts


def _get_base_ids(robots) -> List[int]:
    return [r.id for r in robots if getattr(r, "is_base", False)] or [robots[0].id]
