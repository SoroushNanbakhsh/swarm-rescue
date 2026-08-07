"""
simulation.py — Core Simulation Engine
========================================
Orchestrates one complete simulation run:
  - Environment + Robot initialisation
  - Per-timestep loop (sense → communicate → update → act)
  - Metric recording
  - Optional visualisation / animation
"""

from __future__ import annotations
import os
import random
import time
from typing import Dict, List, Optional, Tuple
import numpy as np

from .config import Config
from .environment import Environment, Cell
from .communication import CommunicationSystem
from .robot import Robot, State
from .rescue_policy import get_policy
from .metrics import MetricCollector
from .visualization import (SimulationRenderer, AnimationBuilder,
                            save_final_map, plot_results)
from .planner import merge_maps


class Simulation:
    """
    Runs one complete simulation episode.
    """

    def __init__(self, config: Config, run_id: str = "run0",
                 seed: Optional[int] = None):
        self.config = config
        self.run_id = run_id
        self.seed = seed if seed is not None else config.random_seed
        self.timestep = 0

        # Seeded RNG
        self.rng = random.Random(self.seed)
        self.np_rng = np.random.default_rng(self.seed)

        # Build environment
        self.environment = Environment(config, seed=self.seed)

        # Global robot list (shared reference used only by oracle policy)
        self.robots: List[Robot] = []

        # Build rescue policy (may reference self.robots for oracle)
        self.policy_fn = get_policy(
            config.rescue_policy, config,
            global_robots_ref=self.robots,
        )

        # Spawn robots
        self._spawn_robots()

        # Communication system
        self.comm = CommunicationSystem(config)

        # Metrics
        self.metrics = MetricCollector(config, run_id=run_id)

        # Visualisation
        self.renderer: Optional[SimulationRenderer] = None
        self.animator: Optional[AnimationBuilder] = None
        if config.visualize or config.save_animation:
            self.animator = AnimationBuilder(config, self.environment)

        # Return-to-base tracking (for return_to_base policy)
        self._setup_return_to_base()

        # Event tracking for rescue response time
        self._help_request_times: Dict[int, int] = {}   # robot_id → timestep of first request
        self._prev_rescue_counts: Dict[int, int] = {}   # robot_id → rescue_events count last step

    # ── Initialisation ────────────────────────────────────────────────────────

    def _spawn_robots(self):
        """Place robots at / near base station(s)."""
        base_pos = self.environment.bases[0] if self.environment.bases else (2, 2)
        H, W = self.config.map_height, self.config.map_width
        positions = _scatter_around(base_pos, self.config.num_robots, H, W,
                                    self.environment, self.rng)
        N = max(self.config.num_robots, 1)
        variance = getattr(self.config, "battery_init_variance", 0.0)
        for i, pos in enumerate(positions):
            r = Robot(
                robot_id=i,
                start_pos=pos,
                config=self.config,
                rescue_policy_fn=self.policy_fn,
                rng=random.Random(self.seed + i * 31 + 7),
                is_base_robot=(i == 0),
            )
            r.base_pos = base_pos
            # Stagger initial battery so robots deplete at different times
            if variance > 0.0:
                frac = 1.0 - (i / N) * variance
                r.battery.level = self.config.battery_capacity * frac
            # Seed local map with base cell
            r.local_map[base_pos[0], base_pos[1]] = Cell.BASE
            self.robots.append(r)

    def _setup_return_to_base(self):
        """Override low-power behaviour for return-to-base policy."""
        if self.config.rescue_policy == "return_to_base":
            # Monkey-patch _enter_low_power to navigate home instead
            base_pos = self.environment.bases[0] if self.environment.bases else (2, 2)

            def _return_to_base(robot_self):
                from .robot import State as S
                robot_self.path = []
                robot_self.current_frontier = None
                robot_self._transition(S.MOVING_TO_RESCUE)   # reuse moving state
                robot_self.rescue_target_pos = base_pos
                robot_self.rescue_target_id = -1              # sentinel

            for r in self.robots:
                r._enter_low_power = lambda robot_self=r: _return_to_base(robot_self)

    # ── Main Loop ─────────────────────────────────────────────────────────────

    def run(self) -> MetricCollector:
        """Execute simulation for max_timesteps and return metric collector."""
        config = self.config
        t_start = time.time()

        for t in range(config.max_timesteps):
            self.timestep = t

            # 1. Sense
            for r in self.robots:
                r.sense(self.environment)

            # 2. Deliver messages
            self.comm.deliver_messages(self.robots, t)
            self.comm.build_graph(self.robots)

            # 3. Process messages + FSM update + act
            # Pass robots list to each robot for coordination
            for r in self.robots:
                r.process_messages(t)

            # Inject robots list into policy calls
            # (The policy_fn receives robots from Robot.update via _consider_helping)
            for r in self.robots:
                # Temporarily attach robots list for policy resolution
                r._current_robots = self.robots

            for r in self.robots:
                r.update(self.robots, self.environment, t)

            # 4. Track events
            self._track_events(t)

            # 5. Record metrics
            if t % 1 == 0:   # every timestep
                self.metrics.record(t, self.robots, self.environment, self.comm)

            # 6. Visualise
            if (config.visualize or config.save_animation) and \
               t % config.viz_interval == 0 and self.animator:
                merged = _build_merged_map(self.robots,
                                           config.map_height, config.map_width)
                self.animator.capture(t, self.robots, self.comm, merged)

            # 7. Early termination
            if self._all_dead():
                print(f"  All robots dead at t={t}.")
                break
            if self._mission_complete():
                print(f"  Mission complete at t={t}.")
                break

        elapsed = time.time() - t_start
        print(f"  Run {self.run_id} finished in {elapsed:.1f}s ({t+1} steps).")

        # Save outputs
        self._save_outputs()
        return self.metrics

    # ── Event Tracking ────────────────────────────────────────────────────────

    def _track_events(self, timestep: int):
        """Record rescue events and death events."""
        for r in self.robots:
            # Track first help request time
            if r.state == State.LOW_POWER_HELP and r.id not in self._help_request_times:
                self._help_request_times[r.id] = timestep

            # Detect rescue completion — counter-based (robust to same-timestep state churn)
            prev_count = self._prev_rescue_counts.get(r.id, 0)
            if r.rescue_events > prev_count:
                for _ in range(r.rescue_events - prev_count):
                    req_time = self._help_request_times.get(r.id, timestep)
                    response_time = timestep - req_time
                    self.metrics.record_rescue_event(
                        timestep,
                        helper_id=getattr(r, "rescue_helper_id", -1),
                        target_id=r.id,
                        response_time=response_time,
                        energy_donated=self.config.energy_transfer_amount,
                    )
                self._prev_rescue_counts[r.id] = r.rescue_events

            # Detect death
            if r.state == State.DEAD and r.prev_state != State.DEAD:
                self.metrics.record_death(timestep, r.id, "battery_depleted")

    # ── Termination Conditions ────────────────────────────────────────────────

    def _all_dead(self) -> bool:
        return all(r.state == State.DEAD for r in self.robots)

    def _mission_complete(self) -> bool:
        """Mission complete = all explorable area covered or all victims found."""
        all_victims_found = len(self.environment.victims_found) == len(self.environment.victims)
        return all_victims_found and len(self.environment.victims) > 0

    # ── Outputs ───────────────────────────────────────────────────────────────

    def _save_outputs(self):
        cfg = self.config
        out = os.path.join(cfg.output_dir, cfg.experiment_name, self.run_id)
        os.makedirs(out, exist_ok=True)

        # Save config
        cfg.to_yaml(os.path.join(out, "config.yaml"))

        # Save timeseries
        self.metrics.save_timeseries(out)
        self.metrics.save_rescue_events(out)
        self.metrics.save_death_events(out)

        # Save animation
        if cfg.save_animation and self.animator and self.animator.frames:
            self.animator.save(out, filename="simulation_animation")

        # Save final map snapshot
        if cfg.save_plots:
            merged = _build_merged_map(self.robots, cfg.map_height, cfg.map_width)
            save_final_map(self.environment, merged, self.robots, out)


# ── Utility Functions ─────────────────────────────────────────────────────────

def _scatter_around(
    center: Tuple[int, int],
    n: int,
    H: int, W: int,
    environment,
    rng: random.Random,
) -> List[Tuple[int, int]]:
    """Place n robots in free cells near center."""
    positions = []
    attempts = 0
    radius = 1
    while len(positions) < n and attempts < 2000:
        dr = rng.randint(-radius, radius)
        dc = rng.randint(-radius, radius)
        nr, nc = center[0] + dr, center[1] + dc
        if environment.is_free(nr, nc) and (nr, nc) not in positions:
            positions.append((nr, nc))
        attempts += 1
        if attempts % 100 == 0:
            radius += 2
    # Fallback: any free cell
    if len(positions) < n:
        free = [(r, c) for r in range(H) for c in range(W)
                if environment.is_free(r, c) and (r, c) not in positions]
        rng.shuffle(free)
        positions.extend(free[:n - len(positions)])
    return positions[:n]


def _build_merged_map(robots, H: int, W: int) -> np.ndarray:
    merged = np.zeros((H, W), dtype=np.int8)
    for r in robots:
        merged = np.maximum(merged, r.local_map)
    return merged
