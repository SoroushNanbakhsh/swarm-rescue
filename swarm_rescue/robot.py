"""
robot.py — Robot Agent with Full 9-State FSM
=============================================
Each robot is entirely autonomous. It makes decisions using only:
  - Its own sensor readings
  - Messages in its inbox (from nearby robots)
  - Its local map

No global state is ever accessed during normal decision-making.
Global state is only visible to the Simulation object for logging/viz.
"""

from __future__ import annotations
import math
import random
from typing import Any, Dict, List, Optional, Set, Tuple
import numpy as np

from .environment import Cell
from .communication import Message, MsgType
from .planner import astar, find_frontiers, select_frontier


# ── Robot States ──────────────────────────────────────────────────────────────

class State:
    EXPLORING          = "EXPLORING"
    MOVING_TO_FRONTIER = "MOVING_TO_FRONTIER"
    RELAY_MODE         = "RELAY_MODE"
    LOW_POWER_HELP     = "LOW_POWER_HELP_MODE"
    HELPER_CANDIDATE   = "HELPER_CANDIDATE"
    MOVING_TO_RESCUE   = "MOVING_TO_RESCUE"
    ENERGY_TRANSFER    = "ENERGY_TRANSFER"
    RECOVERED          = "RECOVERED"
    DEAD               = "DEAD"


# ── Battery Model ─────────────────────────────────────────────────────────────

class Battery:
    def __init__(self, capacity: float):
        self.capacity = capacity
        self.level = capacity

    @property
    def fraction(self) -> float:
        return max(0.0, self.level / self.capacity)

    def consume(self, amount: float):
        self.level = max(0.0, self.level - amount)

    def charge(self, amount: float):
        self.level = min(self.capacity, self.level + amount)

    def is_critical(self, threshold: float) -> bool:
        return self.level <= threshold

    def is_dead(self) -> bool:
        return self.level <= 0.0


# ── Robot ─────────────────────────────────────────────────────────────────────

class Robot:
    """
    Autonomous rescue robot with decentralised decision-making.
    """

    def __init__(
        self,
        robot_id: int,
        start_pos: Tuple[int, int],
        config,
        rescue_policy_fn,          # callable(robot, robots) → None
        rng: Optional[random.Random] = None,
        is_base_robot: bool = False,
    ):
        self.id = robot_id
        self.pos = start_pos          # (row, col)
        self.state = State.EXPLORING
        self.prev_state = State.EXPLORING

        self.config = config
        self.rescue_policy_fn = rescue_policy_fn
        self.rng = rng or random.Random(config.random_seed + robot_id * 17)
        self.is_base = is_base_robot

        # Battery
        self.battery = Battery(config.battery_capacity)

        # Local map (H × W), initialised to UNKNOWN
        H, W = config.map_height, config.map_width
        self.local_map: np.ndarray = np.zeros((H, W), dtype=np.int8)
        # Mark start position as free
        self.local_map[start_pos[0], start_pos[1]] = Cell.FREE

        # Communication
        self.inbox: List[Message] = []
        self.outbox: List[Message] = []
        self.seen_msg_ids: Set[str] = set()   # deduplication

        # Navigation
        self.path: List[Tuple[int, int]] = []
        self.current_frontier: Optional[Tuple[int, int]] = None
        self.replan_timer: int = 0
        self.map_share_timer: int = 0

        # Rescue / helper state
        self.rescue_target_id: Optional[int] = None
        self.rescue_target_pos: Optional[Tuple[int, int]] = None
        self.bid_start_time: int = -1
        self.received_bids: Dict[int, float] = {}   # robot_id → score
        self.my_bid_score: float = -1.0
        self.help_accepted_by: Optional[int] = None  # ID of confirmed helper

        # Help-request broadcast
        self.help_broadcast_timer: int = 0
        self.HELP_BROADCAST_INTERVAL = 25

        # Energy transfer
        self.transfer_timer: int = 0
        self.transfer_role: str = ""   # "donor" | "recipient"

        # Return-to-base path (for return_to_base policy)
        self.base_pos: Optional[Tuple[int, int]] = None

        # Tracking metrics
        self.distance_traveled: float = 0.0
        self.victims_found: List[Tuple[int, int]] = []
        self.rescue_events: int = 0      # times rescued (as recipient)
        self.helper_events: int = 0      # times acted as helper (as donor)
        self.rescue_helper_id: int = -1  # ID of robot that last rescued this robot
        self.timesteps_alive: int = 0
        self.total_energy_donated: float = 0.0
        self.total_energy_received: float = 0.0

        # Neighbours observed this step (set by communication system)
        self._last_neighbours: List[int] = []

    # ─────────────────────────────────────────────────────────────────────────
    # Public API called by Simulation each timestep (in order)
    # ─────────────────────────────────────────────────────────────────────────

    def sense(self, environment):
        """Update local map from sensor readings."""
        if self.state == State.DEAD:
            return
        visible = environment.get_visible_cells(self.pos[0], self.pos[1],
                                                self.config.sense_range)
        for (nr, nc, cell_type) in visible:
            # Don't overwrite known obstacles with free (LOS can be wrong at edges)
            old = self.local_map[nr, nc]
            if cell_type == Cell.OBSTACLE:
                self.local_map[nr, nc] = Cell.OBSTACLE
            elif old == Cell.UNKNOWN:
                self.local_map[nr, nc] = cell_type
            elif old == Cell.FREE and cell_type == Cell.VICTIM:
                self.local_map[nr, nc] = Cell.VICTIM
            # Detect victims
            if cell_type == Cell.VICTIM and (nr, nc) not in self.victims_found:
                self.victims_found.append((nr, nc))
                environment.mark_victim_found(nr, nc)

        # Energy cost of sensing
        self.battery.consume(self.config.sense_energy_cost)

    def process_messages(self, timestep: int):
        """Process all messages in inbox and update local state."""
        if self.state == State.DEAD:
            self.inbox.clear()
            return

        for msg in self.inbox:
            if msg.msg_id in self.seen_msg_ids:
                continue
            self.seen_msg_ids.add(msg.msg_id)
            self._handle_message(msg, timestep)

        self.inbox.clear()
        # Dedup set size cap
        if len(self.seen_msg_ids) > 4000:
            self.seen_msg_ids = set(list(self.seen_msg_ids)[-2000:])

    def update(self, robots: List["Robot"], environment, timestep: int):
        """
        Main per-step update: FSM transitions + planning + action execution.
        """
        if self.state == State.DEAD:
            return

        self.timesteps_alive += 1
        self._update_fsm(robots, environment, timestep)
        self._plan_and_act(robots, environment, timestep)
        self._broadcast_periodic(robots, timestep)
        self._check_death()

    # ─────────────────────────────────────────────────────────────────────────
    # FSM Transitions
    # ─────────────────────────────────────────────────────────────────────────

    def _update_fsm(self, robots, environment, timestep: int):
        s = self.state
        cfg = self.config

        # ── DEAD check ──────────────────────────────────────────────────────
        if self.battery.is_dead():
            self._transition(State.DEAD)
            return

        # ── Low-battery trigger ─────────────────────────────────────────────
        if s not in (State.DEAD, State.LOW_POWER_HELP, State.ENERGY_TRANSFER,
                     State.RECOVERED):
            if self.battery.is_critical(cfg.critical_battery_threshold):
                self._enter_low_power()
                return

        # ── Per-state transitions ────────────────────────────────────────────

        if s == State.LOW_POWER_HELP:
            # Stay until helper arrives or battery dies
            pass

        elif s == State.HELPER_CANDIDATE:
            # Wait for bid window to close
            if timestep - self.bid_start_time >= cfg.bid_window:
                self._resolve_bid(robots, timestep)

        elif s == State.MOVING_TO_RESCUE:
            # Check if we've arrived at (or adjacent to) target
            if self.rescue_target_pos and _adjacent_or_same(self.pos, self.rescue_target_pos):
                self._start_energy_transfer(robots)
            elif self.rescue_target_id is not None:
                # Update target position from messages (target might have moved slightly)
                target = _find_robot(robots, self.rescue_target_id)
                if target is None or target.state == State.DEAD:
                    # Target died; abort rescue
                    self._abort_rescue()
                elif target.state not in (State.LOW_POWER_HELP, State.ENERGY_TRANSFER):
                    # Target recovered on its own
                    self._abort_rescue()
                else:
                    self.rescue_target_pos = target.pos

        elif s == State.ENERGY_TRANSFER:
            self.transfer_timer += 1
            if self.transfer_timer >= cfg.energy_transfer_duration:
                self._complete_energy_transfer(robots)

        elif s == State.RECOVERED:
            # After 1 step, decide what to do next
            self._decide_post_recovery()

        elif s == State.RELAY_MODE:
            # Periodically check if new frontiers appeared (via map updates from neighbours)
            if timestep % 20 == self.id % 20:
                from .planner import find_frontiers
                if find_frontiers(self.local_map):
                    self._transition(State.EXPLORING)

        elif s == State.EXPLORING:
            self.replan_timer += 1
            if self.replan_timer >= cfg.replan_interval or not self.path:
                self._replan_exploration(environment, robots)

        elif s == State.MOVING_TO_FRONTIER:
            if not self.path:
                self._transition(State.EXPLORING)

    # ─────────────────────────────────────────────────────────────────────────
    # Planning and Action
    # ─────────────────────────────────────────────────────────────────────────

    def _plan_and_act(self, robots, environment, timestep: int):
        s = self.state

        if s == State.DEAD:
            return

        elif s == State.LOW_POWER_HELP:
            # Stationary; broadcast help; relay messages; minimal energy use
            self.battery.consume(self.config.low_power_energy_cost)
            self.help_broadcast_timer += 1
            if self.help_broadcast_timer >= self.HELP_BROADCAST_INTERVAL:
                self._broadcast_help_request(timestep)
                self.help_broadcast_timer = 0

        elif s == State.RELAY_MODE:
            self.battery.consume(self.config.relay_energy_cost)
            # (transition back to EXPLORING handled in _update_fsm)

        elif s == State.HELPER_CANDIDATE:
            # Idle while waiting for bid window
            self.battery.consume(self.config.idle_energy_cost)

        elif s == State.MOVING_TO_RESCUE:
            self._move_toward(self.rescue_target_pos, robots, environment)

        elif s == State.ENERGY_TRANSFER:
            self.battery.consume(self.config.idle_energy_cost)

        elif s == State.EXPLORING:
            self._replan_exploration(environment, robots)
            self._move_step(robots, environment)

        elif s == State.MOVING_TO_FRONTIER:
            self._move_step(robots, environment)
            if not self.path:
                self._transition(State.EXPLORING)

        elif s == State.RECOVERED:
            self.battery.consume(self.config.idle_energy_cost)

        # Periodic map sharing
        self.map_share_timer += 1
        if self.map_share_timer >= self.config.map_share_interval:
            self._share_map()
            self.map_share_timer = 0

    # ─────────────────────────────────────────────────────────────────────────
    # Movement
    # ─────────────────────────────────────────────────────────────────────────

    def _move_step(self, robots, environment):
        """Execute one step along the current path."""
        if not self.path:
            return
        next_pos = self.path[0]
        # Collision avoidance: skip step if occupied, UNLESS we're the rescuer
        # heading to rescue target (we need to land on that cell).
        rescuing = (self.state == State.MOVING_TO_RESCUE and
                    next_pos == self.rescue_target_pos)
        if not rescuing:
            occupied = {r.pos for r in robots
                        if r.id != self.id and r.state != State.DEAD}
            if next_pos in occupied:
                return  # wait
        if environment.is_obstacle(next_pos[0], next_pos[1]):
            self.path = []
            return
        self.path.pop(0)
        self._do_move(next_pos)

    def _move_toward(self, target: Optional[Tuple[int, int]], robots, environment):
        """Replan and move toward a target position."""
        if target is None:
            return
        if self.pos == target:
            return
        if not self.path or self.path[-1] != target:
            occupied = {r.pos for r in robots if r.id != self.id and r.state != State.DEAD}
            # Never treat the rescue target cell as an obstacle/soft-obstacle
            occupied.discard(target)
            self.path = astar(self.local_map, self.pos, target,
                              other_robot_positions=occupied)
            if not self.path:
                # Try BFS as fallback
                from .planner import bfs_path
                self.path = bfs_path(self.local_map, self.pos, target)
        self._move_step(robots, environment)

    def _do_move(self, new_pos: Tuple[int, int]):
        dr = abs(new_pos[0] - self.pos[0])
        dc = abs(new_pos[1] - self.pos[1])
        dist = math.sqrt(dr*dr + dc*dc)
        self.distance_traveled += dist
        self.battery.consume(self.config.move_energy_cost * dist)
        self.pos = new_pos
        # Mark new position as known
        if self.local_map[new_pos[0], new_pos[1]] == Cell.UNKNOWN:
            self.local_map[new_pos[0], new_pos[1]] = Cell.FREE

    # ─────────────────────────────────────────────────────────────────────────
    # Exploration
    # ─────────────────────────────────────────────────────────────────────────

    def _replan_exploration(self, environment, robots):
        self.replan_timer = 0
        frontiers = find_frontiers(self.local_map)
        if not frontiers:
            # No frontiers — switch to relay mode
            self._transition(State.RELAY_MODE)
            return

        # Soft coordination: avoid frontiers claimed by nearby robots
        reserved: Set[Tuple[int,int]] = set()
        for r in robots:
            if r.id != self.id and r.current_frontier is not None:
                reserved.add(r.current_frontier)

        frontier = select_frontier(
            frontiers, self.pos, self.local_map,
            strategy=self.config.frontier_strategy,
            rng=self.rng,
            reserved=reserved,
        )
        if frontier is None:
            frontier = select_frontier(frontiers, self.pos, self.local_map,
                                       strategy="nearest")
        if frontier is None:
            self._transition(State.RELAY_MODE)
            return

        self.current_frontier = frontier
        occupied = {r.pos for r in robots if r.id != self.id and r.state != State.DEAD}
        path = astar(self.local_map, self.pos, frontier,
                     other_robot_positions=occupied)
        if not path:
            from .planner import bfs_path
            path = bfs_path(self.local_map, self.pos, frontier)

        if path:
            self.path = path
            self._transition(State.MOVING_TO_FRONTIER)
        else:
            self.current_frontier = None

    # ─────────────────────────────────────────────────────────────────────────
    # Low-Power / Help
    # ─────────────────────────────────────────────────────────────────────────

    def _enter_low_power(self):
        self.path = []
        self.current_frontier = None
        self._transition(State.LOW_POWER_HELP)
        self.help_broadcast_timer = self.HELP_BROADCAST_INTERVAL  # broadcast immediately
        self.received_bids.clear()
        self.help_accepted_by = None

    def _broadcast_help_request(self, timestep: int):
        """Broadcast HELP_REQUEST to nearby robots."""
        msg = Message(
            msg_type=MsgType.HELP_REQUEST,
            sender_id=self.id,
            data={
                "robot_id": self.id,
                "pos": self.pos,
                "battery": self.battery.level,
                "map_size": int(np.sum(self.local_map != Cell.UNKNOWN)),
                "timestamp": timestep,
            },
            timestamp=timestep,
            ttl=self.config.max_relay_hops,
        )
        self._send(msg)

    # ─────────────────────────────────────────────────────────────────────────
    # Helper Selection (Decentralised Bidding)
    # ─────────────────────────────────────────────────────────────────────────

    def _consider_helping(self, msg: Message, robots, timestep: int):
        """Decide whether to enter HELPER_CANDIDATE for a HELP_REQUEST."""
        # Use globally attached robots list when available (injected by Simulation)
        live_robots = getattr(self, "_current_robots", robots)
        self.rescue_policy_fn(self, msg, live_robots, timestep)

    def _submit_bid(self, target_id: int, target_pos: Tuple[int,int],
                    score: float, timestep: int):
        """Enter candidate state and broadcast bid."""
        self.rescue_target_id = target_id
        self.rescue_target_pos = target_pos
        self.my_bid_score = score
        self.bid_start_time = timestep
        self.received_bids = {self.id: score}
        self._transition(State.HELPER_CANDIDATE)

        bid_msg = Message(
            msg_type=MsgType.HELP_BID,
            sender_id=self.id,
            data={
                "bidder_id": self.id,
                "target_id": target_id,
                "score": score,
                "timestamp": timestep,
            },
            timestamp=timestep,
            ttl=self.config.max_relay_hops,
        )
        self._send(bid_msg)
        self.battery.consume(self.config.comm_energy_cost)

    def _resolve_bid(self, robots, timestep: int):
        """After bid window, determine if this robot wins."""
        if not self.received_bids:
            self._abort_rescue()
            return

        # Winner = robot with highest score
        winner_id = max(self.received_bids, key=lambda k: self.received_bids[k])

        if winner_id == self.id:
            # I win — accept rescue
            self._transition(State.MOVING_TO_RESCUE)
            self.path = []  # will replan in _move_toward
            accept_msg = Message(
                msg_type=MsgType.HELP_ACCEPT,
                sender_id=self.id,
                data={
                    "helper_id": self.id,
                    "target_id": self.rescue_target_id,
                    "timestamp": timestep,
                },
                timestamp=timestep,
                ttl=self.config.max_relay_hops,
            )
            self._send(accept_msg)
            self.helper_events += 1
        else:
            # I lose — withdraw
            self._abort_rescue()
            reject_msg = Message(
                msg_type=MsgType.HELP_REJECT,
                sender_id=self.id,
                data={
                    "bidder_id": self.id,
                    "target_id": self.rescue_target_id,
                    "timestamp": timestep,
                },
                timestamp=timestep,
            )
            self._send(reject_msg)

    def _abort_rescue(self):
        """Return from helper candidate to exploring."""
        self.rescue_target_id = None
        self.rescue_target_pos = None
        self.received_bids.clear()
        self.my_bid_score = -1.0
        self.path = []
        self._transition(State.EXPLORING)

    # ─────────────────────────────────────────────────────────────────────────
    # Energy Transfer
    # ─────────────────────────────────────────────────────────────────────────

    def _start_energy_transfer(self, robots):
        """Helper arrived; initiate energy transfer with target."""
        target = _find_robot(robots, self.rescue_target_id)
        if target is None or target.state == State.DEAD:
            self._abort_rescue()
            return

        self.transfer_timer = 0
        self.transfer_role = "donor"
        self._transition(State.ENERGY_TRANSFER)

        # Tell target
        target.transfer_timer = 0
        target.transfer_role = "recipient"
        if target.state == State.LOW_POWER_HELP:
            target._transition(State.ENERGY_TRANSFER)

        start_msg = Message(
            msg_type=MsgType.ENERGY_TRANSFER_STARTED,
            sender_id=self.id,
            data={
                "donor_id": self.id,
                "recipient_id": self.rescue_target_id,
            },
            timestamp=self.transfer_timer,
        )
        self._send(start_msg)

    def _complete_energy_transfer(self, robots):
        """Transfer energy and transition both robots."""
        cfg = self.config
        if self.transfer_role == "donor":
            donated = cfg.energy_transfer_amount
            self.battery.consume(donated + cfg.energy_transfer_overhead)
            self.total_energy_donated += donated
            # Apply to recipient
            target = _find_robot(robots, self.rescue_target_id)
            if target is not None and not target.battery.is_dead():
                received = donated * cfg.energy_transfer_efficiency
                target.battery.charge(received)
                target.total_energy_received += received
                target.rescue_events += 1
                target.rescue_helper_id = self.id  # record who rescued
                target._transition(State.RECOVERED)
            # Done message
            done_msg = Message(
                msg_type=MsgType.ENERGY_TRANSFER_DONE,
                sender_id=self.id,
                data={
                    "donor_id": self.id,
                    "recipient_id": self.rescue_target_id,
                    "donated": donated,
                },
                timestamp=0,
                ttl=self.config.max_relay_hops,
            )
            self._send(done_msg)
            # Helper returns to exploring
            self.rescue_target_id = None
            self.rescue_target_pos = None
            self.path = []
            self._transition(State.EXPLORING)

        elif self.transfer_role == "recipient":
            # Recovery handled by donor; just wait for state change
            pass

    def _decide_post_recovery(self):
        """After being rescued, decide next state."""
        cfg = self.config
        if self.battery.level > cfg.critical_battery_threshold * 2.5:
            self.path = []
            self._transition(State.EXPLORING)
        else:
            self._transition(State.RELAY_MODE)

    # ─────────────────────────────────────────────────────────────────────────
    # Message Handling
    # ─────────────────────────────────────────────────────────────────────────

    def _handle_message(self, msg: Message, timestep: int):
        mt = msg.msg_type

        if mt == MsgType.HELP_REQUEST:
            if self.state not in (State.DEAD, State.LOW_POWER_HELP,
                                   State.ENERGY_TRANSFER, State.MOVING_TO_RESCUE,
                                   State.HELPER_CANDIDATE):
                # Robots list injected by Simulation; empty list is safe fallback
                self._consider_helping(msg, getattr(self, "_current_robots", []), timestep)

        elif mt == MsgType.HELP_BID:
            # Collect bids if we're a candidate for the same target
            if (self.state == State.HELPER_CANDIDATE and
                    msg.data.get("target_id") == self.rescue_target_id):
                bidder = msg.data["bidder_id"]
                score = msg.data["score"]
                # Keep highest score per bidder
                if bidder not in self.received_bids or score > self.received_bids[bidder]:
                    self.received_bids[bidder] = score

        elif mt == MsgType.HELP_ACCEPT:
            # Another robot accepted rescue for a target I might be bidding on
            if (self.state == State.HELPER_CANDIDATE and
                    msg.data.get("target_id") == self.rescue_target_id and
                    msg.data.get("helper_id") != self.id):
                self._abort_rescue()
            # Target robot: record helper
            if msg.data.get("target_id") == self.id:
                self.help_accepted_by = msg.data.get("helper_id")

        elif mt == MsgType.MAP_UPDATE:
            rows = msg.data.get("rows")
            cols = msg.data.get("cols")
            vals = msg.data.get("vals")
            if rows is not None and cols is not None and vals is not None:
                H = msg.data.get("H", self.local_map.shape[0])
                W = msg.data.get("W", self.local_map.shape[1])
                # Apply sparse update
                for r, c, v in zip(rows, cols, vals):
                    if 0 <= r < self.local_map.shape[0] and 0 <= c < self.local_map.shape[1]:
                        old = self.local_map[r, c]
                        # Prefer known > unknown; obstacles > free; victims preserved
                        if old == Cell.UNKNOWN and v != Cell.UNKNOWN:
                            self.local_map[r, c] = v
                        elif v == Cell.OBSTACLE:
                            self.local_map[r, c] = Cell.OBSTACLE
                        elif v == Cell.VICTIM and old == Cell.FREE:
                            self.local_map[r, c] = Cell.VICTIM

        elif mt == MsgType.ENERGY_TRANSFER_DONE:
            pass  # handled by donor directly

        elif mt == MsgType.HELLO:
            pass  # Neighbour awareness (handled by comm system)

        elif mt == MsgType.RESCUE_STARTED:
            # If I'm the target and another robot is coming, note it
            if msg.data.get("target_id") == self.id:
                self.help_accepted_by = msg.data.get("helper_id")

    # ─────────────────────────────────────────────────────────────────────────
    # Periodic Broadcasts
    # ─────────────────────────────────────────────────────────────────────────

    def _broadcast_periodic(self, robots, timestep: int):
        """Send HELLO every N steps."""
        if timestep % 20 == self.id % 20:
            hello = Message(
                msg_type=MsgType.HELLO,
                sender_id=self.id,
                data={
                    "pos": self.pos,
                    "battery": self.battery.level,
                    "state": self.state,
                },
                timestamp=timestep,
                ttl=1,   # HELLO is direct only
            )
            self._send(hello)
            self.battery.consume(self.config.comm_energy_cost * 0.5)

    def _share_map(self):
        """Share only the non-UNKNOWN cells (sparse encoding) with neighbours."""
        import numpy as np
        rows, cols = np.where(self.local_map != Cell.UNKNOWN)
        if len(rows) == 0:
            return
        vals = self.local_map[rows, cols].tolist()
        msg = Message(
            msg_type=MsgType.MAP_UPDATE,
            sender_id=self.id,
            data={
                "rows": rows.tolist(),
                "cols": cols.tolist(),
                "vals": vals,
                "H": self.local_map.shape[0],
                "W": self.local_map.shape[1],
            },
            timestamp=0,
            ttl=2,
        )
        self._send(msg)
        self.battery.consume(self.config.comm_energy_cost)

    # ─────────────────────────────────────────────────────────────────────────
    # Utility Helpers
    # ─────────────────────────────────────────────────────────────────────────

    def _send(self, msg: Message):
        self.outbox.append(msg)

    def _transition(self, new_state: str):
        self.prev_state = self.state
        self.state = new_state

    def _check_death(self):
        if self.battery.is_dead() and self.state != State.DEAD:
            self._transition(State.DEAD)

    def dist_to(self, other_pos: Tuple[int,int]) -> float:
        return math.sqrt((self.pos[0]-other_pos[0])**2 +
                         (self.pos[1]-other_pos[1])**2)

    def compute_utility_score(self, target_battery: float, target_pos: Tuple[int,int],
                               target_map_coverage: float, cfg) -> float:
        """
        Utility score for rescuing target robot.
        Higher score → better candidate helper.

        Score = w_battery * Battery_i
               - w_distance * Distance
               - w_mission_cost * MissionCost
               - w_energy_cost * EstEnergyCost
               + w_relay_importance * RelayImportance
               + w_connectivity * ConnectivityBenefit
        """
        distance = self.dist_to(target_pos)
        battery_score = (self.battery.level / cfg.battery_capacity) * 100.0
        dist_penalty = distance
        mission_cost = 10.0 if self.state == State.MOVING_TO_FRONTIER else 3.0
        est_energy_cost = (distance * cfg.move_energy_cost +
                           cfg.energy_transfer_amount +
                           cfg.energy_transfer_overhead)
        energy_penalty = est_energy_cost / cfg.battery_capacity * 100.0
        # Relay importance: high if target has explored a lot
        relay_importance = target_map_coverage * 10.0
        connectivity_benefit = 5.0  # simplified; could use graph centrality

        score = (cfg.w_battery     * battery_score
               - cfg.w_distance    * dist_penalty
               - cfg.w_mission_cost * mission_cost
               - cfg.w_energy_cost  * energy_penalty
               + cfg.w_relay_importance * relay_importance
               + cfg.w_connectivity * connectivity_benefit)
        return score


# ── Helpers ───────────────────────────────────────────────────────────────────

def _find_robot(robots: List[Robot], robot_id: int) -> Optional[Robot]:
    for r in robots:
        if r.id == robot_id:
            return r
    return None


def _adjacent_or_same(pos_a: Tuple[int,int], pos_b: Tuple[int,int]) -> bool:
    """True if positions are the same cell or Chebyshev-adjacent (≤1 step away)."""
    return abs(pos_a[0]-pos_b[0]) <= 1 and abs(pos_a[1]-pos_b[1]) <= 1
