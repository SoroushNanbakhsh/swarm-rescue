"""
communication.py — Message Passing System
==========================================
Handles:
  - All message types (10 defined types)
  - Range-limited direct delivery
  - Multi-hop relay via intermediate robots
  - Probabilistic message loss
  - Network connectivity analysis (NetworkX)
  - Message delivery statistics
"""

from __future__ import annotations
import uuid
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple
import networkx as nx
import numpy as np


# ── Message Types ─────────────────────────────────────────────────────────────

class MsgType:
    HELLO                    = "HELLO"
    MAP_UPDATE               = "MAP_UPDATE"
    HELP_REQUEST             = "HELP_REQUEST"
    HELP_BID                 = "HELP_BID"
    HELP_ACCEPT              = "HELP_ACCEPT"
    HELP_REJECT              = "HELP_REJECT"
    RESCUE_STARTED           = "RESCUE_STARTED"
    ENERGY_TRANSFER_STARTED  = "ENERGY_TRANSFER_STARTED"
    ENERGY_TRANSFER_DONE     = "ENERGY_TRANSFER_DONE"
    TASK_UPDATE              = "TASK_UPDATE"

    # Messages that should be relayed by intermediate robots
    RELAY_TYPES = {
        HELP_REQUEST, HELP_BID, HELP_ACCEPT, HELP_REJECT,
        RESCUE_STARTED, ENERGY_TRANSFER_DONE, MAP_UPDATE,
    }


# ── Message Dataclass ─────────────────────────────────────────────────────────

@dataclass
class Message:
    msg_type: str
    sender_id: int
    data: Dict[str, Any]
    timestamp: int
    ttl: int = 6          # hops remaining
    hop_count: int = 0
    msg_id: str = field(default_factory=lambda: str(uuid.uuid4())[:12])
    origin_id: int = -1   # original sender (even after relaying)

    def __post_init__(self):
        if self.origin_id == -1:
            self.origin_id = self.sender_id

    def relay_copy(self, new_sender_id: int) -> "Message":
        """Return a copy of this message with decremented TTL and updated sender."""
        return Message(
            msg_type=self.msg_type,
            sender_id=new_sender_id,
            data=self.data,
            timestamp=self.timestamp,
            ttl=self.ttl - 1,
            hop_count=self.hop_count + 1,
            msg_id=self.msg_id,   # keep same ID to deduplicate
            origin_id=self.origin_id,
        )


# ── Communication System ──────────────────────────────────────────────────────

class CommunicationSystem:
    """
    Central message delivery coordinator (exists for simulation bookkeeping only —
    robots make decisions purely from their own inboxes, not from this object).
    """

    def __init__(self, config):
        self.config = config
        self.comm_range = config.comm_range
        self.msg_loss_prob = config.msg_loss_prob
        self.rng = np.random.default_rng(config.random_seed + 77)

        # Statistics
        self.total_sent = 0
        self.total_delivered = 0
        self.total_lost = 0
        self.total_relayed = 0

        # Per-timestep record for metrics
        self.timestep_stats: List[Dict] = []

        # NetworkX graph (rebuilt each step)
        self.graph: nx.Graph = nx.Graph()

    # ── Graph Maintenance ─────────────────────────────────────────────────────

    def build_graph(self, robots) -> nx.Graph:
        """Build undirected comm graph among non-dead robots within range."""
        G = nx.Graph()
        live = [r for r in robots if r.state != "DEAD"]
        for r in live:
            G.add_node(r.id, pos=r.pos, state=r.state, battery=r.battery)

        for i, ra in enumerate(live):
            for rb in live[i+1:]:
                d = _dist(ra.pos, rb.pos)
                if d <= self.comm_range:
                    G.add_edge(ra.id, rb.id, weight=d)

        self.graph = G
        return G

    def connectivity_ratio(self, robots, base_ids: Optional[List[int]] = None) -> float:
        """
        Fraction of live non-base robots that can reach at least one base
        via multi-hop communication.
        """
        if not self.graph.nodes:
            return 0.0

        live = [r for r in robots if r.state != "DEAD"]
        if not live:
            return 1.0

        # Find base node IDs
        if base_ids is None:
            base_nodes = {r.id for r in robots if hasattr(r, 'is_base') and r.is_base}
            if not base_nodes:
                base_nodes = {robots[0].id}  # fallback: robot 0 is "base"
        else:
            base_nodes = set(base_ids)

        if not base_nodes.intersection(self.graph.nodes):
            return 0.0

        reachable = set()
        for bn in base_nodes:
            if bn in self.graph:
                reachable.update(nx.node_connected_component(self.graph, bn))

        non_base_live = [r for r in live if r.id not in base_nodes]
        if not non_base_live:
            return 1.0

        connected = sum(1 for r in non_base_live if r.id in reachable)
        return connected / len(non_base_live)

    def get_connected_components(self) -> List[Set[int]]:
        return [c for c in nx.connected_components(self.graph)]

    # ── Message Delivery ─────────────────────────────────────────────────────

    def deliver_messages(self, robots, timestep: int):
        """
        Two-phase delivery:
          Phase 1 — direct delivery of outbox messages within comm range.
          Phase 2 — relay forwarding by relay-capable robots.

        All decisions are push-based: we populate inboxes; robots read them
        independently in their update step.
        """
        # Index robots by id
        robot_map: Dict[int, Any] = {r.id: r for r in robots}
        live = [r for r in robots if r.state != "DEAD"]

        sent_this_step = 0
        delivered_this_step = 0
        lost_this_step = 0
        relayed_this_step = 0

        # Collect all outgoing messages across all robots
        pending: List[Tuple[Any, Message]] = []  # (sender_robot, msg)
        for robot in live:
            for msg in robot.outbox:
                pending.append((robot, msg))
            robot.outbox.clear()

        # Phase 1: Direct delivery
        relay_queue: List[Tuple[Any, Message]] = []  # messages to relay
        seen_by: Dict[str, Set[int]] = {}            # msg_id → set of robot_ids that received it

        for sender, msg in pending:
            sent_this_step += 1
            recipients = [
                r for r in live
                if r.id != sender.id and _dist(r.pos, sender.pos) <= self.comm_range
            ]
            for recipient in recipients:
                if self._drop(msg):
                    lost_this_step += 1
                    continue
                if msg.msg_id not in seen_by:
                    seen_by[msg.msg_id] = {sender.id}
                if recipient.id in seen_by.get(msg.msg_id, set()):
                    continue  # already delivered
                recipient.inbox.append(msg)
                seen_by.setdefault(msg.msg_id, set()).add(recipient.id)
                delivered_this_step += 1
                # Queue for relay if applicable
                if msg.ttl > 1 and msg.msg_type in MsgType.RELAY_TYPES:
                    relay_queue.append((recipient, msg))

        # Phase 2: Multi-hop relay (up to max_relay_hops hops total)
        max_rounds = self.config.max_relay_hops
        for _round in range(max_rounds - 1):
            next_relay: List[Tuple[Any, Message]] = []
            for relayer, orig_msg in relay_queue:
                # Only relay-capable robots forward
                if not _can_relay(relayer):
                    continue
                relayed = orig_msg.relay_copy(relayer.id)
                if relayed.ttl <= 0:
                    continue
                recipients = [
                    r for r in live
                    if r.id != relayer.id and _dist(r.pos, relayer.pos) <= self.comm_range
                ]
                for recipient in recipients:
                    if recipient.id in seen_by.get(orig_msg.msg_id, set()):
                        continue
                    if self._drop(relayed):
                        lost_this_step += 1
                        continue
                    recipient.inbox.append(relayed)
                    seen_by.setdefault(orig_msg.msg_id, set()).add(recipient.id)
                    delivered_this_step += 1
                    relayed_this_step += 1
                    if relayed.ttl > 1 and relayed.msg_type in MsgType.RELAY_TYPES:
                        next_relay.append((recipient, relayed))
            relay_queue = next_relay
            if not relay_queue:
                break

        # Update stats
        self.total_sent += sent_this_step
        self.total_delivered += delivered_this_step
        self.total_lost += lost_this_step
        self.total_relayed += relayed_this_step
        self.timestep_stats.append({
            "timestep": timestep,
            "sent": sent_this_step,
            "delivered": delivered_this_step,
            "lost": lost_this_step,
            "relayed": relayed_this_step,
        })

    def message_delivery_ratio(self) -> float:
        """
        MDR = 1 - loss_rate  (fraction of direct-link transmissions that succeeded).
        Relay hops are not counted as 'sent' to avoid inflating the denominator.
        """
        direct = self.total_sent - self.total_relayed
        if direct <= 0:
            return 1.0
        lost = self.total_lost
        return max(0.0, min(1.0, 1.0 - lost / (direct + lost + 1e-9)))

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _drop(self, msg: Message) -> bool:
        """Return True if this message should be dropped (lost)."""
        return self.rng.random() < self.msg_loss_prob

    def neighbors_in_range(self, robot, robots) -> List[Any]:
        """Return live robots within comm range of `robot`."""
        return [
            r for r in robots
            if r.id != robot.id and r.state != "DEAD"
            and _dist(r.pos, robot.pos) <= self.comm_range
        ]

    def direct_neighbors(self, robot_id: int) -> List[int]:
        """IDs of direct comm-range neighbours from the current graph."""
        if robot_id not in self.graph:
            return []
        return list(self.graph.neighbors(robot_id))


# ── Utilities ─────────────────────────────────────────────────────────────────

def _dist(pos_a: Tuple[int, int], pos_b: Tuple[int, int]) -> float:
    return math.sqrt((pos_a[0]-pos_b[0])**2 + (pos_a[1]-pos_b[1])**2)


def _can_relay(robot) -> bool:
    """Is this robot capable and willing to relay messages?"""
    return robot.state in ("RELAY_MODE", "LOW_POWER_HELP_MODE",
                           "EXPLORING", "MOVING_TO_FRONTIER", "RECOVERED",
                           "HELPER_CANDIDATE")
