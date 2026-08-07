"""
rescue_policy.py — Decentralised Helper-Selection Policies
============================================================
This module provides the policy functions injected into each Robot.
All decisions are local — robots only use their own state and
messages they have received.

Policy signature:
    policy_fn(robot, msg, robots, timestep) → None
    (robot = the candidate helper; msg = HELP_REQUEST message)

The policy calls robot._submit_bid(...) if the robot decides to help,
or does nothing (robot stays in current state).
"""

from __future__ import annotations
from typing import List, Optional, Tuple
import random

from .communication import MsgType


# ── Policy Registry ───────────────────────────────────────────────────────────

def get_policy(name: str, config, global_robots_ref=None):
    """
    Return a policy function for the given policy name.

    `global_robots_ref` is a list reference used ONLY by the oracle baseline
    (which is allowed global access by design — it's an upper-bound comparator).
    """
    name = name.lower()
    policies = {
        "utility":         _make_utility_policy(config),
        "nearest":         _make_nearest_policy(config),
        "highest_battery": _make_highest_battery_policy(config),
        "random":          _make_random_policy(config),
        "no_rescue":       _no_rescue_policy,
        "return_to_base":  _make_return_to_base_policy(config),
        "oracle":          _make_oracle_policy(config, global_robots_ref),
    }
    if name not in policies:
        raise ValueError(f"Unknown rescue policy: '{name}'. "
                         f"Options: {list(policies.keys())}")
    return policies[name]


# ── Utility-Based (Proposed Method) ──────────────────────────────────────────

def _make_utility_policy(config):
    """
    Decentralised utility-based helper selection.

    Score = w_battery * Battery_fraction
           - w_distance * Distance_to_target
           - w_mission_cost * MissionCost
           - w_energy_cost * EstimatedEnergyCost
           + w_relay_importance * RelayImportance
           + w_connectivity * ConnectivityBenefit

    Each eligible robot submits a bid; the bidder with the highest score
    wins after the bidding window closes (see robot._resolve_bid).
    """
    def policy(robot, msg, robots, timestep):
        cfg = config
        target_id = msg.data["robot_id"]
        target_pos = tuple(msg.data["pos"])
        target_battery = msg.data["battery"]
        target_map_size = msg.data.get("map_size", 0)
        target_map_coverage = target_map_size / (cfg.map_width * cfg.map_height)

        # Eligibility check
        if not _eligible(robot, cfg):
            return

        # Affordability: must be able to cover transfer + a minimal travel budget
        min_transfer_cost = cfg.energy_transfer_amount + getattr(cfg, "energy_transfer_overhead", 0.0)
        if robot.battery.level < min_transfer_cost + cfg.critical_battery_threshold:
            return

        distance = robot.dist_to(target_pos)
        score = robot.compute_utility_score(
            target_battery, target_pos, target_map_coverage, cfg
        )

        robot._submit_bid(target_id, target_pos, score, timestep)

    return policy


# ── Nearest Helper ────────────────────────────────────────────────────────────

def _make_nearest_policy(config):
    """
    Decentralised nearest-helper baseline.
    Score = −distance (closer is always better).
    """
    def policy(robot, msg, robots, timestep):
        if not _eligible(robot, config):
            return
        target_pos = tuple(msg.data["pos"])
        target_id = msg.data["robot_id"]
        distance = robot.dist_to(target_pos)
        score = -distance  # nearest → highest score
        robot._submit_bid(target_id, target_pos, score, timestep)

    return policy


# ── Highest Battery ───────────────────────────────────────────────────────────

def _make_highest_battery_policy(config):
    """
    Decentralised highest-battery baseline.
    Score = battery_level (richest robot always helps).
    """
    def policy(robot, msg, robots, timestep):
        if not _eligible(robot, config):
            return
        target_pos = tuple(msg.data["pos"])
        target_id = msg.data["robot_id"]
        score = robot.battery.level
        robot._submit_bid(target_id, target_pos, score, timestep)

    return policy


# ── Random Helper ─────────────────────────────────────────────────────────────

def _make_random_policy(config):
    """
    Random-helper baseline.
    Score = random number; any eligible robot can become helper.
    """
    rng = random.Random(config.random_seed + 999)

    def policy(robot, msg, robots, timestep):
        if not _eligible(robot, config):
            return
        # Only enter candidate with 40% probability to avoid flooding
        if rng.random() > 0.4:
            return
        target_pos = tuple(msg.data["pos"])
        target_id = msg.data["robot_id"]
        score = rng.random() * 100.0
        robot._submit_bid(target_id, target_pos, score, timestep)

    return policy


# ── No Rescue ─────────────────────────────────────────────────────────────────

def _no_rescue_policy(robot, msg, robots, timestep):
    """
    No-rescue baseline: robots never respond to HELP_REQUEST.
    Low-battery robots stay as relays until they die.
    """
    return  # do nothing


# ── Return to Base ────────────────────────────────────────────────────────────

def _make_return_to_base_policy(config):
    """
    Return-to-base baseline: instead of waiting for a helper, a low-battery
    robot returns to the nearest base. No energy transfer occurs.

    Implementation: overrides the low-power behaviour so robots navigate
    back to base instead of entering LOW_POWER_HELP_MODE.
    """
    def policy(robot, msg, robots, timestep):
        # This policy doesn't respond to HELP_REQUEST from others
        return

    return policy


# ── Oracle (Centralized Upper Bound) ─────────────────────────────────────────

def _make_oracle_policy(config, global_robots_ref):
    """
    Oracle baseline: has global visibility of all robots and picks the
    globally optimal helper (highest utility considering all robots).
    This is only valid as an upper-bound comparator — NOT decentralised.
    """
    def policy(robot, msg, robots, timestep):
        if not _eligible(robot, config):
            return
        if global_robots_ref is None:
            return

        all_robots = global_robots_ref  # full global list
        target_id = msg.data["robot_id"]
        target_pos = tuple(msg.data["pos"])
        target_battery = msg.data["battery"]
        target_map_size = msg.data.get("map_size", 0)
        target_map_coverage = target_map_size / (config.map_width * config.map_height)

        # Find globally best helper
        best_score = float("-inf")
        best_id = None
        for r in all_robots:
            if not _eligible(r, config):
                continue
            s = r.compute_utility_score(
                target_battery, target_pos, target_map_coverage, config
            )
            if s > best_score:
                best_score = s
                best_id = r.id

        # Only the globally chosen robot submits a bid
        if robot.id == best_id:
            robot._submit_bid(target_id, target_pos, best_score * 10, timestep)

    return policy


# ── Shared Helpers ────────────────────────────────────────────────────────────

def _eligible(robot, config) -> bool:
    """
    Check if robot is eligible to be a helper.
    Must have enough battery and not already be in a conflicting state.
    """
    from .robot import State
    ineligible_states = {
        State.DEAD, State.LOW_POWER_HELP, State.ENERGY_TRANSFER,
        State.MOVING_TO_RESCUE, State.HELPER_CANDIDATE,
    }
    if robot.state in ineligible_states:
        return False
    if robot.battery.level < config.helper_min_battery:
        return False
    return True
