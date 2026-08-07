"""
planner.py — A* Pathfinding and Frontier-Based Exploration
===========================================================
Provides:
  - A* path planning on a 2D grid
  - Frontier detection (boundary between explored and unexplored)
  - Frontier selection strategies: nearest, random, most_informative
"""

from __future__ import annotations
import heapq
import math
import random
from typing import Dict, List, Optional, Set, Tuple
import numpy as np

from .environment import Cell


# ── A* Path Planner ───────────────────────────────────────────────────────────

def astar(
    local_map: np.ndarray,
    start: Tuple[int, int],
    goal: Tuple[int, int],
    other_robot_positions: Optional[Set[Tuple[int, int]]] = None,
    allow_unknown: bool = True,
) -> List[Tuple[int, int]]:
    """
    A* search on the local grid map.

    Parameters
    ----------
    local_map       : H×W grid with Cell values (from robot's local knowledge).
    start           : (row, col) start position.
    goal            : (row, col) goal position.
    other_robot_positions : positions of other robots (soft obstacle).
    allow_unknown   : if True, UNKNOWN cells are treated as traversable.

    Returns
    -------
    List of (row, col) positions from start (exclusive) to goal (inclusive),
    or [] if no path found.
    """
    H, W = local_map.shape
    if not _in_bounds(H, W, goal) or not _in_bounds(H, W, start):
        return []

    if _is_obstacle(local_map, goal[0], goal[1], allow_unknown):
        # If goal is obstacle on local map, search from adjacent free cell
        adj = _adjacent_free(local_map, goal, H, W, allow_unknown)
        if adj:
            goal = adj
        else:
            return []

    if start == goal:
        return []

    soft_obstacles = other_robot_positions or set()

    open_set: List[Tuple[float, int, int]] = []
    heapq.heappush(open_set, (0.0, start[0], start[1]))

    came_from: Dict[Tuple[int,int], Optional[Tuple[int,int]]] = {start: None}
    g_score: Dict[Tuple[int,int], float] = {start: 0.0}

    MOVES = [(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]
    COSTS = [1.414, 1.0, 1.414, 1.0, 1.0, 1.414, 1.0, 1.414]

    while open_set:
        _, r, c = heapq.heappop(open_set)
        cur = (r, c)

        if cur == goal:
            return _reconstruct(came_from, goal)

        for (dr, dc), cost in zip(MOVES, COSTS):
            nr, nc = r + dr, c + dc
            nb = (nr, nc)
            if not _in_bounds(H, W, nr, nc):
                continue
            if _is_obstacle(local_map, nr, nc, allow_unknown):
                continue
            # Diagonal move: check both cardinal neighbours are clear
            if dr != 0 and dc != 0:
                if _is_obstacle(local_map, r, nc, allow_unknown) and \
                   _is_obstacle(local_map, nr, c, allow_unknown):
                    continue
            # Extra cost for moving through other robot positions
            extra = 3.0 if nb in soft_obstacles else 0.0
            tentative_g = g_score[cur] + cost + extra

            if tentative_g < g_score.get(nb, float("inf")):
                came_from[nb] = cur
                g_score[nb] = tentative_g
                f = tentative_g + _heuristic(nr, nc, goal[0], goal[1])
                heapq.heappush(open_set, (f, nr, nc))

    return []  # no path found


def _heuristic(r: int, c: int, gr: int, gc: int) -> float:
    """Octile distance heuristic."""
    dr, dc = abs(r - gr), abs(c - gc)
    return max(dr, dc) + (math.sqrt(2) - 1) * min(dr, dc)


def _in_bounds(H: int, W: int, r, c=None) -> bool:
    if c is None:
        r, c = r  # type: ignore
    return 0 <= r < H and 0 <= c < W


def _is_obstacle(grid: np.ndarray, r: int, c: int, allow_unknown: bool) -> bool:
    v = grid[r, c]
    if v == Cell.OBSTACLE:
        return True
    if v == Cell.UNKNOWN and not allow_unknown:
        return True
    return False


def _adjacent_free(grid, pos, H, W, allow_unknown) -> Optional[Tuple[int,int]]:
    for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
        nr, nc = pos[0]+dr, pos[1]+dc
        if _in_bounds(H, W, nr, nc) and not _is_obstacle(grid, nr, nc, allow_unknown):
            return (nr, nc)
    return None


def _reconstruct(came_from, current) -> List[Tuple[int,int]]:
    path = []
    while came_from[current] is not None:
        path.append(current)
        current = came_from[current]
    path.reverse()
    return path


# ── Frontier Exploration ──────────────────────────────────────────────────────

def find_frontiers(local_map: np.ndarray) -> List[Tuple[int, int]]:
    """
    Return list of frontier cells: explored FREE cells adjacent to at least
    one UNKNOWN cell.  These are the "edges of knowledge."
    """
    H, W = local_map.shape
    frontiers = []
    for r in range(1, H-1):
        for c in range(1, W-1):
            if local_map[r, c] not in (Cell.FREE, Cell.BASE, Cell.VICTIM):
                continue
            # Check 4-connected neighbours for UNKNOWN
            for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
                if local_map[r+dr, c+dc] == Cell.UNKNOWN:
                    frontiers.append((r, c))
                    break
    return frontiers


def select_frontier(
    frontiers: List[Tuple[int, int]],
    robot_pos: Tuple[int, int],
    local_map: np.ndarray,
    strategy: str = "nearest",
    rng: Optional[random.Random] = None,
    reserved: Optional[Set[Tuple[int,int]]] = None,
) -> Optional[Tuple[int, int]]:
    """
    Choose a frontier to explore.

    Strategies
    ----------
    nearest        : Manhattan-nearest frontier (fast, greedy).
    random         : Uniformly random frontier.
    informative    : Frontier with most UNKNOWN neighbours (maximises info gain).
    """
    if not frontiers:
        return None

    candidates = [f for f in frontiers if f not in (reserved or set())]
    if not candidates:
        candidates = frontiers  # fall back if all reserved

    if strategy == "nearest":
        return min(candidates, key=lambda f: _manh(f, robot_pos))

    elif strategy == "random":
        rng = rng or random.Random()
        return rng.choice(candidates)

    elif strategy == "informative":
        H, W = local_map.shape

        def info_gain(f):
            r, c = f
            return sum(
                1 for dr in range(-3, 4) for dc in range(-3, 4)
                if 0 <= r+dr < H and 0 <= c+dc < W
                and local_map[r+dr, c+dc] == Cell.UNKNOWN
            )
        return max(candidates, key=info_gain)

    else:
        return min(candidates, key=lambda f: _manh(f, robot_pos))


def _manh(a: Tuple[int,int], b: Tuple[int,int]) -> int:
    return abs(a[0]-b[0]) + abs(a[1]-b[1])


# ── Map Merging ───────────────────────────────────────────────────────────────

def merge_maps(base: np.ndarray, incoming: np.ndarray) -> np.ndarray:
    """
    Merge two local maps using the "most informative" rule:
    anything better than UNKNOWN overwrites UNKNOWN;
    obstacles always win; victims are preserved.
    """
    merged = base.copy()
    # Prefer any known information over UNKNOWN
    update_mask = (base == Cell.UNKNOWN) & (incoming != Cell.UNKNOWN)
    merged[update_mask] = incoming[update_mask]
    # Obstacles are always authoritative
    obstacle_mask = incoming == Cell.OBSTACLE
    merged[obstacle_mask] = Cell.OBSTACLE
    # Victims are additive
    victim_mask = incoming == Cell.VICTIM
    merged[victim_mask] = Cell.VICTIM
    return merged


# ── BFS reachability ──────────────────────────────────────────────────────────

def bfs_path(local_map: np.ndarray, start: Tuple[int,int],
             goal: Tuple[int,int]) -> List[Tuple[int,int]]:
    """BFS fallback path (ignores diagonals)."""
    H, W = local_map.shape
    if start == goal:
        return []
    from collections import deque
    visited = {start}
    queue = deque([(start, [])])
    while queue:
        (r, c), path = queue.popleft()
        for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
            nr, nc = r+dr, c+dc
            nb = (nr, nc)
            if not _in_bounds(H, W, nr, nc):
                continue
            if local_map[nr, nc] == Cell.OBSTACLE:
                continue
            if nb in visited:
                continue
            new_path = path + [nb]
            if nb == goal:
                return new_path
            visited.add(nb)
            queue.append((nb, new_path))
    return []
