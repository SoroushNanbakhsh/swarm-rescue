"""
environment.py — Disaster Environment
======================================
2D grid-based environment with:
  - Procedurally generated disaster-like maps (rooms, corridors, rubble)
  - Obstacles, free space, unexplored areas
  - Victim / target locations
  - Base station(s)
  - Line-of-sight sensing
"""

from __future__ import annotations
import numpy as np
from enum import IntEnum
from typing import List, Tuple, Set, Optional
import random


# ── Cell Types ────────────────────────────────────────────────────────────────

class Cell(IntEnum):
    UNKNOWN  = 0   # not yet observed by any robot
    FREE     = 1   # explored, passable
    OBSTACLE = 2   # wall / rubble
    VICTIM   = 3   # victim / target location
    BASE     = 4   # base station


# ── Environment ───────────────────────────────────────────────────────────────

class Environment:
    """
    Ground-truth 2D grid environment.
    Robots each maintain their own local_map (same Cell encoding).
    Only the visualiser and metric collector access this directly.
    """

    def __init__(self, config, seed: Optional[int] = None):
        self.W = config.map_width
        self.H = config.map_height
        self.config = config
        self.rng = np.random.default_rng(seed if seed is not None else config.random_seed)
        self.py_rng = random.Random(int(self.rng.integers(0, 2**31)))

        # Ground-truth grid (H × W)
        self.grid: np.ndarray = np.full((self.H, self.W), Cell.FREE, dtype=np.int8)

        self.victims: List[Tuple[int, int]] = []          # (row, col)
        self.victims_found: Set[Tuple[int, int]] = set()
        self.bases: List[Tuple[int, int]] = []            # (row, col)

        self._generate(config.map_type, config.obstacle_density, config.num_victims)

    # ── Map Generation ────────────────────────────────────────────────────────

    def _generate(self, map_type: str, obstacle_density: float, num_victims: int):
        generators = {
            "disaster": self._gen_disaster,
            "maze":     self._gen_maze,
            "open":     self._gen_open,
            "random":   self._gen_random,
        }
        gen = generators.get(map_type, self._gen_disaster)
        gen(obstacle_density)
        self._place_bases()
        self._ensure_connectivity()
        # Place victims only after unreachable free-space has been removed.
        # This guarantees that every recorded victim can be reached from base.
        self._place_victims(num_victims)

    def _gen_disaster(self, obstacle_density: float):
        """Rooms connected by corridors + random rubble clusters."""
        H, W = self.H, self.W
        # Start all FREE — we carve obstacles in, not rooms out
        grid = np.full((H, W), Cell.FREE, dtype=np.int8)

        # Border walls
        grid[0, :] = grid[-1, :] = grid[:, 0] = grid[:, -1] = Cell.OBSTACLE

        # Place rooms
        num_rooms = max(4, int((H * W) / 400))
        rooms = []
        for _ in range(num_rooms * 5):
            if len(rooms) >= num_rooms:
                break
            rh = self.py_rng.randint(6, 18)
            rw = self.py_rng.randint(6, 18)
            r = self.py_rng.randint(2, H - rh - 2)
            c = self.py_rng.randint(2, W - rw - 2)
            rooms.append((r, c, rh, rw))

        # Stamp rooms as free
        for (r, c, rh, rw) in rooms:
            grid[r:r+rh, c:c+rw] = Cell.FREE

        # Connect rooms with corridors
        py_rng = self.py_rng
        if len(rooms) >= 2:
            idxs = list(range(len(rooms)))
            py_rng.shuffle(idxs)
            for i in range(len(idxs) - 1):
                r1, c1, h1, w1 = rooms[idxs[i]]
                r2, c2, h2, w2 = rooms[idxs[i+1]]
                cr1 = r1 + h1 // 2
                cc1 = c1 + w1 // 2
                cr2 = r2 + h2 // 2
                cc2 = c2 + w2 // 2
                # L-shaped corridor
                cr = min(cr1, cr2); er = max(cr1, cr2)
                for rr in range(cr, er + 1):
                    for dc in range(-1, 2):
                        nc = cc1 + dc
                        if 0 < rr < H-1 and 0 < nc < W-1:
                            grid[rr, nc] = Cell.FREE
                cc = min(cc1, cc2); ec = max(cc1, cc2)
                for cc_ in range(cc, ec + 1):
                    for dr in range(-1, 2):
                        nr = cr2 + dr
                        if 0 < nr < H-1 and 0 < cc_ < W-1:
                            grid[nr, cc_] = Cell.FREE

        # Add rubble / debris clusters
        free_cells = list(zip(*np.where(grid == Cell.FREE)))
        num_rubble = int(len(free_cells) * obstacle_density * 0.6)
        for _ in range(num_rubble):
            r, c = self.py_rng.choice(free_cells)
            if grid[r, c] == Cell.FREE:
                # Small cluster
                for dr in range(-1, 2):
                    for dc in range(-1, 2):
                        nr, nc = r + dr, c + dc
                        if 1 <= nr < H-1 and 1 <= nc < W-1:
                            if self.py_rng.random() < 0.45:
                                grid[nr, nc] = Cell.OBSTACLE

        # Fill remaining with obstacle by density
        free_cells2 = list(zip(*np.where(grid == Cell.FREE)))
        for (r, c) in free_cells2:
            if self.py_rng.random() < obstacle_density * 0.3:
                grid[r, c] = Cell.OBSTACLE

        self.grid = grid

    def _gen_maze(self, obstacle_density: float):
        """Recursive-division maze."""
        H, W = self.H, self.W
        grid = np.full((H, W), Cell.FREE, dtype=np.int8)
        grid[0, :] = grid[-1, :] = grid[:, 0] = grid[:, -1] = Cell.OBSTACLE

        def divide(r, c, h, w):
            if h < 4 or w < 4:
                return
            # Horizontal or vertical wall?
            if h > w:
                wr = self.py_rng.randint(r + 1, r + h - 2)
                passage = self.py_rng.randint(c, c + w - 1)
                for cc in range(c, c + w):
                    if cc != passage:
                        grid[wr, cc] = Cell.OBSTACLE
                divide(r, c, wr - r, w)
                divide(wr + 1, c, h - (wr - r) - 1, w)
            else:
                wc = self.py_rng.randint(c + 1, c + w - 2)
                passage = self.py_rng.randint(r, r + h - 1)
                for rr in range(r, r + h):
                    if rr != passage:
                        grid[rr, wc] = Cell.OBSTACLE
                divide(r, c, h, wc - c)
                divide(r, wc + 1, h, w - (wc - c) - 1)

        divide(1, 1, H - 2, W - 2)
        self.grid = grid

    def _gen_open(self, obstacle_density: float):
        """Mostly open with scattered pillars."""
        H, W = self.H, self.W
        grid = np.full((H, W), Cell.FREE, dtype=np.int8)
        grid[0, :] = grid[-1, :] = grid[:, 0] = grid[:, -1] = Cell.OBSTACLE
        num_pillars = int(H * W * obstacle_density / 4)
        for _ in range(num_pillars):
            r = self.py_rng.randint(2, H - 3)
            c = self.py_rng.randint(2, W - 3)
            ph = self.py_rng.randint(1, 4)
            pw = self.py_rng.randint(1, 4)
            grid[r:r+ph, c:c+pw] = Cell.OBSTACLE
        self.grid = grid

    def _gen_random(self, obstacle_density: float):
        """Random cellular-automaton terrain."""
        H, W = self.H, self.W
        # Start FREE; carve obstacles in
        grid = np.full((H, W), Cell.FREE, dtype=np.int8)
        mask = self.rng.random((H, W)) < obstacle_density
        grid[mask] = Cell.OBSTACLE
        grid[0, :] = grid[-1, :] = grid[:, 0] = grid[:, -1] = Cell.OBSTACLE

        # Cellular automaton smoothing (4 passes)
        for _ in range(4):
            new = grid.copy()
            for r in range(1, H-1):
                for c in range(1, W-1):
                    neighbours = int(grid[r-1,c-1]) + int(grid[r-1,c]) + int(grid[r-1,c+1]) + \
                                 int(grid[r,c-1])                     + int(grid[r,c+1]) + \
                                 int(grid[r+1,c-1]) + int(grid[r+1,c]) + int(grid[r+1,c+1])
                    wall_count = sum(1 for n in [grid[r-1,c-1], grid[r-1,c], grid[r-1,c+1],
                                                  grid[r,c-1],               grid[r,c+1],
                                                  grid[r+1,c-1], grid[r+1,c], grid[r+1,c+1]]
                                     if n == Cell.OBSTACLE)
                    if wall_count >= 5:
                        new[r, c] = Cell.OBSTACLE
                    elif new[r, c] != Cell.BASE:
                        new[r, c] = Cell.FREE
            grid = new

        grid[0, :] = grid[-1, :] = grid[:, 0] = grid[:, -1] = Cell.OBSTACLE
        self.grid = grid

    def _place_bases(self):
        """Place base station(s) near corners in free space."""
        candidates = [
            (2, 2), (2, self.W-3), (self.H-3, 2), (self.H-3, self.W-3),
            (self.H//2, 2), (2, self.W//2),
        ]
        placed = 0
        for (r, c) in candidates:
            if placed >= self.config.num_bases:
                break
            # Clear a 3x3 area
            for dr in range(-1, 2):
                for dc in range(-1, 2):
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < self.H and 0 <= nc < self.W:
                        self.grid[nr, nc] = Cell.FREE
            self.grid[r, c] = Cell.BASE
            self.bases.append((r, c))
            placed += 1

    def _place_victims(self, num_victims: int):
        """Place victims in free cells far from bases."""
        free = [(r, c) for r in range(self.H) for c in range(self.W)
                if self.grid[r, c] == Cell.FREE]
        if not free:
            return
        base = self.bases[0] if self.bases else (self.H//2, self.W//2)

        # Sort by distance from base (prefer far cells)
        free.sort(key=lambda rc: -abs(rc[0]-base[0]) - abs(rc[1]-base[1]))

        placed = 0
        for (r, c) in free:
            if placed >= num_victims:
                break
            # Ensure minimum spacing
            too_close = any(abs(r-vr) + abs(c-vc) < 6 for (vr, vc) in self.victims)
            if not too_close:
                self.grid[r, c] = Cell.VICTIM
                self.victims.append((r, c))
                placed += 1

    def _ensure_connectivity(self):
        """BFS from base to verify connectivity; isolate impossible cells."""
        if not self.bases:
            return
        br, bc = self.bases[0]
        visited = set()
        queue = [(br, bc)]
        while queue:
            r, c = queue.pop(0)
            if (r, c) in visited:
                continue
            visited.add((r, c))
            for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
                nr, nc = r+dr, c+dc
                if 0 <= nr < self.H and 0 <= nc < self.W and \
                   (nr, nc) not in visited and self.grid[nr, nc] != Cell.OBSTACLE:
                    queue.append((nr, nc))

        # Convert unreachable non-obstacle cells to obstacle
        for r in range(self.H):
            for c in range(self.W):
                if self.grid[r, c] != Cell.OBSTACLE and (r, c) not in visited:
                    self.grid[r, c] = Cell.OBSTACLE

        # Re-remove victims that became obstacles
        self.victims = [(r, c) for (r, c) in self.victims if self.grid[r, c] != Cell.OBSTACLE]

    # ── Queries ───────────────────────────────────────────────────────────────

    def is_obstacle(self, r: int, c: int) -> bool:
        return not (0 <= r < self.H and 0 <= c < self.W) or self.grid[r, c] == Cell.OBSTACLE

    def is_free(self, r: int, c: int) -> bool:
        return 0 <= r < self.H and 0 <= c < self.W and self.grid[r, c] != Cell.OBSTACLE

    def is_valid(self, r: int, c: int) -> bool:
        return 0 <= r < self.H and 0 <= c < self.W

    def passable(self, r: int, c: int) -> bool:
        """Passable by robots (not obstacle, in bounds)."""
        return self.is_free(r, c)

    # ── Line-of-Sight Sensing ─────────────────────────────────────────────────

    def get_visible_cells(self, r: int, c: int, sense_range: float) -> List[Tuple[int, int, int]]:
        """
        Return list of (row, col, cell_type) visible from (r,c) within sense_range.
        Uses Bresenham line-of-sight: a cell is visible if the ray to its centre
        is not blocked by an obstacle before reaching it.
        """
        visible = []
        irange = int(sense_range) + 1
        for dr in range(-irange, irange + 1):
            for dc in range(-irange, irange + 1):
                nr, nc = r + dr, c + dc
                if not self.is_valid(nr, nc):
                    continue
                dist = (dr*dr + dc*dc) ** 0.5
                if dist > sense_range:
                    continue
                if self._has_los(r, c, nr, nc):
                    visible.append((nr, nc, int(self.grid[nr, nc])))
        return visible

    def _has_los(self, r0: int, c0: int, r1: int, c1: int) -> bool:
        """Bresenham line-of-sight check."""
        dr = abs(r1 - r0)
        dc = abs(c1 - c0)
        sr = 1 if r0 < r1 else -1
        sc = 1 if c0 < c1 else -1
        err = dr - dc
        r, c = r0, c0
        while True:
            if (r, c) != (r0, c0) and (r, c) != (r1, c1):
                if self.grid[r, c] == Cell.OBSTACLE:
                    return False
            if r == r1 and c == c1:
                return True
            e2 = 2 * err
            if e2 > -dc:
                err -= dc
                r += sr
            if e2 < dr:
                err += dr
                c += sc

    # ── Coverage ─────────────────────────────────────────────────────────────

    def total_free_cells(self) -> int:
        return int(np.sum((self.grid == Cell.FREE) | (self.grid == Cell.VICTIM) |
                          (self.grid == Cell.BASE)))

    def explored_fraction(self, merged_map: np.ndarray) -> float:
        """Fraction of free cells explored across all robots' merged maps."""
        total = self.total_free_cells()
        if total == 0:
            return 0.0
        known = int(np.sum((merged_map == Cell.FREE) | (merged_map == Cell.VICTIM) |
                            (merged_map == Cell.BASE)))
        return known / total

    def mark_victim_found(self, r: int, c: int):
        if (r, c) in self.victims and (r, c) not in self.victims_found:
            self.victims_found.add((r, c))
