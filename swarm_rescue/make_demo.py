"""
make_demo.py — Generate an animated GIF of the swarm rescue simulation.

What you'll see:
  - Dark grid: unexplored (dark blue) vs explored (light grey)
  - Robots colored by state (see legend in the animation panel)
  - Pink comm links when a LOW_POWER robot is calling for help
  - Orange dashed path when a rescuer is en route
  - Teal glow during energy transfer
  - Battery bar under each robot (green → yellow → red)

Run:
    python3 make_demo.py
Output:
    results/demo/rescue_demo.gif
"""
import sys, os, time
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
from .config import Config
from .environment import Environment
from .communication import CommunicationSystem
from .robot import Robot, State
from .rescue_policy import get_policy
from .visualization import AnimationBuilder, SimulationRenderer, _fig_to_array
from .planner import merge_maps

# ── Config ────────────────────────────────────────────────────────────────────
cfg = Config(
    num_robots=6,
    map_width=35, map_height=35,
    obstacle_density=0.18,
    map_type="disaster",
    num_victims=4,
    num_bases=1,
    max_timesteps=180,

    battery_capacity=500.0,
    critical_battery_threshold=130.0,
    helper_min_battery=200.0,
    energy_transfer_amount=160.0,
    energy_transfer_efficiency=0.85,
    energy_transfer_overhead=0.0,
    energy_transfer_duration=10,

    move_energy_cost=2.0,
    comm_energy_cost=0.3,
    sense_energy_cost=0.1,
    relay_energy_cost=0.3,
    low_power_energy_cost=0.5,
    idle_energy_cost=0.05,

    comm_range=18.0,
    sense_range=5.0,
    bid_window=12,
    max_relay_hops=5,
    map_share_interval=30,

    rescue_policy="utility",
    random_seed=42,

    # animation
    animation_fps=6,
    animation_format="gif",
    save_animation=True,
    visualize=True,

    output_dir="results",
    experiment_name="demo",
    save_plots=False,
)

SEED = 42
CAPTURE_EVERY = 2      # capture 1 frame every N steps → 90 frames for 180 steps
OUTPUT_DIR = "results/demo"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Setup ─────────────────────────────────────────────────────────────────────
import random
rng = random.Random(SEED)
np.random.seed(SEED)

env = Environment(cfg, seed=SEED)
base_pos = env.bases[0]

# Helper to scatter robots near base
def scatter(base, n, H, W, env_obj, rng_obj):
    positions, tried = [], set()
    for r in range(-5, 6):
        for c in range(-5, 6):
            nr, nc = base[0]+r, base[1]+c
            if 0 <= nr < H and 0 <= nc < W and env_obj.grid[nr,nc] != 2:
                tried.add((nr, nc))
    candidates = sorted(tried, key=lambda x: abs(x[0]-base[0])+abs(x[1]-base[1]))
    for pos in candidates:
        if len(positions) >= n:
            break
        positions.append(pos)
    while len(positions) < n:
        positions.append(base)
    return positions

positions = scatter(base_pos, cfg.num_robots, env.H, env.W, env, rng)

policy_fn = get_policy(cfg.rescue_policy, cfg)
robots = []
for i, pos in enumerate(positions):
    r = Robot(robot_id=i, start_pos=pos, config=cfg,
              rescue_policy_fn=policy_fn,
              rng=random.Random(SEED + i * 31 + 7))
    r.base_pos = base_pos
    from .environment import Cell
    r.local_map[base_pos[0], base_pos[1]] = Cell.BASE
    robots.append(r)

# ── Pre-deplete robot 0 so it needs rescue early ──────────────────────────────
robots[0].battery.level = cfg.critical_battery_threshold + 5.0   # just above critical
print(f"Robot 0 pre-depleted to {robots[0].battery.level:.0f}  "
      f"(critical={cfg.critical_battery_threshold})")
print(f"It will call for help on step ~1 and trigger the rescue protocol.\n")

comm = CommunicationSystem(cfg)

# ── Merged map helper ─────────────────────────────────────────────────────────
def build_merged(robots, H, W):
    base = np.zeros((H, W), dtype=np.int8)
    for r in robots:
        base = merge_maps(base, r.local_map)
    return base

# ── Animation builder ─────────────────────────────────────────────────────────
anim = AnimationBuilder(cfg, env)

# ── Main loop ─────────────────────────────────────────────────────────────────
t0 = time.time()
print("Running simulation...")
for t in range(cfg.max_timesteps):
    # 1. Sense
    for r in robots:
        if r.state != State.DEAD:
            r.sense(env)

    # 2. Communicate
    comm.deliver_messages(robots, t)
    comm.build_graph(robots)
    for r in robots:
        r.process_messages(t)

    # 3. Update FSM + move
    for r in robots:
        r._current_robots = robots
    for r in robots:
        r.update(robots, env, t)

    # 4. Capture frame
    if t % CAPTURE_EVERY == 0:
        merged = build_merged(robots, env.H, env.W)
        anim.capture(t, robots, comm, merged)

    # 5. Status line every 20 steps
    if t % 20 == 0:
        states = [r.state[:4] for r in robots]
        bats   = [f"{r.battery.level:.0f}" for r in robots]
        rescues = sum(r.rescue_events for r in robots)
        dead    = sum(1 for r in robots if r.state == State.DEAD)
        print(f"  t={t:3d}  states={states}  bats={bats}  rescues={rescues}  dead={dead}")

    # 6. Early termination
    if all(r.state == State.DEAD for r in robots):
        print("  All robots dead — stopping early.")
        break

sim_time = time.time() - t0
print(f"\nSimulation done in {sim_time:.1f}s  ({len(anim.frames)} frames captured)")

# ── Save GIF ──────────────────────────────────────────────────────────────────
print("Encoding GIF (this takes ~10s)...")
t1 = time.time()
path = anim.save(OUTPUT_DIR, "rescue_demo")
print(f"GIF saved in {time.time()-t1:.1f}s  →  {path}")

# ── Summary ───────────────────────────────────────────────────────────────────
donated = sum(r.total_energy_donated for r in robots)
rescues = sum(r.rescue_events for r in robots)
dead    = sum(1 for r in robots if r.state == State.DEAD)
print(f"\nFinal: rescues={rescues}  donated={donated:.0f}  dead={dead}")
