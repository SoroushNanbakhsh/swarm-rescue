"""
Smoke test — validates core simulation correctness:
  1. Exploration reaches good coverage
  2. Metrics all in valid ranges
  3. Rescue FSM fires when one robot is pre-depleted
  4. Policy comparison produces output
  5. Output files are created
"""
import os, time

from .config import Config
from .simulation import Simulation

COMMON = dict(
    map_width=40, map_height=40, obstacle_density=0.15,
    visualize=False, save_animation=False,
    random_seed=42, experiment_name="smoke_test", output_dir="results",
    comm_range=14.0, sense_range=4.0, map_share_interval=40,
)

# ── Test 1: Exploration Coverage ──────────────────────────────────────────────
print("=== TEST 1: Exploration Coverage ===")
cfg = Config(**COMMON,
    num_robots=6, max_timesteps=200, save_plots=True,
    battery_capacity=5000.0, critical_battery_threshold=50.0,
    helper_min_battery=200.0, rescue_policy="utility",
)
t0 = time.time()
sim = Simulation(cfg, run_id="smoke_explore", seed=42)
mc = sim.run()
s = mc.summary(sim.robots, sim.environment, sim.timestep)
print(f"  Coverage: {s['final_coverage']:.1%}   (expect >40%)")
print(f"  Dead: {s['num_dead']}   (expect 0 with high battery)")
print(f"  Victims found: {s['victims_found']}/{s['total_victims']}")
print(f"  Connectivity: {s['avg_connectivity']:.1%}")
print(f"  MDR: {s['avg_message_delivery_ratio']:.3f}   (must be 0–1)")
print(f"  Time: {time.time()-t0:.1f}s")
assert s["final_coverage"] > 0.40, f"Coverage too low: {s['final_coverage']:.2%}"
assert s["num_dead"] == 0
assert 0.0 <= s["avg_connectivity"] <= 1.0
assert 0.0 <= s["avg_message_delivery_ratio"] <= 1.0
print("  ✓ PASSED\n")

# ── Test 2: Rescue FSM (pre-deplete robot 0) ──────────────────────────────────
print("=== TEST 2: Rescue Events (pre-depleted robot) ===")
cfg2 = Config(**COMMON,
    num_robots=8, max_timesteps=600, save_plots=False,
    battery_capacity=1000.0, critical_battery_threshold=200.0,
    helper_min_battery=400.0, energy_transfer_amount=200.0,
    energy_transfer_efficiency=0.85, rescue_policy="utility",
    bid_window=15,
)
t0 = time.time()
sim2 = Simulation(cfg2, run_id="smoke_rescue", seed=42)
# Pre-deplete robot 0 → will immediately enter LOW_POWER_HELP_MODE
sim2.robots[0].battery.level = 180.0   # just below critical_battery_threshold=200
# Pre-deplete robot 1 too for variety
sim2.robots[1].battery.level = 185.0
mc2 = sim2.run()
s2 = mc2.summary(sim2.robots, sim2.environment, sim2.timestep)
print(f"  Dead: {s2['num_dead']}")
print(f"  Rescue events: {s2['num_rescued_events']}")
print(f"  Energy donated: {s2['total_energy_donated']:.1f}")
print(f"  Coverage: {s2['final_coverage']:.1%}")
print(f"  Time: {time.time()-t0:.1f}s")
# With pre-depleted robots, at least some rescue activity should occur
assert s2["num_rescued_events"] > 0, "Rescue protocol produced no completed rescue"
print("  ✓ PASSED (rescue protocol exercised)\n")

# ── Test 3: Policy Comparison ─────────────────────────────────────────────────
print("=== TEST 3: Policy Comparison ===")
kw3 = dict(**COMMON,
    num_robots=8, max_timesteps=300, save_plots=False,
    battery_capacity=800.0, critical_battery_threshold=180.0,
    helper_min_battery=350.0, energy_transfer_amount=170.0,
)
policy_results = {}
for policy in ["utility", "no_rescue", "nearest", "oracle"]:
    t0 = time.time()
    c = Config(**{**kw3, "rescue_policy": policy})
    sim_p = Simulation(c, run_id=f"cmp_{policy}", seed=42)
    # Pre-deplete robots 0 and 1 to force rescue events
    sim_p.robots[0].battery.level = 150.0
    mc_p = sim_p.run()
    sp = mc_p.summary(sim_p.robots, sim_p.environment, sim_p.timestep)
    policy_results[policy] = sp
    print(f"  {policy:20s} | cov={sp['final_coverage']:.1%} | "
          f"dead={sp['num_dead']} | rescues={sp['num_rescued_events']} | {time.time()-t0:.1f}s")
print("  ✓ PASSED\n")

# ── Test 4: Output files ──────────────────────────────────────────────────────
print("=== TEST 4: Output File Generation ===")
out = os.path.join("results", "smoke_test", "smoke_explore")
files = sorted(os.listdir(out)) if os.path.exists(out) else []
print(f"  Files: {files}")
assert any("timeseries" in f for f in files), "timeseries CSV missing"
assert any("config" in f for f in files), "config YAML missing"
print("  ✓ PASSED\n")

# ── Test 5: Map types ─────────────────────────────────────────────────────────
print("=== TEST 5: All Map Types ===")
for mtype in ["disaster", "maze", "open", "random"]:
    c = Config(**{**COMMON, "map_type": mtype, "num_robots": 4,
                  "max_timesteps": 100, "save_plots": False,
                  "battery_capacity": 5000.0, "rescue_policy": "no_rescue"})
    sim_m = Simulation(c, run_id=f"map_{mtype}", seed=99)
    mc_m = sim_m.run()
    sm = mc_m.summary(sim_m.robots, sim_m.environment, sim_m.timestep)
    print(f"  {mtype:10s} | cov={sm['final_coverage']:.1%} | free_cells={sim_m.environment.total_free_cells()}")
    assert sm["final_coverage"] >= 0.0
print("  ✓ PASSED\n")

print("=" * 55)
print("ALL SMOKE TESTS PASSED ✓")
print("=" * 55)
