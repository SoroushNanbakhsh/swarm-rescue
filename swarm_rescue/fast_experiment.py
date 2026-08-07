"""
fast_experiment.py — Completes within bash timeout (< 30s).
4 robots, 30x30 map, 250 timesteps, 7 policies x 2 seeds.
"""
import os, time

from .config import Config
from .experiments import run_policy_experiment, ExperimentAggregator, _generate_all_plots

cfg = Config(
    num_robots=5, map_width=35, map_height=35,
    obstacle_density=0.14, map_type="disaster", num_victims=4,
    max_timesteps=250, battery_capacity=700.0,
    critical_battery_threshold=150.0, helper_min_battery=280.0,
    energy_transfer_amount=180.0, energy_transfer_efficiency=0.85,
    energy_transfer_duration=8, bid_window=12, max_relay_hops=4,
    move_energy_cost=2.0, comm_range=12.0, sense_range=5.0,
    map_share_interval=40, save_plots=True,
    output_dir="results", experiment_name="paper_results",
    visualize=False, save_animation=False,
    random_seed=42,
)

POLICIES = ["utility", "no_rescue", "nearest", "highest_battery", "random", "return_to_base", "oracle"]
SEEDS = [42, 43]

agg = ExperimentAggregator()
all_ts = {}
rescue_times_by_policy = {}

t_total = time.time()
print(f"Running {len(POLICIES)} policies × {len(SEEDS)} seeds  ({cfg.map_width}x{cfg.map_height}, {cfg.max_timesteps} steps)")
for policy in POLICIES:
    t0 = time.time()
    res = run_policy_experiment(cfg, policy, seeds=SEEDS, verbose=False)
    for s in res["summaries"]:
        agg.add(s)
    all_ts[policy] = res["timeseries"]
    rescue_times_by_policy[policy] = res["rescue_times"]

    covs  = [s["final_coverage"]     for s in res["summaries"]]
    deads = [s["num_dead"]           for s in res["summaries"]]
    rescs = [s["num_rescued_events"] for s in res["summaries"]]
    conns = [s["avg_connectivity"]   for s in res["summaries"]]

    import numpy as np
    print(f"  {policy:20s}  cov={np.mean(covs):.1%}±{np.std(covs):.1%}"
          f"  dead={np.mean(deads):.1f}  rescues={np.mean(rescs):.1f}"
          f"  conn={np.mean(conns):.1%}  ({time.time()-t0:.1f}s)")

out = os.path.join(cfg.output_dir, cfg.experiment_name)
os.makedirs(out, exist_ok=True)
agg.save_comparison_table(out)
agg.save_all_summaries(out)
_generate_all_plots(all_ts, rescue_times_by_policy, agg, out, "paper_results")
report = agg.generate_text_report(out)

print(f"\nTotal: {time.time()-t_total:.1f}s")
print("\n" + "="*60)
print(report)

print("\nOutput files:")
for f in sorted(os.listdir(out)):
    path = os.path.join(out, f)
    if os.path.isfile(path):
        kb = os.path.getsize(path) // 1024
        print(f"  {f}  ({kb}KB)" if kb > 0 else f"  {f}")
