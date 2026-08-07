"""
quick_experiment.py — Fast paper-quality experiment (< 30s).
Runs 5 policies × 2 seeds and generates all plots + comparison table.
"""
import os, numpy as np

from .config import Config
from .experiments import run_policy_experiment, ExperimentAggregator, _generate_all_plots

cfg = Config(
    num_robots=6, map_width=40, map_height=40,
    obstacle_density=0.16, map_type="disaster", num_victims=5,
    max_timesteps=400, battery_capacity=800.0,
    critical_battery_threshold=180.0, helper_min_battery=320.0,
    energy_transfer_amount=200.0, energy_transfer_efficiency=0.85,
    energy_transfer_duration=10, bid_window=15, max_relay_hops=5,
    move_energy_cost=2.0, comm_range=14.0, sense_range=5.0,
    map_share_interval=40, save_plots=True,
    output_dir="results", experiment_name="paper_results",
    visualize=False, save_animation=False,
    random_seed=42,
)

POLICIES = ["utility", "no_rescue", "nearest", "highest_battery", "random", "return_to_base", "oracle"]
SEEDS = [42, 43, 44]

agg = ExperimentAggregator()
all_ts = {}
rescue_times_by_policy = {}

print(f"Running {len(POLICIES)} policies × {len(SEEDS)} seeds...")
for policy in POLICIES:
    res = run_policy_experiment(cfg, policy, seeds=SEEDS, verbose=False)
    for s in res["summaries"]:
        agg.add(s)
    all_ts[policy] = res["timeseries"]
    rescue_times_by_policy[policy] = res["rescue_times"]

    covs  = [s["final_coverage"]       for s in res["summaries"]]
    deads = [s["num_dead"]             for s in res["summaries"]]
    rescs = [s["num_rescued_events"]   for s in res["summaries"]]
    conns = [s["avg_connectivity"]     for s in res["summaries"]]

    print(f"  {policy:20s}  cov={np.mean(covs):.1%}±{np.std(covs):.0%}"
          f"  dead={np.mean(deads):.1f}  rescues={np.mean(rescs):.1f}"
          f"  conn={np.mean(conns):.1%}")

out = os.path.join(cfg.output_dir, cfg.experiment_name)
os.makedirs(out, exist_ok=True)

agg.save_comparison_table(out)
agg.save_all_summaries(out)
_generate_all_plots(all_ts, rescue_times_by_policy, agg, out, "paper_results")
report = agg.generate_text_report(out)

print("\n" + "="*60)
print(report)
print("\nOutput files:")
for f in sorted(os.listdir(out)):
    print(f"  results/paper_results/{f}")
