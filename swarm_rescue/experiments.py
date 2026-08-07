"""
experiments.py — Multi-Seed Experiment Runner and Comparison
=============================================================
Runs systematic experiments across:
  - All 7 rescue policies
  - Multiple random seeds
  - Configurable ablation parameters

Aggregates results and generates publication-quality comparison plots.
"""

from __future__ import annotations
import os
import time
from typing import Dict, List, Optional, Any
import numpy as np
import pandas as pd
from tqdm import tqdm

from .config import Config
from .simulation import Simulation
from .metrics import ExperimentAggregator
from .visualization import (plot_results, plot_rescue_response_times,
                            plot_comparison_bar, plot_ablation)


# ── All policies to compare ───────────────────────────────────────────────────

ALL_POLICIES = [
    "utility",
    "nearest",
    "highest_battery",
    "random",
    "no_rescue",
    "return_to_base",
    "oracle",
]


# ── Single-Policy, Multi-Seed Run ─────────────────────────────────────────────

def run_policy_experiment(
    base_config: Config,
    policy: str,
    seeds: List[int],
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Run `policy` across multiple seeds.
    Returns:
      - "summaries": list of per-run summary dicts
      - "timeseries": aggregated (mean/std) timeseries DataFrame
      - "rescue_times": list of rescue response times
    """
    summaries = []
    all_ts: List[pd.DataFrame] = []
    rescue_times: List[float] = []

    for i, seed in enumerate(seeds):
        run_id = f"{policy}_seed{seed}"
        cfg = base_config.copy(
            rescue_policy=policy,
            random_seed=seed,
            experiment_name=base_config.experiment_name,
            visualize=False,
            save_animation=base_config.save_animation,
            save_plots=False,
        )
        if verbose:
            print(f"  [{policy}] seed={seed} ({i+1}/{len(seeds)})")

        try:
            sim = Simulation(cfg, run_id=run_id, seed=seed)
            mc = sim.run()
            summary = mc.summary(sim.robots, sim.environment, sim.timestep)
            summaries.append(summary)
            all_ts.append(mc.get_dataframe())
            rescue_times.extend([e["response_time_steps"] for e in mc.rescue_events])
        except Exception as e:
            print(f"    ERROR in {run_id}: {e}")
            import traceback; traceback.print_exc()

    # Aggregate timeseries
    agg_ts = _aggregate_timeseries(all_ts) if all_ts else pd.DataFrame()

    return {
        "policy": policy,
        "summaries": summaries,
        "timeseries": agg_ts,
        "rescue_times": rescue_times,
    }


# ── Full Policy Comparison ────────────────────────────────────────────────────

def run_full_comparison(
    base_config: Config,
    policies: Optional[List[str]] = None,
    num_seeds: int = 3,
    seed_start: int = 42,
    verbose: bool = True,
) -> ExperimentAggregator:
    """
    Compare all (or selected) policies across `num_seeds` seeds.
    Saves all results and plots to output_dir/experiment_name/.
    """
    if policies is None:
        policies = ALL_POLICIES

    seeds = list(range(seed_start, seed_start + num_seeds))
    out_dir = os.path.join(base_config.output_dir, base_config.experiment_name)
    os.makedirs(out_dir, exist_ok=True)

    aggregator = ExperimentAggregator()
    all_timeseries: Dict[str, pd.DataFrame] = {}
    rescue_times_by_policy: Dict[str, List[float]] = {}

    print(f"\n{'='*60}")
    print(f"EXPERIMENT: {base_config.experiment_name}")
    print(f"Policies:   {policies}")
    print(f"Seeds:      {seeds}")
    print(f"{'='*60}\n")

    t_total = time.time()

    for policy in tqdm(policies, desc="Policies", unit="policy"):
        t0 = time.time()
        if verbose:
            print(f"\n── Policy: {policy} ──")
        result = run_policy_experiment(base_config, policy, seeds, verbose=verbose)

        for s in result["summaries"]:
            aggregator.add(s)

        all_timeseries[policy] = result["timeseries"]
        rescue_times_by_policy[policy] = result["rescue_times"]

        # Save per-policy timeseries
        if not result["timeseries"].empty:
            path = os.path.join(out_dir, f"timeseries_{policy}.csv")
            result["timeseries"].to_csv(path, index=False)

        if verbose:
            print(f"    Done in {time.time()-t0:.1f}s")

    print(f"\nAll policies done in {time.time()-t_total:.1f}s\n")

    # Save comparison table
    aggregator.save_comparison_table(out_dir)
    aggregator.save_all_summaries(out_dir)

    # Generate plots
    if base_config.save_plots:
        print("Generating plots...")
        _generate_all_plots(
            all_timeseries, rescue_times_by_policy, aggregator,
            out_dir, base_config.experiment_name,
        )

    # Text report
    report = aggregator.generate_text_report(out_dir)
    print("\n" + report)

    return aggregator


# ── Ablation Studies ──────────────────────────────────────────────────────────

def run_ablation_study(
    base_config: Config,
    param_name: str,
    param_values: List[Any],
    metric_name: str = "final_coverage",
    policy: str = "utility",
    num_seeds: int = 3,
    seed_start: int = 42,
    verbose: bool = True,
) -> Dict[Any, float]:
    """
    Sweep one parameter over param_values and record metric_name.
    Returns dict: param_value → mean metric.
    """
    seeds = list(range(seed_start, seed_start + num_seeds))
    out_dir = os.path.join(base_config.output_dir, base_config.experiment_name, "ablation")
    os.makedirs(out_dir, exist_ok=True)
    results: Dict[Any, Dict] = {}

    print(f"\n── Ablation: {param_name} ──")
    for val in tqdm(param_values, desc=param_name):
        overrides = {param_name: val, "rescue_policy": policy,
                     "experiment_name": f"{base_config.experiment_name}_ablation",
                     "save_plots": False}
        cfg = base_config.copy(**overrides)
        run_result = run_policy_experiment(cfg, policy, seeds, verbose=False)
        summaries = run_result["summaries"]
        if summaries:
            mean_val = float(np.mean([s.get(metric_name, 0) for s in summaries]))
        else:
            mean_val = 0.0
        results[val] = {metric_name: mean_val}
        if verbose:
            print(f"  {param_name}={val}: {metric_name}={mean_val:.4f}")

    # Plot ablation
    if base_config.save_plots:
        plot_ablation(results, param_name, metric_name, out_dir,
                      experiment_name=base_config.experiment_name)

    return {k: v[metric_name] for k, v in results.items()}


# ── Standard Experiment Suite ─────────────────────────────────────────────────

def run_standard_suite(base_config: Config, verbose: bool = True):
    """
    Run the full standard experiment suite for a research paper:
      1. Full policy comparison (all 7 methods)
      2. Ablation: swarm size
      3. Ablation: communication range
      4. Ablation: obstacle density
      5. Ablation: battery capacity
      6. Ablation: energy transfer efficiency
    """
    print("\n" + "="*60)
    print("RUNNING STANDARD RESEARCH EXPERIMENT SUITE")
    print("="*60)

    num_seeds = getattr(base_config, "num_seeds", 3)

    # 1. Full comparison
    run_full_comparison(base_config, num_seeds=num_seeds, verbose=verbose)

    # 2. Ablation: swarm size
    run_ablation_study(
        base_config, "num_robots", [5, 10, 15, 20, 30],
        metric_name="final_coverage", num_seeds=num_seeds,
    )

    # 3. Ablation: communication range
    run_ablation_study(
        base_config, "comm_range", [6.0, 10.0, 14.0, 18.0, 22.0],
        metric_name="avg_connectivity", num_seeds=num_seeds,
    )

    # 4. Ablation: obstacle density
    run_ablation_study(
        base_config, "obstacle_density", [0.05, 0.10, 0.15, 0.20, 0.25],
        metric_name="final_coverage", num_seeds=num_seeds,
    )

    # 5. Ablation: battery capacity
    run_ablation_study(
        base_config, "battery_capacity", [500.0, 750.0, 1000.0, 1500.0, 2000.0],
        metric_name="num_dead", num_seeds=num_seeds,
    )

    # 6. Ablation: energy transfer efficiency
    run_ablation_study(
        base_config, "energy_transfer_efficiency",
        [0.6, 0.7, 0.8, 0.85, 0.9, 0.95],
        metric_name="num_rescued_events", num_seeds=num_seeds,
    )

    print("\nFull suite complete. Results saved to:", base_config.output_dir)


# ── Utilities ─────────────────────────────────────────────────────────────────

def _aggregate_timeseries(dfs: List[pd.DataFrame]) -> pd.DataFrame:
    """
    Aggregate multiple run DataFrames into mean ± std per timestep.
    """
    if not dfs:
        return pd.DataFrame()

    # Align on timestep
    max_t = max(df["timestep"].max() for df in dfs if not df.empty)
    min_t = min(df["timestep"].min() for df in dfs if not df.empty)

    numeric_cols = [c for c in dfs[0].columns
                    if c not in ("timestep", "run_id")
                    and pd.api.types.is_numeric_dtype(dfs[0][c])]

    agg_rows = []
    for t in range(min_t, max_t + 1):
        row = {"timestep": t}
        for col in numeric_cols:
            vals = []
            for df in dfs:
                sub = df[df["timestep"] == t]
                if not sub.empty:
                    vals.append(float(sub[col].iloc[0]))
            if vals:
                row[f"{col}_mean"] = np.mean(vals)
                row[f"{col}_std"] = np.std(vals)
        agg_rows.append(row)

    return pd.DataFrame(agg_rows)


def _generate_all_plots(
    all_timeseries: Dict[str, pd.DataFrame],
    rescue_times_by_policy: Dict[str, List[float]],
    aggregator: ExperimentAggregator,
    out_dir: str,
    experiment_name: str,
):
    """Generate all paper-ready plots."""
    # Rename columns for compatibility (add _mean suffix if not present)
    ts_renamed = {}
    for policy, df in all_timeseries.items():
        if df.empty:
            continue
        renamed = df.copy()
        for col in df.columns:
            if col not in ("timestep", "run_id") and not col.endswith("_mean") and \
               not col.endswith("_std"):
                if col + "_mean" not in df.columns:
                    renamed = renamed.rename(columns={col: col + "_mean"})
        ts_renamed[policy] = renamed

    plot_results(ts_renamed, out_dir, experiment_name)
    plot_rescue_response_times(rescue_times_by_policy, out_dir, experiment_name)

    # Comparison bars
    comp_df = aggregator.build_comparison_table()
    if not comp_df.empty and "policy" in comp_df.columns:
        for metric, label in [
            ("final_coverage_mean", "Final Coverage (fraction)"),
            ("num_dead_mean",       "Average Robot Deaths"),
            ("avg_connectivity_mean", "Average Connectivity Ratio"),
        ]:
            if metric in comp_df.columns:
                std_col = metric.replace("_mean", "_std")
                plot_comparison_bar(
                    comp_df, metric, std_col,
                    ylabel=label,
                    title=f"Comparison: {label}",
                    output_dir=out_dir,
                    filename=f"{experiment_name}_cmp_{metric.replace('_mean','')}",
                )
