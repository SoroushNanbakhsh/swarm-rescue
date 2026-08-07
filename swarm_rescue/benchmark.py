"""Reproducible multi-seed benchmark with 95% confidence intervals."""

import argparse
import os

import numpy as np
import pandas as pd
from scipy import stats

from .config import Config
from .experiments import run_full_comparison


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--seed-start", type=int, default=42)
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--experiment-name", default="benchmark_20_seeds")
    parser.add_argument(
        "--save-animations",
        action="store_true",
        help="Save one GIF per policy/seed run (large benchmarks create many files).",
    )
    parser.add_argument(
        "--scenario",
        choices=["standard", "energy-stress"],
        default="standard",
        help="Standard victim-search mission or a no-early-stop low-energy stress test.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    common = dict(
        num_robots=5,
        map_width=35,
        map_height=35,
        obstacle_density=0.14,
        map_type="disaster",
        num_victims=4,
        max_timesteps=250,
        battery_capacity=700.0,
        critical_battery_threshold=150.0,
        helper_min_battery=280.0,
        energy_transfer_amount=180.0,
        energy_transfer_efficiency=0.85,
        energy_transfer_duration=8,
        bid_window=12,
        max_relay_hops=4,
        move_energy_cost=2.0,
        comm_range=12.0,
        sense_range=5.0,
        map_share_interval=40,
        save_plots=True,
        output_dir=args.output_dir,
        experiment_name=args.experiment_name,
        visualize=False,
        save_animation=args.save_animations,
        random_seed=args.seed_start,
    )
    if args.scenario == "energy-stress":
        common.update(
            num_robots=6,
            map_width=30,
            map_height=30,
            num_victims=0,
            max_timesteps=300,
            battery_capacity=500.0,
            critical_battery_threshold=150.0,
            helper_min_battery=260.0,
            energy_transfer_amount=120.0,
            energy_transfer_overhead=15.0,
            battery_init_variance=0.5,
        )
    cfg = Config(**common)
    aggregator = run_full_comparison(
        cfg,
        num_seeds=args.seeds,
        seed_start=args.seed_start,
        verbose=False,
    )
    out_dir = os.path.join(args.output_dir, args.experiment_name)
    comparisons = build_paired_comparisons(
        pd.DataFrame(aggregator.summaries), reference_policy="utility"
    )
    comparisons.to_csv(os.path.join(out_dir, "paired_comparisons.csv"), index=False)


def build_paired_comparisons(
    summaries: pd.DataFrame,
    reference_policy: str = "utility",
) -> pd.DataFrame:
    """Compare a policy with every comparator using matched random seeds."""
    rows = []
    reference = summaries[summaries["policy"] == reference_policy].set_index("random_seed")
    metrics = ["final_coverage", "avg_connectivity", "num_dead"]
    for policy in sorted(set(summaries["policy"]) - {reference_policy}):
        comparator = summaries[summaries["policy"] == policy].set_index("random_seed")
        shared = reference.index.intersection(comparator.index)
        for metric in metrics:
            differences = (reference.loc[shared, metric] - comparator.loc[shared, metric]).dropna()
            n = len(differences)
            mean = float(differences.mean()) if n else np.nan
            if n > 1 and float(differences.std(ddof=1)) > 0:
                margin = float(stats.t.ppf(0.975, n - 1) * stats.sem(differences))
                p_value = float(stats.ttest_rel(
                    reference.loc[differences.index, metric],
                    comparator.loc[differences.index, metric],
                ).pvalue)
            else:
                margin = 0.0 if n else np.nan
                p_value = np.nan
            rows.append({
                "reference_policy": reference_policy,
                "comparator_policy": policy,
                "metric": metric,
                "num_paired_seeds": n,
                "mean_paired_difference": mean,
                "ci95_low": mean - margin,
                "ci95_high": mean + margin,
                "paired_t_test_p_value": p_value,
            })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    main()
