"""
main.py — Entry Point
======================
Usage examples:

    # Single run with default config (utility policy)
    python main.py

    # Single run with a different policy
    python main.py --policy nearest --seed 123

    # Full policy comparison (3 seeds per policy)
    python main.py --mode compare --seeds 3

    # Full research paper suite (slow!)
    python main.py --mode suite

    # Custom config file
    python main.py --config my_config.yaml --mode compare

    # Visualised single run (requires display or saves animation)
    python main.py --policy utility --visualize --save-animation
"""

import argparse
import os
import sys

from .config import Config
from .simulation import Simulation
from .experiments import run_full_comparison, run_standard_suite


# ── CLI Argument Parsing ──────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Swarm Rescue Simulation Framework",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--config", default=None,
                   help="Path to YAML config file.")
    p.add_argument("--mode", choices=["single", "compare", "suite"],
                   default="single",
                   help="Run mode: single run | full policy comparison | full suite.")
    p.add_argument("--policy",
                   choices=["utility","nearest","highest_battery","random",
                             "no_rescue","return_to_base","oracle"],
                   default="utility",
                   help="Rescue policy (used in single mode).")
    p.add_argument("--seed", type=int, default=42, help="Random seed.")
    p.add_argument("--seeds", type=int, default=3,
                   help="Number of random seeds for compare/suite mode.")
    p.add_argument("--robots", type=int, default=None,
                   help="Override number of robots.")
    p.add_argument("--timesteps", type=int, default=None,
                   help="Override maximum timesteps.")
    p.add_argument("--map-type",
                   choices=["disaster","maze","open","random"],
                   default=None,
                   help="Override map type.")
    p.add_argument("--comm-range", type=float, default=None,
                   help="Override communication range.")
    p.add_argument("--output-dir", default="results",
                   help="Output directory.")
    p.add_argument("--experiment-name", default="experiment",
                   help="Experiment name (subfolder under output-dir).")
    p.add_argument("--visualize", action="store_true",
                   help="Enable live/recorded visualisation.")
    animation = p.add_mutually_exclusive_group()
    animation.add_argument("--save-animation", dest="save_animation",
                           action="store_true",
                           help="Save a GIF/MP4 for every simulation run.")
    animation.add_argument("--no-animation", dest="save_animation",
                           action="store_false",
                           help="Disable animation export.")
    p.set_defaults(save_animation=None)
    p.add_argument("--no-plots", action="store_true",
                   help="Disable plot saving.")
    p.add_argument("--verbose", action="store_true", default=True,
                   help="Verbose output.")
    return p.parse_args()


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    # Load config
    if args.config and os.path.exists(args.config):
        config = Config.from_yaml(args.config)
        print(f"Loaded config from {args.config}")
    else:
        config = Config()
        print("Using default configuration.")

    # Apply CLI overrides
    overrides = {}
    if args.robots is not None:       overrides["num_robots"] = args.robots
    if args.timesteps is not None:    overrides["max_timesteps"] = args.timesteps
    if args.map_type is not None:     overrides["map_type"] = args.map_type
    if args.comm_range is not None:   overrides["comm_range"] = args.comm_range
    overrides["output_dir"]      = args.output_dir
    overrides["experiment_name"] = args.experiment_name
    overrides["random_seed"]     = args.seed
    overrides["save_plots"]      = not args.no_plots
    # Normal single/comparison runs produce GIFs by default. The research suite
    # can contain hundreds of runs, so animations there require an explicit flag.
    overrides["save_animation"] = (
        args.save_animation if args.save_animation is not None
        else args.mode in {"single", "compare"}
    )

    if args.mode == "single":
        overrides["rescue_policy"]   = args.policy
        overrides["visualize"]       = args.visualize

    config = config.copy(**overrides)

    print("\nConfiguration:")
    print(f"  map_type      = {config.map_type}  ({config.map_width}×{config.map_height})")
    print(f"  num_robots    = {config.num_robots}")
    print(f"  comm_range    = {config.comm_range}")
    print(f"  rescue_policy = {config.rescue_policy}")
    print(f"  max_timesteps = {config.max_timesteps}")
    print(f"  output_dir    = {config.output_dir}/{config.experiment_name}")
    print()

    # ── Run mode ─────────────────────────────────────────────────────────────

    if args.mode == "single":
        print(f"Running single simulation (policy={config.rescue_policy}, seed={args.seed})")
        sim = Simulation(config, run_id=f"{config.rescue_policy}_s{args.seed}",
                         seed=args.seed)
        mc = sim.run()
        summary = mc.summary(sim.robots, sim.environment, sim.timestep)
        print("\nSummary:")
        for k, v in summary.items():
            if isinstance(v, float):
                print(f"  {k:40s}: {v:.4f}")
            else:
                print(f"  {k:40s}: {v}")

        out = os.path.join(config.output_dir, config.experiment_name,
                           f"{config.rescue_policy}_s{args.seed}")
        mc.save_timeseries(out)

    elif args.mode == "compare":
        print(f"Running full policy comparison ({args.seeds} seeds per policy)")
        config = config.copy(visualize=False)
        run_full_comparison(
            config,
            num_seeds=args.seeds,
            seed_start=args.seed,
            verbose=args.verbose,
        )

    elif args.mode == "suite":
        print(f"Running full research suite ({args.seeds} seeds per experiment)")
        config = config.copy(visualize=False)
        run_standard_suite(config, verbose=args.verbose)

    print(f"\nDone. Results in: {config.output_dir}/{config.experiment_name}/")


if __name__ == "__main__":
    main()
