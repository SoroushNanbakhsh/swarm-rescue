"""
run_experiment.py — Full paper-quality experiment run.
Runs all 7 policies × 3 seeds and generates plots + summary.
~3-5 minutes total.
"""
from .config import Config
from .experiments import run_full_comparison

cfg = Config(
    num_robots=10,
    map_width=60, map_height=60,
    obstacle_density=0.16,
    map_type="disaster",
    num_victims=8,
    max_timesteps=1500,
    battery_capacity=1000.0,
    critical_battery_threshold=200.0,
    helper_min_battery=380.0,
    energy_transfer_amount=260.0,
    energy_transfer_efficiency=0.85,
    energy_transfer_overhead=25.0,
    energy_transfer_duration=12,
    move_energy_cost=2.0,
    comm_energy_cost=0.3,
    sense_energy_cost=0.1,
    relay_energy_cost=0.4,
    low_power_energy_cost=0.15,
    idle_energy_cost=0.05,
    comm_range=14.0,
    sense_range=5.0,
    bid_window=20,
    map_share_interval=30,
    visualize=False,
    save_animation=False,
    save_plots=True,
    output_dir="results",
    experiment_name="paper_experiment",
)

run_full_comparison(cfg, num_seeds=3, seed_start=42, verbose=True)
print("\nDone. Check results/paper_experiment/ for plots and tables.")
