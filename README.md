# Swarm Rescue: Decentralized Multi-Robot Exploration

An experimental Python simulation framework for studying how battery-constrained robot swarms explore disaster environments, maintain communication, and rescue low-energy teammates.

![Swarm-rescue simulation](swarm_rescue/results/demo/rescue_demo.gif)

The simulator combines local sensing, occupancy-grid mapping, multi-hop communication, frontier-based exploration, battery dynamics, and decentralized helper selection. It includes seven rescue strategies, seeded experiments, automated metrics, GIF animation for every normal run, and publication-ready plots.

> **Project status:** Research prototype. The simulation is reproducible and its smoke suite passes, but it uses grid-world abstractions and should not be interpreted as hardware validation.

## Why this project is interesting

In a long-running search-and-rescue mission, sending the closest robot to help is not always the best decision. That robot may be low on energy, may be an important communications relay, or may have to abandon a valuable exploration route. This project makes those trade-offs measurable.

The proposed `utility` policy scores candidate helpers using:

- remaining battery;
- distance to the low-power robot;
- estimated travel and transfer cost;
- mission disruption;
- relay importance; and
- expected connectivity benefit.

It can be compared against nearest-helper, highest-battery, random, no-rescue, return-to-base, and centralized oracle baselines.

## Highlights

- Decentralized finite-state robot controllers
- A* navigation and frontier-based exploration
- Local occupancy maps with peer-to-peer map sharing
- Range-limited, lossy, multi-hop communication
- Battery consumption and robot-to-robot energy transfer
- Disaster, maze, open, and random environments
- Reproducible policy comparisons across random seeds
- CSV metrics, final-map images, animations, and comparison plots

## System overview

```mermaid
flowchart LR
    E["Environment"] --> S["Local sensing"]
    S --> M["Robot-local maps"]
    M --> P["Frontier planning"]
    P --> A["Movement and exploration"]
    C["Multi-hop communication"] --> M
    B["Battery state"] --> H{"Help required?"}
    H -->|No| A
    H -->|Yes| R["Helper-selection policy"]
    R --> T["Travel and energy transfer"]
    T --> A
    A --> X["Metrics and visualizations"]
```

## Quick start

Requirements: Python 3.10 or newer.

```bash
git clone https://github.com/SoroushNanbakhsh/swarm-rescue.git
cd swarm-rescue

python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -e .

swarm-rescue --policy utility --seed 42
```

Results are written beneath the selected output directory. Normal single and comparison runs save a GIF automatically.

## Usage

Run one simulation:

```bash
swarm-rescue --policy nearest --seed 123
```

Compare every policy across three seeds:

```bash
swarm-rescue --mode compare --seeds 3 --seed 42
```

This creates one GIF inside every policy/seed run directory. Large research benchmarks keep animations off unless `--save-animations` is passed explicitly.

GIFs are enabled by default. To explicitly request one—or override a configuration file that disables them—use:

```bash
swarm-rescue --policy utility --visualize --save-animation
```

Disable animation when you only need numeric results:

```bash
swarm-rescue --policy utility --no-animation
```

Use a custom configuration:

```bash
swarm-rescue --config swarm_rescue/config.yaml --robots 12 --timesteps 1500 --map-type maze
```

The equivalent source-tree command is `python -m swarm_rescue`. See every option with `swarm-rescue --help`.

## Rescue policies

| Policy | Selection behavior | Role |
|---|---|---|
| `utility` | Weighted battery, distance, cost, relay, and connectivity score | Proposed decentralized method |
| `nearest` | Selects the closest eligible helper | Distance baseline |
| `highest_battery` | Selects the eligible robot with most energy | Energy baseline |
| `random` | Randomly bids among eligible helpers | Stochastic baseline |
| `no_rescue` | Ignores help requests | Negative control |
| `return_to_base` | Low-power robots navigate toward base | Recovery baseline |
| `oracle` | Uses global swarm state to choose a helper | Centralized upper-bound comparator |

## Configuration

The default experiment is defined in [`swarm_rescue/config.yaml`](swarm_rescue/config.yaml). Important groups include:

- environment size, obstacle density, victims, and map type;
- swarm size, sensing range, and communication range;
- battery costs, thresholds, and transfer efficiency;
- utility-policy weights;
- run length, seed, visualization, and output options.

CLI arguments override the loaded YAML values.

## Evaluation

Two matched-seed benchmarks were run over all seven policies using seeds 42–61: **140 standard-mission runs** and **140 energy-stress runs**. Reported intervals are two-sided 95% Student-*t* confidence intervals. Paired comparisons use the same generated map for each policy.

### Standard victim-search mission

The victim-placement regression fix produced 546 reachable victim instances, of which 392 were detected. The policies had effectively identical mean final coverage because missions usually completed before batteries became critical.

| Policy | Final coverage, mean (95% CI) | Victims found | Rescues/run |
|---|---:|---:|---:|
| Utility | 87.1% (79.4–94.8) | 2.80 | 0.10 |
| Nearest | 87.1% (79.4–94.9) | 2.80 | 0.15 |
| Highest battery | 87.1% (79.4–94.9) | 2.80 | 0.15 |
| Random | 87.1% (79.4–94.8) | 2.80 | 0.10 |
| No rescue | 87.1% (79.4–94.8) | 2.80 | 0.00 |
| Return to base | 87.2% (79.5–94.9) | 2.80 | 0.00 |
| Oracle | 87.1% (79.4–94.8) | 2.80 | 0.10 |

### Low-energy stress scenario

The stress scenario disables victim-based early stopping, uses heterogeneous initial batteries, and runs every policy for 300 steps. It is designed to exercise energy-rescue behavior, not to represent an ordinary victim-search mission.

| Policy | Final coverage, mean (95% CI) | Connectivity | Rescues/run |
|---|---:|---:|---:|
| Utility | 93.6% (86.4–100.0) | 74.1% | 1.05 |
| Nearest | 94.1% (87.2–100.0) | 77.9% | 1.60 |
| Highest battery | 94.5% (87.7–100.0) | 77.5% | 1.40 |
| Random | 92.7% (85.6–99.8) | 77.7% | 1.00 |
| No rescue | 90.4% (83.1–97.6) | 70.9% | 0.00 |
| Return to base | 91.1% (84.0–98.1) | 72.7% | 0.00 |
| Oracle | 94.5% (87.7–100.0) | 76.5% | 1.15 |

On matched seeds, utility improved coverage over no-rescue by **3.2 percentage points** (95% CI 0.1–6.3; paired *t*-test p=0.042) and over return-to-base by **2.5 points** (95% CI 0.0–4.9; p=0.049). It did not significantly outperform nearest, highest-battery, random, or oracle. This supports the value of peer energy rescue under stress, while leaving room to improve the proposed utility function.

![Energy-stress coverage comparison](swarm_rescue/results/energy_stress_20_seeds/energy_stress_20_seeds_cmp_final_coverage.png)

Reproduce either benchmark:

```bash
python -m swarm_rescue.benchmark --scenario standard --seeds 20 \
  --output-dir swarm_rescue/results --experiment-name benchmark_20_seeds

python -m swarm_rescue.benchmark --scenario energy-stress --seeds 20 \
  --output-dir swarm_rescue/results --experiment-name energy_stress_20_seeds
```

Aggregated data, confidence intervals, paired comparisons, and plots are retained under [`swarm_rescue/results`](swarm_rescue/results).

## Validation

```bash
python -m pip install -e ".[dev]"
pytest
python -m swarm_rescue.smoke_test
```

The pytest regression suite verifies victim reachability and completed energy transfers. The broader smoke suite checks exploration coverage, metric ranges, policy comparisons, generated files, and all four environment types. GitHub Actions runs the regression suite on Python 3.10 and 3.12.

## Project structure

```text
swarm_rescue/
├── __main__.py          # python -m swarm_rescue entry point
├── benchmark.py         # 20-seed benchmark and paired statistics
├── main.py              # command-line entry point
├── simulation.py        # simulation lifecycle
├── robot.py             # robot state machine and behavior
├── communication.py     # message delivery and connectivity
├── environment.py       # map generation and sensing
├── planner.py           # A* and frontier planning
├── rescue_policy.py     # helper-selection strategies
├── metrics.py           # metrics and aggregation
├── experiments.py       # repeated experiments and ablations
├── visualization.py     # plots, maps, and animation
├── config.py/yaml       # typed configuration and defaults
└── results/             # selected reproducible artifacts
tests/                   # deterministic regression tests
pyproject.toml           # package metadata and CLI entry point
```

## Current limitations

- Discrete grid motion rather than continuous robot dynamics
- Simplified line-of-sight sensing without sensor noise
- Distance-based communication rather than a physical radio model
- Energy transfer requires close robot proximity
- Full-map sharing rather than compressed map updates
- The present 20-seed benchmark is still modest for subtle policy differences

Natural next steps include ROS 2/Gazebo validation, realistic wireless and sensor models, heterogeneous robots, benchmark disaster maps, and confidence intervals over larger experiment sets.

## Contributing

Issues and pull requests are welcome. For substantial changes, open an issue first and describe the experiment, expected behavior, and validation plan. Keep experiments reproducible by recording configuration and random seeds.

## Citation

If you use this simulator in academic work, cite the repository URL and the release or commit used. A formal citation file can be added when an associated paper or archived release receives a DOI.

## License

Released under the [MIT License](LICENSE).
