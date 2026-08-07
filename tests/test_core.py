from collections import deque

import pytest

from swarm_rescue import Config, Simulation
from swarm_rescue.environment import Environment


@pytest.mark.parametrize("seed", range(42, 50))
def test_all_victims_are_placed_in_reachable_space(seed):
    cfg = Config(
        map_width=40,
        map_height=40,
        obstacle_density=0.16,
        map_type="disaster",
        num_victims=5,
        random_seed=seed,
    )
    env = Environment(cfg, seed=seed)

    reachable = {env.bases[0]}
    queue = deque([env.bases[0]])
    while queue:
        r, c = queue.popleft()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nxt = (r + dr, c + dc)
            if nxt not in reachable and env.passable(*nxt):
                reachable.add(nxt)
                queue.append(nxt)

    assert len(env.victims) == cfg.num_victims
    assert set(env.victims) <= reachable


def test_rescue_protocol_completes_an_energy_transfer(tmp_path):
    cfg = Config(
        map_width=40,
        map_height=40,
        obstacle_density=0.15,
        num_robots=8,
        max_timesteps=300,
        battery_capacity=1000.0,
        critical_battery_threshold=200.0,
        helper_min_battery=400.0,
        energy_transfer_amount=200.0,
        energy_transfer_efficiency=0.85,
        rescue_policy="utility",
        bid_window=15,
        comm_range=14.0,
        sense_range=4.0,
        map_share_interval=40,
        save_plots=False,
        output_dir=str(tmp_path),
        experiment_name="rescue_test",
        random_seed=42,
    )
    sim = Simulation(cfg, run_id="rescue_test", seed=42)
    sim.robots[0].battery.level = 180.0
    sim.robots[1].battery.level = 185.0

    metrics = sim.run()
    summary = metrics.summary(sim.robots, sim.environment, sim.timestep)

    assert summary["num_rescued_events"] > 0
    assert summary["total_energy_donated"] > 0
    assert summary["victims_found"] > 0


def test_enabled_animation_creates_a_gif(tmp_path):
    cfg = Config(
        map_width=20,
        map_height=20,
        obstacle_density=0.10,
        map_type="open",
        num_victims=1,
        num_robots=3,
        max_timesteps=4,
        battery_capacity=1000.0,
        save_plots=False,
        save_animation=True,
        animation_format="gif",
        animation_fps=2,
        viz_interval=1,
        output_dir=str(tmp_path),
        experiment_name="animation_test",
        random_seed=42,
    )
    sim = Simulation(cfg, run_id="animated", seed=42)
    sim.run()

    gif = tmp_path / "animation_test" / "animated" / "simulation_animation.gif"
    assert gif.is_file()
    assert gif.stat().st_size > 0
