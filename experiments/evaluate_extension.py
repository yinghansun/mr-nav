import csv
import random
import time
from pathlib import Path

import numpy as np
import torch

from cfg.vessel_env_cfg import (
    VesselEnvCfg,
    VesselEnvActorCriticCfg,
)
from cfg.alg_cfg import PPOCfg, RunnerCfg
from alg.on_policy_runner import OnPolicyRunner
from experiments.extended_vessel_env import ExtendedVesselEnv


# Experiment configuration
SEED = 42
NUM_EPISODES = 100

MODEL_PATH = "./saved_model/VesselEnv/model_499.pt"

RESULT_DIR = Path("experiments/results")
RESULT_DIR.mkdir(parents=True, exist_ok=True)


# ID, name, flow_x, strength, strength_range
EXPERIMENTS = [
    ("E1", "Nominal baseline", 0.0, 1.0, None),
    ("E2", "Weak flow", 0.5, 1.0, None),
    ("E3", "Moderate flow", 1.0, 1.0, None),
    ("E4", "Strong flow", 1.5, 1.0, None),
    ("E5", "Weak actuation", 0.0, 0.5, None),
    ("E6", "Reduced actuation", 0.0, 0.75, None),
    ("E7", "Increased actuation", 0.0, 1.25, None),
    ("E8", "Combined weak flow", 0.5, 0.75, None),
    ("E9", "Combined moderate flow", 1.0, 0.75, None),
    ("E10", "Combined weak actuation", 1.0, 0.5, None),
    ("E11", "Random actuation", 0.0, 1.0, (0.5, 1.5)),
    ("E12", "Flow and random actuation", 1.0, 1.0, (0.5, 1.5)),
]


def set_seed():

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)


def save_csv(path, results):

    with open(path, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=results[0].keys(),
        )

        writer.writeheader()
        writer.writerows(results)


def evaluate_experiment(
    experiment_id,
    name,
    flow_x,
    strength,
    strength_range,
):

    set_seed()

    cfg = VesselEnvCfg()
    cfg.num_envs = 1

    env = ExtendedVesselEnv(
        cfg,
        flow_x=flow_x,
        flow_y=0.0,
        actuation_strength=strength,
        strength_range=strength_range,
    )

    runner = OnPolicyRunner(
        env,
        VesselEnvActorCriticCfg(),
        PPOCfg(),
        RunnerCfg(),
        visualize=False,
    )

    runner.load(
        MODEL_PATH,
        load_optimizer=False,
    )

    runner.alg.actor_critic.eval()
    runner.obs_normalizer.eval()

    results = []
    total_steps = 0

    evaluation_start = time.perf_counter()

    print(f"\n===== {experiment_id}: {name} =====")
    print("Flow:", flow_x)
    print("Actuation:", strength)
    print("Strength range:", strength_range)

    with torch.inference_mode():

        for episode in range(1, NUM_EPISODES + 1):

            env.actions.zero_()
            env.compute_observation()

            obs = env.get_observations()

            # Record strength before automatic reset
            actual_strength = (
                env.actuation_multiplier[0].item()
            )

            episode_start = time.perf_counter()

            steps = 0
            episode_reward = 0.0

            while True:

                normalized_obs = (
                    runner.obs_normalizer(obs)
                )

                actions = (
                    runner.alg.actor_critic.act(
                        normalized_obs
                    )
                )

                obs, rewards, dones, extras = (
                    env.step(actions)
                )

                steps += 1
                total_steps += 1

                episode_reward += rewards[0].item()

                if dones[0].item():

                    success = bool(
                        env.targets_reached[0].item()
                    )

                    collision = not bool(
                        env.in_vessel[0].item()
                    )

                    out_of_bounds = bool(
                        env.out_of_bound_buffer[0].item()
                    )

                    timeout = (
                        steps > env.max_episode_length
                    )

                    runtime = (
                        time.perf_counter()
                        - episode_start
                    )

                    results.append({
                        "experiment": experiment_id,
                        "episode": episode,
                        "flow_x": flow_x,
                        "actuation_strength": actual_strength,
                        "success": int(success),
                        "collision": int(collision),
                        "out_of_bounds": int(out_of_bounds),
                        "timeout": int(timeout),
                        "steps": steps,
                        "reward": episode_reward,
                        "runtime_seconds": runtime,
                    })

                    break

            if episode % 20 == 0:

                print(
                    f"Completed {episode}/{NUM_EPISODES}"
                )

    total_runtime = (
        time.perf_counter() - evaluation_start
    )

    save_csv(
        RESULT_DIR / f"{experiment_id}_episodes.csv",
        results,
    )

    summary = {
        "experiment": experiment_id,
        "name": name,
        "flow_x": flow_x,
        "actuation_strength": strength,
        "strength_range": str(strength_range),
        "episodes": NUM_EPISODES,

        "success_rate": (
            sum(r["success"] for r in results)
            / NUM_EPISODES * 100
        ),

        "collision_rate": (
            sum(r["collision"] for r in results)
            / NUM_EPISODES * 100
        ),

        "out_of_bounds_rate": (
            sum(r["out_of_bounds"] for r in results)
            / NUM_EPISODES * 100
        ),

        "timeout_rate": (
            sum(r["timeout"] for r in results)
            / NUM_EPISODES * 100
        ),

        "average_steps": (
            total_steps / NUM_EPISODES
        ),

        "average_reward": (
            sum(r["reward"] for r in results)
            / NUM_EPISODES
        ),

        "runtime_seconds": total_runtime,

        "steps_per_second": (
            total_steps / total_runtime
        ),
    }

    print(
        f"Success rate: "
        f"{summary['success_rate']:.2f}%"
    )

    print(
        f"Collision rate: "
        f"{summary['collision_rate']:.2f}%"
    )

    print(
        f"Out-of-bounds rate: "
        f"{summary['out_of_bounds_rate']:.2f}%"
    )

    print(
        f"Timeout rate: "
        f"{summary['timeout_rate']:.2f}%"
    )

    print(
        f"Average steps: "
        f"{summary['average_steps']:.2f}"
    )

    print(
        f"Runtime: {total_runtime:.2f}s"
    )

    return summary


def main():

    summaries = []

    start = time.perf_counter()

    for experiment in EXPERIMENTS:

        summary = evaluate_experiment(
            *experiment
        )

        summaries.append(summary)

        # Save progress after every condition
        save_csv(
            RESULT_DIR / "extension_summary.csv",
            summaries,
        )

        # Stop if nominal baseline does not match
        if summary["experiment"] == "E1":

            baseline_path = (
                RESULT_DIR / "baseline_100.csv"
            )

            with open(baseline_path) as file:
                original = list(csv.DictReader(file))

            with open(
                RESULT_DIR / "E1_episodes.csv"
            ) as file:
                extended = list(csv.DictReader(file))

            fields = [
                "success",
                "collision",
                "out_of_bounds",
                "timeout",
                "steps",
            ]

            equivalent = (
                len(original) == len(extended)
                and all(
                    a[field] == b[field]
                    for a, b in zip(original, extended)
                    for field in fields
                )
            )

            print(
                "Full episode baseline equivalence:",
                equivalent,
            )

            if not equivalent:

                print(
                    "Stopping: investigate baseline "
                    "differences before continuing."
                )

                return

    print("\n===== ALL EXPERIMENTS COMPLETED =====")

    print(
        f"Total runtime: "
        f"{time.perf_counter() - start:.2f}s"
    )

    print(
        "Summary saved to:",
        RESULT_DIR / "extension_summary.csv",
    )


if __name__ == "__main__":
    main()
