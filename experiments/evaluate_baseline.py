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
from env.vessel_env import VesselEnv
from alg.on_policy_runner import OnPolicyRunner


# Experiment configuration
SEED = 42
NUM_EPISODES = 100
MODEL_PATH = "./saved_model/VesselEnv/model_499.pt"
RESULT_PATH = Path("experiments/results/baseline_100.csv")

# Reproducibility
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# Initialize environment
env_cfg = VesselEnvCfg()
env_cfg.num_envs = 1

env = VesselEnv(env_cfg)

# Initialize pretrained policy
runner = OnPolicyRunner(
    env,
    VesselEnvActorCriticCfg(),
    PPOCfg(),
    RunnerCfg(),
    visualize=False,
)

runner.load(MODEL_PATH, load_optimizer=False)
runner.alg.actor_critic.eval()
runner.obs_normalizer.eval()

print("\nStarting baseline evaluation")
print("Device:", env.device)
print("Episodes:", NUM_EPISODES)
print("Seed:", SEED)

results = []
total_steps = 0
evaluation_start = time.perf_counter()

with torch.inference_mode():

    for episode in range(1, NUM_EPISODES + 1):

        # Compute observation for current initial state
        env.actions.zero_()
        env.compute_observation()
        obs = env.get_observations()

        episode_start = time.perf_counter()
        episode_reward = 0.0
        steps = 0

        while True:

            normalized_obs = runner.obs_normalizer(obs)

            # Sample actions from released policy
            actions = runner.alg.actor_critic.act(
                normalized_obs
            )

            obs, rewards, dones, extras = env.step(
                actions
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
                    time.perf_counter() - episode_start
                )

                results.append({
                    "episode": episode,
                    "success": int(success),
                    "collision": int(collision),
                    "out_of_bounds": int(out_of_bounds),
                    "timeout": int(timeout),
                    "steps": steps,
                    "reward": episode_reward,
                    "runtime_seconds": runtime,
                })

                print(
                    f"Episode {episode}/{NUM_EPISODES} | "
                    f"Success: {success} | "
                    f"Collision: {collision} | "
                    f"Out of bounds: {out_of_bounds} | "
                    f"Timeout: {timeout} | "
                    f"Steps: {steps} | "
                    f"Runtime: {runtime:.2f}s"
                )

                break

# Total evaluation runtime
total_runtime = (
    time.perf_counter() - evaluation_start
)

# Save results
RESULT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True,
)

with open(RESULT_PATH, "w", newline="") as file:

    writer = csv.DictWriter(
        file,
        fieldnames=results[0].keys(),
    )

    writer.writeheader()
    writer.writerows(results)

# Calculate summary metrics
success_rate = (
    sum(r["success"] for r in results)
    / NUM_EPISODES * 100
)

collision_rate = (
    sum(r["collision"] for r in results)
    / NUM_EPISODES * 100
)

timeout_rate = (
    sum(r["timeout"] for r in results)
    / NUM_EPISODES * 100
)

out_of_bounds_rate = (
    sum(r["out_of_bounds"] for r in results)
    / NUM_EPISODES * 100
)

print("\n========== BASELINE RESULTS ==========")

print(f"Episodes: {NUM_EPISODES}")
print(f"Success rate: {success_rate:.2f}%")
print(f"Collision rate: {collision_rate:.2f}%")
print(f"Timeout rate: {timeout_rate:.2f}%")
print(f"Out-of-bounds rate: {out_of_bounds_rate:.2f}%")
print(f"Average episode length: {total_steps / NUM_EPISODES:.2f}")
print(f"Total simulation steps: {total_steps}")
print(f"Total evaluation runtime: {total_runtime:.2f}s")
print(f"Steps per second: {total_steps / total_runtime:.2f}")
print(f"Results saved to: {RESULT_PATH}")
