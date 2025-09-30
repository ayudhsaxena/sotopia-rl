#!/usr/bin/env python3
"""
Compute average goal rewards for all episodes that share the same
(env_id, tag, model trio).

Usage:
    python avg_goal_reward.py \
        --env_id 01H7VFHNV13MHN97GAH73E3KM8 \
        --tag grpo_checkpoints_qwen2.5-7b_step_800_vs_gpt-4o-mini \
        --agent1_model custom/grpo_checkpoints_qwen2.5-7b-gpu0@http://localhost:8000/v1 \
        --agent2_model gpt-4o-mini \
        --env_model gpt-4o
"""

import argparse
import statistics
from typing import Any

from sotopia.database.logs import EpisodeLog

def _scalar_reward(r: Any) -> float:
    """
    EpisodeLog.rewards[i] is either a float or a tuple
    (score, detailed_breakdown_dict).
    We just need the scalar score.
    """
    if isinstance(r, (tuple, list)):
        return float(r[0])
    return float(r)

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--env_ids",
        nargs="+",
        required=True,
        help="Environment profile PKs. You can provide them as:\n"\
             "  • a single comma-separated string:  --env_ids id1,id2,id3\n"\
             "  • multiple shell tokens (commas outside quotes are ok):\n"\
             "      --env_ids \"id1\", \"id2\", id3",
    )
    parser.add_argument("--tag", default=None)
    parser.add_argument("--agent1_model", required=True)
    parser.add_argument("--agent2_model", required=True)
    parser.add_argument("--env_model",   required=True)
    args = parser.parse_args()

    # Flatten all provided tokens. Each token might itself contain comma-separated IDs.
    env_ids: list[str] = []
    for token in args.env_ids:
        env_ids.extend([e.strip() for e in token.split(',') if e.strip()])
     
    target_models = [ args.env_model, args.agent1_model, args.agent2_model]

    all_rewards_agent1: list[float] = []
    all_rewards_agent2: list[float] = []
    for env_id in env_ids:
        # Build the query for this env_id
        if args.tag:
            candidate_episodes = EpisodeLog.find(
                (EpisodeLog.environment == env_id) & (EpisodeLog.tag == args.tag)
            ).all()
        else:
            candidate_episodes = EpisodeLog.find(EpisodeLog.environment == env_id).all()
        
        # Filter by exact model trio
        episodes = [ep for ep in candidate_episodes if ep.models == target_models]

        if not episodes:
            print(f"[env {env_id}] No matching episodes found.")
            continue
        
        rewards_agent1: list[float] = []
        rewards_agent2: list[float] = []
        for ep in episodes:
            v1 = _scalar_reward(ep.rewards[0][1]['goal'])
            v2 = _scalar_reward(ep.rewards[1][1]['goal'])
            rewards_agent1.append(v1)
            rewards_agent2.append(v2)

        n = len(episodes)
        avg_agent1 = statistics.mean(rewards_agent1)
        avg_agent2 = statistics.mean(rewards_agent2)

        if n >= 2:
            std1_str = f"{statistics.stdev(rewards_agent1):.4f}"
            std2_str = f"{statistics.stdev(rewards_agent2):.4f}"
        else:
            std1_str = "N/A"
            std2_str = "N/A"

        print(f"[env {env_id}] matched {n} episodes – avg goal reward agent-1: {avg_agent1:.4f} (std {std1_str}), agent-2: {avg_agent2:.4f} (std {std2_str})")

        all_rewards_agent1.extend(rewards_agent1)
        all_rewards_agent2.extend(rewards_agent2)

    # Print overall average across all env_ids, if any episodes matched
    overall_n = len(all_rewards_agent1)
    if overall_n:
        print("----- OVERALL AVERAGE -----")
        print(f"Total episodes: {int(overall_n)}")
        overall_avg_agent1 = statistics.mean(all_rewards_agent1)
        overall_avg_agent2 = statistics.mean(all_rewards_agent2)
        if overall_n >= 2:
            overall_std1_str = f"{statistics.stdev(all_rewards_agent1):.4f}"
            overall_std2_str = f"{statistics.stdev(all_rewards_agent2):.4f}"
        else:
            overall_std1_str = "N/A"
            overall_std2_str = "N/A"

        print(f"Overall avg goal reward agent-1: {overall_avg_agent1:.4f} (std {overall_std1_str})")
        print(f"Overall avg goal reward agent-2: {overall_avg_agent2:.4f} (std {overall_std2_str})")
    else:
        print("No matching episodes found for any provided env_ids.")

if __name__ == "__main__":
    main()