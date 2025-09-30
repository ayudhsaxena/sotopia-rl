import asyncio
import logging
import os
import subprocess
from datetime import datetime
from logging import FileHandler
from typing import Any, Generator, List, cast, Literal

import gin
from absl import flags
from rich.logging import RichHandler
from sotopia.agents import LLMAgent
from sotopia.database import (
    AgentProfile,
    EnvAgentComboStorage,
    EnvironmentProfile,
    EpisodeLog,
)
from sotopia.envs.evaluators import (
    EvaluationForTwoAgents,
    RuleBasedTerminatedEvaluator,
    EpisodeLLMEvaluator,
)
from sotopia.envs.parallel import ParallelSotopiaEnv
from sotopia.messages import AgentAction, Observation
from sotopia.samplers import BaseSampler, ConstraintBasedSampler, EnvAgentCombo
from sotopia.server import run_async_server
from sotopia.database import SotopiaDimensions 
from sotopia_conf.gin_utils import parse_gin_flags, run
from sotopia.generation_utils.enums import MentalStateGeneration
from tqdm import tqdm

LLM_Name = Literal[
    "together_ai/meta-llama/Llama-2-7b-chat-hf",
    "together_ai/meta-llama/Llama-2-70b-chat-hf",
    "together_ai/mistralai/Mixtral-8x22B-Instruct-v0.1",
    "together_ai/meta-llama/Llama-3-8b-chat-hf",
    "together_ai/meta-llama/Llama-3-70b-chat-hf",
    "together_ai/meta-llama/Meta-Llama-3.1-405B-Instruct-Turbo",
    "gpt-4o-mini",
    "gpt-3.5-turbo-16k-0613",
    "gpt-3.5-turbo-finetuned",
    "gpt-3.5-turbo-ft-MF",
    "gpt-4",
    "gpt-4-turbo-2024-04-09",
    "gpt-4o-2024-08-06",
    "gpt-4o-mini-2024-07-18",
    "human",
    "redis",
    "groq/llama3-70b-8192",
]

_DEFAULT_GIN_SEARCH_PATHS = [
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
]
FLAGS = flags.FLAGS

# date and message only
FORMAT = "%(asctime)s - %(levelname)s - %(name)s - %(message)s"

process = subprocess.Popen(
    ["git", "rev-parse", "HEAD"], shell=False, stdout=subprocess.PIPE
)
git_head_hash = process.communicate()[0].strip()

logging.basicConfig(
    level=15,
    format=FORMAT,
    datefmt="[%X]",
    handlers=[
        RichHandler(),
        FileHandler(
            datetime.now().strftime(
                f"./logs/%H_%M_%d_%m_%Y_{str(git_head_hash.decode('utf-8'))}.log"
            )
        ),
    ],
)

env_ids: list[str] = list(EnvironmentProfile.all_pks())
assert all(
    isinstance(env_id, str) for env_id in env_ids
), "env_ids should be a list of strings"


def check_existing_episodes(
    env_id: str,
    agent_ids: list[str],
    models: dict[str, LLM_Name],
    tag: str | None = None,
) -> bool:
    if tag:
        print(f"Checking for episodes with tag {tag}")
        existing_episode = EpisodeLog.find(
            (EpisodeLog.environment == env_id) & (EpisodeLog.tag == tag)
        ).all()
    else:
        existing_episode = EpisodeLog.find(EpisodeLog.environment == env_id).all()
    if existing_episode:
        for episode in existing_episode:
            assert isinstance(episode, EpisodeLog), "episode should be an EpisodeLog"
            if episode.agents == agent_ids and episode.models == list(models.values()):
                return True
        return False
    else:
        return False


def _sample_env_agent_combo_and_push_to_db(env_id: str) -> None:
    sampler = ConstraintBasedSampler[Observation, AgentAction](env_candidates=[env_id])
    env_agent_combo_list = list(
        sampler.sample(agent_classes=[LLMAgent] * 2, replacement=False)
    )
    for env, agent in env_agent_combo_list:
        EnvAgentComboStorage(
            env_id=env.profile.pk,
            agent_ids=[agent[0].profile.pk, agent[1].profile.pk],
        ).save()


@gin.configurable
def _iterate_env_agent_combo_not_in_db(
    model_names: dict[str, LLM_Name],
    env_ids: list[str] = [],
    tag: str | None = None,
    agent_mental_state_generation: dict[str, MentalStateGeneration] | None = None,
    agent_mental_state_window: dict[str, int | None] | None = None,
) -> Generator[EnvAgentCombo[Observation, AgentAction], None, None]:
    """We iterate over each environment and return the **first** env-agent combo that is not in the database."""
    if not env_ids:
        env_ids = list(EnvironmentProfile.all_pks())

    all_env_agent_combo_storage_list: List[EnvAgentComboStorage] = []
    for env_id in env_ids:
        assert env_id is not None, "env_id should not be None"
        env_agent_combo_storage_list = list(
            EnvAgentComboStorage.find(EnvAgentComboStorage.env_id == env_id).all()
        )
        assert env_agent_combo_storage_list, "env_agent_combo_storage_list should not be empty"
        # if not env_agent_combo_storage_list:
        #     _sample_env_agent_combo_and_push_to_db(env_id)
        #     env_agent_combo_storage_list = list(
        #         EnvAgentComboStorage.find(EnvAgentComboStorage.env_id == env_id).all()
        #     )
        #     assert env_agent_combo_storage_list

        # TODO (haofeiyu): we always choose the first env-agent combo to run
        # env_agent_combo_storage_list = sorted(
        #     env_agent_combo_storage_list, key=lambda x: x.pk
        # )[:2]

        for env_agent_combo_storage in env_agent_combo_storage_list:
            env_agent_combo_storage = cast(
                EnvAgentComboStorage, env_agent_combo_storage
            )
            agent_ids = env_agent_combo_storage.agent_ids
            if check_existing_episodes(env_id, agent_ids, model_names, tag):
                logging.info(
                    f"Episode for {env_id} with agents {agent_ids} using {list(model_names.values())} already exists"
                )
                print(f"Episode for {env_id} with agents {agent_ids} using {list(model_names.values())} already exists")
                continue
            else:
                all_env_agent_combo_storage_list.append(env_agent_combo_storage)
    print(f"Number of env agent combos to run: {len(all_env_agent_combo_storage_list)}")

    for env_agent_combo_storage in all_env_agent_combo_storage_list:
        env_profile = EnvironmentProfile.get(env_agent_combo_storage.env_id)
        env = ParallelSotopiaEnv(
            env_profile=env_profile,
            model_name=model_names["env"],
            action_order="round-robin",
            evaluators=[
                RuleBasedTerminatedEvaluator(max_turn_number=20, max_stale_turn=2),
            ],
            terminal_evaluators=[
                EpisodeLLMEvaluator(
                    model_name=model_names["env"],
                    response_format_class=EvaluationForTwoAgents[SotopiaDimensions]
                )
            ],
        )
        agent_profiles = [AgentProfile.get(id) for id in env_agent_combo_storage.agent_ids]

        agents: list[LLMAgent] = []
        for idx, (agent_profile, agent_model) in enumerate(
            zip(
                agent_profiles,
                [model_names["agent1"], model_names["agent2"]],
            )
        ):
            # Choose mental state for this agent based on index (agent1 -> idx 0, agent2 -> idx 1)
            ms_key = "agent1" if idx == 0 else "agent2"
            if agent_mental_state_generation is None:
                ms_value = MentalStateGeneration.NO_MENTAL_STATE
            else:
                ms_value = agent_mental_state_generation.get(ms_key, MentalStateGeneration.NO_MENTAL_STATE)
            # mental_state_window for this agent (optional)
            if agent_mental_state_window is None:
                ms_window_value: int | None = None
            else:
                ms_window_value = agent_mental_state_window.get(ms_key)

            agents.append(
                LLMAgent(
                    agent_profile=agent_profile,
                    model_name=agent_model,
                    mental_state_generation=ms_value,
                    mental_state_window=ms_window_value,
                )
            )
        yield env, agents


@gin.configurable
def run_async_server_in_batch(
    *,
    batch_size: int = 1,
    model_names: dict[str, LLM_Name] = {
        "env": "gpt-4",
        "agent1": "gpt-4o-mini",
        "agent2": "gpt-4o-mini",
    },
    tag: str | None = None,
    verbose: bool = False,
    agent_mental_state_generation: dict[str, MentalStateGeneration] = {
        "agent1": MentalStateGeneration.NO_MENTAL_STATE,
        "agent2": MentalStateGeneration.NO_MENTAL_STATE,
    },
    agent_mental_state_window: dict[str, int | None] = {
        "agent1": None,
        "agent2": None,
    },
) -> None:
    # Coerce possible string values to MentalStateGeneration enums for robustness with gin bindings
    agent_ms: dict[str, MentalStateGeneration] = {}
    for k, v in agent_mental_state_generation.items():
        if isinstance(v, str):
            try:
                agent_ms[k] = MentalStateGeneration[v]
            except KeyError:
                agent_ms[k] = MentalStateGeneration.NO_MENTAL_STATE
        else:
            agent_ms[k] = v
    print(f"Agent mental state generation: {agent_ms}")
    # Normalize window mapping to ensure keys exist and values are int | None
    agent_window: dict[str, int | None] = {}
    for k in ["agent1", "agent2"]:
        v = agent_mental_state_window.get(k) if agent_mental_state_window else None
        if v is None:
            agent_window[k] = None
        else:
            try:
                agent_window[k] = int(v)
            except (TypeError, ValueError):
                agent_window[k] = None
    if not verbose:
        logger = logging.getLogger()
        logger.setLevel(logging.CRITICAL)
        rich_handler = logger.handlers[0]
        logger.removeHandler(rich_handler)

    # we cannot get the exact length of the generator, we just give an estimate of the length
    env_agent_combo_iter = _iterate_env_agent_combo_not_in_db(
        model_names=model_names,
        tag=tag,
        agent_mental_state_generation=agent_ms,
        agent_mental_state_window=agent_window,
    )
    env_agent_combo_iter_length = sum(1 for _ in env_agent_combo_iter)

    env_agent_combo_iter = _iterate_env_agent_combo_not_in_db(
        model_names=model_names,
        tag=tag,
        agent_mental_state_generation=agent_ms,
        agent_mental_state_window=agent_window,
    )
    env_agent_combo_batch: list[EnvAgentCombo[Observation, AgentAction]] = []

    while True:
        for env_agent_combo in tqdm(
            env_agent_combo_iter,
            total=env_agent_combo_iter_length,
            desc="Running all envs in batch",
        ):
            env_agent_combo_batch.append(env_agent_combo)
            if len(env_agent_combo_batch) == batch_size:
                logging.info(
                    f"Running batch of {batch_size} episodes: {env_agent_combo_batch}"
                )
                asyncio.run(
                    run_async_server(
                        model_dict=model_names,
                        sampler=BaseSampler[Observation, AgentAction](),
                        env_agent_combo_list=env_agent_combo_batch,
                    )
                )
                env_agent_combo_batch = []
        else:
            if env_agent_combo_batch:
                logging.info(
                    f"Running batch of {batch_size} episodes: {env_agent_combo_batch}"
                )
                asyncio.run(
                    run_async_server(
                        model_dict=model_names,
                        sampler=BaseSampler[Observation, AgentAction](),
                        env_agent_combo_list=env_agent_combo_batch,
                    )
                )
            return


def main(_: Any) -> None:
    parse_gin_flags(
        # User-provided gin paths take precedence if relative paths conflict.
        FLAGS.gin_search_paths + _DEFAULT_GIN_SEARCH_PATHS,
        FLAGS.gin_file,
        FLAGS.gin_bindings,
    )
    run_async_server_in_batch()


if __name__ == "__main__":
    flags.DEFINE_multi_string(
        "gin_file",
        default=None,
        help="Path to gin configuration file. Multiple paths may be passed and "
        "will be imported in the given order, with later configurations  "
        "overriding earlier ones.",
    )

    flags.DEFINE_multi_string(
        "gin_bindings", default=[], help="Individual gin bindings."
    )

    flags.DEFINE_list(
        "gin_search_paths",
        default=["."],
        help="Comma-separated list of gin config path prefixes to be prepended "
        "to suffixes given via `--gin_file`. If a file appears in. Only the "
        "first prefix that produces a valid path for each suffix will be "
        "used.",
    )

    run(main)
