import copy
import json
import os
from typing import Any, List, Tuple, Optional, Dict
import asyncio

import fsspec
import gcsfs
from omegaconf import DictConfig, OmegaConf
import yaml
import ray

from era.utils.patch import apply_patch
from era.utils.mini_swe import evaluate_trajectory, get_sb_environment
from era.agent.agent_with_summarizer import DefaultAgentWithSummarizer

from minisweagent.models import get_model
from minisweagent.config import get_config_path

from skyrl_train.generators.skyrl_gym_generator import (
    SkyRLGymGenerator,
    GeneratorOutput,
    GeneratorInput,
)
from skyrl_train.generators.base import TrajectoryID, TrainingPhase, BatchMetadata
from skyrl_train.inference_engines.base import ConversationType
from skyrl_train.inference_engines.inference_engine_client import InferenceEngineClient
from skyrl_train.inference_engines.utils import get_sampling_params_for_backend
from skyrl_train.generators.utils import (
    get_rollout_metrics,
    encode_messages_subset,
)

from era.rewards import get_reward_function

import litellm
litellm._turn_on_debug()

@ray.remote(num_cpus=0.01, max_retries=0)
def single_rollout(
    instance: dict,
    agent_cfg: dict,
    summarizer_model_name: str,
    summarizer_base_url: str,
    summarizer_api_key: str,
    summarizer_cfg: dict,
    deliberator_model_name: str,
    deliberator_base_url: str,
    deliberator_api_key: str,
    # deliberator_cfg: dict,
    data_source: str,
    # sampling_params: dict,
    # trajectory_id: Union[TrajectoryID, Any],
    # max_iteration_per_run: int = 10,
):

    cwd = agent_cfg.get("environment", {}).get("cwd", "/testbed/")

    deliberator_config = agent_cfg.get("model", {})
    if "model_kwargs" not in deliberator_config:
        deliberator_config["model_kwargs"] = {}

    deliberator_config["model_kwargs"]["drop_params"] = True
    deliberator_config["model_kwargs"]["base_url"] = deliberator_base_url
    deliberator_config["model_kwargs"]["api_key"] = deliberator_api_key
    
    agent_cfg["agent"]["summarizer"] = summarizer_cfg
    agent_cfg["agent"]["summarizer"]["model_name"] = summarizer_model_name
    agent_cfg["agent"]["summarizer"]["model_kwargs"] = {
        "base_url": summarizer_base_url,
        "api_key": summarizer_api_key,
        "temperature": 1.5,
        "return_token_ids": True,
        "include_stop_str_in_output": True,
        "chat_template_kwargs": {
            "enable_thinking": False
            },
        }

    deliberator_model = get_model(
        deliberator_model_name, 
        deliberator_config,
    )

    env = get_sb_environment(agent_cfg, instance, data_source)
    if data_source == "swe-smith":
        bug_patch = instance["patch"]
        env = apply_patch(env, bug_patch, cwd)

    agent = DefaultAgentWithSummarizer(
        deliberator_model, env, **agent_cfg.get("agent", {})
    )

    try:

        result = agent.run(instance["problem_statement"])  # type: ignore[arg-type]
        submission = result["submission"]
        exit_status = {"status": result["exit_status"], "exception": None}

    except Exception as e:
        # print(f"Error during agent rollout: {e}")
        exit_status = {"status": "error", "exception": str(e)}
        submission = ""

    finally:
        # Always try to cleanup environment, even on errors
        try:
            env.cleanup()
        except Exception as cleanup_error:
            import logging
            logging.getLogger("minisweagent.environment").warning(
                f"Failed to cleanup environment: {cleanup_error}"
            )
            env.__del__()

    summarization_traj = agent.get_trajectory()
    all_messages = agent.get_all_messages()

    return (all_messages, summarization_traj, submission, exit_status)


class MiniSweGenerator(SkyRLGymGenerator):
    def __init__(
        self,
        generator_cfg: DictConfig,
        skyrl_gym_cfg: DictConfig,
        inference_engine_client: InferenceEngineClient,
        tokenizer,
        model_name: str,
        step_wise: bool = False,
    ):
        # Call parent constructor first
        super().__init__(
            generator_cfg, skyrl_gym_cfg, inference_engine_client, tokenizer, model_name
        )

        self.http_endpoint_host = generator_cfg.get(
            "http_endpoint_host", "127.0.0.1"
        )
        self.http_endpoint_port = generator_cfg.get(
            "http_endpoint_port", 8000
        )
        self.base_url = f"http://{self.http_endpoint_host}:{self.http_endpoint_port}/v1"
        self.generator_cfg = generator_cfg
        self.tokenizer = tokenizer
        self.model_name = model_name
        self.litellm_model_name = "litellm_proxy/" + self.model_name

        self.step_wise = step_wise


    async def minisweagent_agent_loop(
        self,
        prompt: ConversationType,
        env_extras: Dict[str, Any],
        max_tokens: int,
        max_input_length: int,
        sampling_params: Dict[str, Any],
        trajectory_id: TrajectoryID,
        batch_metadata: BatchMetadata,
    ) -> Tuple[List[int], float, str, List[int], List[int], Optional[List[int]]]:

        instance = env_extras["instance"]
        agent_config = yaml.safe_load(get_config_path(self.generator_cfg.agent_config_path).read_text())
        summarizer_config = yaml.safe_load(get_config_path(self.generator_cfg.summarizer_config_path).read_text())

        deliberator_model_name = agent_config.get("deliberator_model_name", None)
        deliberator_api_key = agent_config.get("deliberator_api_key", None)
        deliberator_base_url = agent_config.get("deliberator_base_url", None)
        # deliberator_model_name = self.generator_cfg.get("deliberator_model_name", None)
        assert deliberator_model_name is not None, "deliberator_model_name must be specified in generator_cfg.agent_config_path"

        summarizer_model_name = self.litellm_model_name
        summarizer_api_key = "sk-xxx"
        summarizer_base_url = self.base_url

        if deliberator_api_key is None:
            deliberator_api_key = os.environ.get("DELIBERATOR_API_KEY", None)
        if deliberator_base_url is None:
            deliberator_base_url = os.environ.get("DELIBERATOR_API_URL", None)
        assert deliberator_api_key is not None, "deliberator_api_key variable not set"
        assert deliberator_base_url is not None, "deliberator_base_url variable not set"
        
        try:
            all_messages, summarization_traj, submission, exit_status = await single_rollout.remote(
                instance,
                agent_config,
                summarizer_model_name,
                summarizer_base_url,
                summarizer_api_key,
                summarizer_config,
                deliberator_model_name,
                deliberator_base_url,
                deliberator_api_key,
                "swe-smith",
                )
        except:
            exit_status = {"status": "error", "exception": "Exception in agent rollout"}
            all_messages = []
            summarization_traj = [[[0], [0]]]
            submission = ""
        

        # Reward Manager
        reward = 0
        reward_dict = {}
        for reward_fn_args in self.generator_cfg.reward:
            try:
                input_args = {
                    "patch": submission,
                    "instance": instance,
                }

                reward_fn = get_reward_function(reward_fn_args["fn"])

                input_args = {
                    **input_args, 
                    **reward_fn_args.get("args", {})
                    }

                reward_weight = reward_fn_args.get("weight", 1.0)
                reward_outputs = reward_fn(**input_args)
                if isinstance(reward_outputs, tuple):
                    reward_value, reward_items = reward_outputs
                else:
                    reward_value = reward_outputs
                    reward_items = {reward_fn_args["fn"]: reward_value}
                reward_value = reward_value * reward_weight
            except Exception as e:
                # logger.error(f"Error in computing reward {reward_fn_args['fn']}: {e}", exc_info=True)
                reward_value = 0.0
                reward_items = {reward_fn_args["fn"]: reward_value}

            reward += reward_value

            reward_dict = {
                **reward_dict,
                **reward_items,
            }

        print(f"Total reward: {reward}\nReward details: {reward_dict}")
        print("submission:\n", submission)
        rollout_list = []
        # if self.step_wise:
        for prompt_token_ids, response_token_ids in summarization_traj:
            rollout_list.append(
                (
                    response_token_ids,
                    reward,
                    exit_status,
                    [1]*len(response_token_ids),
                    prompt_token_ids,
                    None,
                )
            )
        # else:
        #     raise NotImplementedError("step_wise=False is not implemented correctly yet.")

        # Add "/" at the end of traj_dir if not present
        if not self.generator_cfg.traj_dir.endswith("/"):
            self.generator_cfg.traj_dir += "/"

        path = self.generator_cfg.traj_dir + f"step_{batch_metadata.global_step}/{batch_metadata.training_phase}/"
        # Check if traj_dir is a gcs path
        if path.startswith("gs://"):
            use_gcs = True
            fs = gcsfs.GCSFileSystem()
        else:
            use_gcs = False
            fs = fsspec.filesystem("file")
            # Pre-create directory to avoid race conditions with parallel workers
            os.makedirs(path, exist_ok=True)

        instance_id = env_extras["instance_id"]
        if exit_status["status"] == "error":
            filename = f"{instance_id}_{trajectory_id.repetition_id}.error"
            filename_path = path + filename
            print(f"Saving error to {filename_path}")
            if use_gcs == False:
                os.makedirs(os.path.dirname(filename_path), exist_ok=True)
            with fs.open(filename_path, "w", auto_mkdir=True) as f:
                f.write(exit_status["exception"])
        else:
            filename = f"{instance_id}_{trajectory_id.repetition_id}.json"
            filename_path = path + filename

            if use_gcs == False:
                os.makedirs(os.path.dirname(filename_path), exist_ok=True)

            result_dict = {
                "instance_id": instance_id,
                "total_reward": reward,
                "reward_dict": reward_dict,
                "submission": submission,
                "exit_status": exit_status,
                "all_messages": all_messages,
                "trajectory": summarization_traj,
            }

            print(f"Saving trajectory to {filename_path}")
            with fs.open(filename_path, "w", auto_mkdir=True) as f:
                json.dump(result_dict, f, indent=2) #, sort_keys=True, ensure_ascii=False)

        return [rollout_list, reward_dict]

    async def generate(self, input_batch: GeneratorInput) -> GeneratorOutput:
        """
        Generate trajectories for the input batch.

        Returns outputs in the same order as the input batch.
        Args:
            input_batch: GeneratorInput
        Returns:
            GeneratorOutput
        """
        prompts = input_batch["prompts"]
        env_extras = input_batch["env_extras"]
        trajectory_ids = input_batch["trajectory_ids"]
        batch_metadata = input_batch["batch_metadata"]
        max_tokens = self.generator_cfg.sampling_params.max_generate_length
        max_input_length = self.generator_cfg.max_input_length
        sampling_params = get_sampling_params_for_backend(
            self.generator_cfg.backend, self.generator_cfg.sampling_params
        )

        task_rollouts = []
        for i in range(len(prompts)):
            rollout = self.minisweagent_agent_loop(
                    prompts[i],
                    env_extras[i],
                    max_tokens=max_tokens,
                    max_input_length=max_input_length,
                    sampling_params=sampling_params,
                    trajectory_id=trajectory_ids[i],
                    batch_metadata=batch_metadata,
                )

            task_rollouts.append(rollout)

        collected_task_rollouts = await asyncio.gather(*task_rollouts)
        all_outputs = [rollout[0] for rollout in collected_task_rollouts]
        rewards_dict = [rollout[1] for rollout in collected_task_rollouts]
        # metrics_dict = [rollout[2] for rollout in collected_task_rollouts]

        responses = sum([[output[0] for output in step_outputs] for step_outputs in all_outputs], [])
        rewards = sum([[output[1] for output in step_outputs] for step_outputs in all_outputs], [])
        stop_reasons = sum([[output[2] for output in step_outputs] for step_outputs in all_outputs], [])
        loss_masks = sum([[output[3] for output in step_outputs] for step_outputs in all_outputs], [])
        prompt_token_ids = sum([[output[4] for output in step_outputs] for step_outputs in all_outputs], [])

        out_trajectory_ids = []
        is_last_step = []
        for i in range(len(all_outputs)):
            step_outputs = all_outputs[i]
            for step_id in range(len(step_outputs)):
                out_trajectory_id = copy.deepcopy(trajectory_ids[i])
                out_trajectory_id.step = step_id
                out_trajectory_ids.append(out_trajectory_id.instance_id)
                is_last_step.append(step_id == len(step_outputs) - 1)

        if not len(responses):
            raise ValueError(
                "Found no valid responses for this step. This means that generation failed for all trajectories, likely due to errors in environment setup."
            )
        rollout_metrics = get_rollout_metrics(responses, rewards)

        tracked_metrics = {}

        # Aggregate Rewards and Metrics
        for tracker_name, tracker_dict in zip(
            # ["reward", "metrics"], [rewards_dict, metrics_dict]
            ["reward"], [rewards_dict]
        ):
            for tracker_dict_item in tracker_dict:
                for k, v in tracker_dict_item.items():
                    # Check if v is numeric
                    if not isinstance(v, (int, float)):
                        continue
                    if f"{tracker_name}/{k}" not in tracked_metrics:
                        tracked_metrics[f"{tracker_name}/{k}"] = []
                    tracked_metrics[f"{tracker_name}/{k}"].append(v)
        
        # Average all tracked metrics
        for k, v in tracked_metrics.items():
            tracked_metrics[k] = sum(v) / len(v)

        generator_output: GeneratorOutput = {
            "trajectory_ids": out_trajectory_ids,
            "prompt_token_ids": prompt_token_ids,
            "response_ids": responses,
            "rewards": rewards,
            "loss_masks": loss_masks,
            "stop_reasons": stop_reasons,
            "rollout_metrics": rollout_metrics,
            "rollout_logprobs": None,
            "is_last_step": is_last_step,
            **tracked_metrics,
        }

        return generator_output
