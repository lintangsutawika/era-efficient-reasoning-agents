"""
Main entrypoint for fully async training.
"""

import hydra
from omegaconf import DictConfig, OmegaConf, open_dict
from skyrl_train.entrypoints.main_base import BasePPOExp, config_dir, validate_cfg
from skyrl_train.fully_async_trainer import FullyAsyncRayPPOTrainer
import asyncio
from skyrl_train.utils import initialize_ray
import ray

from era.generator.miniswe_generator import MiniSweGenerator
from era.async_trainer import CustomFullyAsyncRayPPOTrainer as FullyAsyncRayPPOTrainer

class FullyAsyncPPOExp(BasePPOExp):
    def get_trainer(
        self,
        cfg,
        tracker,
        tokenizer,
        train_dataset,
        eval_dataset,
        inference_engine_client,
        generator,
        colocate_pg,
    ):
        return FullyAsyncRayPPOTrainer(
            cfg=cfg,
            tracker=tracker,
            tokenizer=tokenizer,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            inference_engine_client=inference_engine_client,
            generator=generator,
            colocate_pg=colocate_pg,
        )

    def run(self):
        trainer = self._setup_trainer()
        # Start the async training loop
        asyncio.run(trainer.train())

    def get_generator(self, cfg, tokenizer, inference_engine_client):
        generator = MiniSweGenerator(
            generator_cfg=cfg.generator,
            skyrl_gym_cfg=OmegaConf.create({"max_env_workers": 0}),
            inference_engine_client=inference_engine_client,
            tokenizer=tokenizer,
            model_name=self.cfg.trainer.policy.model.path,
            step_wise=cfg.trainer.get("step_wise_training", False),
        )
        return generator


@ray.remote(num_cpus=1)
def skyrl_entrypoint(cfg: DictConfig):
    # make sure that the training loop is not run on the head node.
    exp = FullyAsyncPPOExp(cfg)
    exp.run()


@hydra.main(config_path=config_dir, config_name="ppo_base_config", version_base=None)
def main(cfg: DictConfig) -> None:
    # validate the arguments
    validate_cfg(cfg)

    if hasattr(cfg.generator, "reward"):
        # Open yaml file and print its contents
        with open(cfg.generator.reward, "r") as f:
            reward_cfg = OmegaConf.load(f)

        reward_list = reward_cfg.reward
    else:
        reward_list = [
            # {"fn": "resolve_reward"},
            {"fn": "patch_reward"},
            ]

    with open_dict(cfg):
        cfg.generator.reward = reward_list

    initialize_ray(cfg)
    ray.get(skyrl_entrypoint.remote(cfg))


if __name__ == "__main__":
    main()