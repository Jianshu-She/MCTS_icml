"""Single-path greedy validation of a merged Hugging Face model using the native multi-turn loop."""

import json
import os
from pathlib import Path

import hydra
import ray
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from verl.single_controller.ray import RayClassWithInitArgs, RayResourcePool, RayWorkerGroup
from verl.trainer.main_ppo_format_ts import RewardManager
from verl.trainer.ppo.ray_trainer_ts import RayPPOTrainer, Role
from verl.utils import hf_tokenizer
from verl.utils.dataset.rl_dataset import RLHFDataset, collate_fn


@hydra.main(config_path="../verl/trainer/config", config_name="ppo_trainer", version_base=None)
def main(config):
    OmegaConf.resolve(config)
    model = config.actor_rollout_ref.model.path
    data = config.data.val_files
    tokenizer = hf_tokenizer(model)
    dataset = RLHFDataset(data, tokenizer, max_prompt_length=config.data.max_prompt_length)
    if not len(dataset):
        raise ValueError(f"Empty validation set in {data}")

    # Follow main_generation.py for rollout-only workers. The upstream trainer's debug
    # mode skips training data, the optimizer schedule and tracking initialization.
    from verl.workers.fsdp_workers import ActorRolloutRefWorker

    ray.init(address="local", include_dashboard=False)
    try:
        worker = ray.remote(ActorRolloutRefWorker)
        runner = RayPPOTrainer(
            config=config,
            tokenizer=tokenizer,
            role_worker_mapping={Role.ActorRollout: worker},
            resource_pool_manager=None,
            val_reward_fn=RewardManager(tokenizer=tokenizer, num_examine=0),
            debug=True,
        )
        runner.val_dataloader = DataLoader(dataset, batch_size=config.data.val_batch_size, collate_fn=collate_fn)
        runner.actor_rollout_wg = RayWorkerGroup(
            resource_pool=RayResourcePool(process_on_nodes=[config.trainer.n_gpus_per_node]),
            ray_cls_with_init=RayClassWithInitArgs(cls=worker, config=config.actor_rollout_ref, role="rollout"),
        )
        runner.actor_rollout_wg.init_model()
        metrics = runner._validate()
    finally:
        ray.shutdown()

    summary = {"model": model, "data": data, "num_examples": len(dataset), "metrics": metrics}
    text = json.dumps(summary, indent=2, allow_nan=False)
    (Path(os.environ["RUN_DIR"]) / "summary.json").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
