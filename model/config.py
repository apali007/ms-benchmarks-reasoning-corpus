"""
Central configuration for the mass spectrometry proteomics reasoning-corpus fine-tuning pipeline.

Keeping every hyperparameter and path in one dataclass (instead of scattered
module-level constants) makes it possible to:
  - log/save the exact config used for a training run (see run_config.json below)
  - override individual fields from the CLI without touching this file
  - reuse the same config object across train.py, inference.py, and eval scripts
"""

from dataclasses import dataclass, field, asdict
import json
from pathlib import Path
from typing import Optional


@dataclass
class Config:
    # --- Model ---
    model_id: str = "unsloth/qwen2.5-14b-instruct-unsloth-bnb-4bit"
    max_seq_length: int = 14336   # longest train example is 13,795
    max_new_tokens: int = 8192    # longest trace is 7,114
    direct_max_new_tokens: int = 64   # the peptide alone is at most ~32 tokens (model/token_lengths.py)
    temperature: float = 0.1
    inference_batch_size: int = 4

    # --- LoRA ---
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.0
    lora_target_modules: list = field(default_factory=lambda: [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ])
    use_rslora: bool = True

    # --- Training ---
    epochs: int = 2
    per_device_batch_size: int = 2
    grad_accum_steps: int = 2
    learning_rate: float = 2e-4
    lr_scheduler_type: str = "cosine"
    warmup_ratio: float = 0.05
    weight_decay: float = 0.01
    optim: str = "paged_adamw_8bit"
    logging_steps: int = 10
    seed: int = 42
    early_stopping_patience: int = 2
    early_stopping_enabled: bool = False

     # NOTE: does NOT control the main QLoRA training load above (that always
    # uses 4-bit for the frozen base model via `not cfg.full_finetune`,
    # regardless of this flag). This field only controls: (1) train.py's
    # post-training reload before merging into merged_16bit, and
    # (2) inference.py's checkpoint load for evaluation. 
    load_in_4bit: bool = False

    # --- Evaluation / checkpointing
    eval_strategy: str = "steps"
    save_strategy: str = "steps"
    eval_steps: float = 0.1
    save_steps: float = 0.1
    eval_accumulation_steps: int = 4
    max_grad_norm: float = 1.0
    report_to: str = "wandb"
    wandb_project: str = "proteomics-reasoning-corpus"
    save_total_limit: int = 5
    load_best_model_at_end: bool = False

    # --- Multi-GPU (see next step) ---
    # Effective batch size = per_device_batch_size * grad_accum_steps * num_gpus.
    # No field needed here yet — num_gpus is determined by the launcher (torchrun),
    # not something we set in config. Left as a comment marker for now.

    #    # --- Data paths (written by model/prepare_data.py) ---
    train_set_dir: str = "/disk/raptor-array/apali007/msbenchmarking/hardness_index_0/model_data/train.json"
    val_set_dir: str = "/disk/raptor-array/apali007/msbenchmarking/hardness_index_0/model_data/val.json"
    test_set_dir: str = "/disk/raptor-array/apali007/msbenchmarking/hardness_index_0/model_data/test.json"

    # --- Output ---
    output_dir: str = "/disk/raptor-array/apali007/msbenchmarking/hardness_index_0/model_runs/default"

    # --- Misc / flags ---
    direct: bool = False # train on the peptide alone, no reasoning trace (baseline)
    full_finetune: bool = False
    push_to_hub: Optional[str] = None

    def save(self, path: str):
        """Write this config to JSON, e.g. into a checkpoint dir as run_config.json."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=2)

    @classmethod
    def load(cls, path: str) -> "Config":
        """Reconstruct a Config from a saved run_config.json."""
        with open(path) as f:
            data = json.load(f)
        return cls(**data)