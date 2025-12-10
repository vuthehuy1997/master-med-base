# models/med_flamingo.py
import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model, TaskType
# You must have installed peft: pip install peft

# NOTE: Med-Flamingo codebase has its own model wrappers.
# This wrapper assumes `open_flamingo_model` is a function that loads med-flamingo
# See snap-stanford/med-flamingo repo to load their model correctly. :contentReference[oaicite:5]{index=5}

def load_medflamingo_from_repo(local_repo_path_or_hf_name, device="cuda"):
    """
    Placeholder loader — adapt per the med-flamingo repo's API.
    Example: from medflamingo import load_model; model = load_model(...).
    """
    # pseudo
    from medflamingo import load_medflamingo  # replace with real import
    model = load_medflamingo(local_repo_path_or_hf_name)
    model.to(device)
    return model

class MedFlamingoPEFTWrapper:
    def __init__(self, base_model, lora_r=8, lora_alpha=16, target_modules=None, device="cuda"):
        self.base = base_model
        self.device = device
        # attach LoRA on transformer cross-attn or lm head as appropriate
        config = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            target_modules=target_modules or ["q_proj","v_proj","k_proj"], # adjust based on model
            task_type=TaskType.SEQ_2_SEQ_LM
        )
        self.model = get_peft_model(self.base, config)
        self.model.to(device)

    def forward(self, *args, **kwargs):
        return self.model(*args, **kwargs)

    def generate(self, *args, **kwargs):
        return self.model.generate(*args, **kwargs)

    def save_pretrained(self, out_dir):
        # saves peft adapters + a small pointer to base model
        self.model.save_pretrained(out_dir)
