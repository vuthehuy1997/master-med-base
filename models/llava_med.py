# models/llava_med.py
import torch
from peft import LoraConfig, get_peft_model, TaskType

# LLaVA has special utilities; their repo: microsoft/LLaVA-Med. Use their loader if available. :contentReference[oaicite:7]{index=7}

def load_llava_med(model_path_or_repo, device="cuda"):
    # Example: from llava import load_model (pseudo)
    from llava.model import load_llava
    model = load_llava(model_path_or_repo)  # adapt to actual API
    model.to(device)
    return model

class LLaVAMedPEFT:
    def __init__(self, base_model, lora_r=8, target_modules=None, device="cuda"):
        config = LoraConfig(
            r=lora_r,
            target_modules=target_modules or ["q_proj","v_proj","k_proj","o_proj"],
            lora_alpha=16,
            task_type=TaskType.SEQ_2_SEQ_LM
        )
        self.model = get_peft_model(base_model, config).to(device)

    def generate(self, *args, **kwargs):
        return self.model.generate(*args, **kwargs)

    def train_step(self, *args, **kwargs):
        return self.model(*args, **kwargs)
