# import torch
# from transformers import (
#     AutoTokenizer,
#     AutoModelForSeq2SeqLM,
#     AutoModelForCausalLM
# )

# class Text2TextModel:
#     def __init__(self, model_name="t5-base", model_type="seq2seq", device="cuda"):
#         self.device = device
#         self.tokenizer = AutoTokenizer.from_pretrained(model_name)

#         if model_type == "seq2seq":
#             self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(device)
#         elif model_type == "causal":
#             self.model = AutoModelForCausalLM.from_pretrained(model_name).to(device)
#         else:
#             raise ValueError(f"Unknown model_type: {model_type}")

#     def train_step(self, batch):
#         outputs = self.model(
#             input_ids=batch["input_ids"].to(self.device),
#             attention_mask=batch["attention_mask"].to(self.device),
#             labels=batch["labels"].to(self.device),
#         )
#         return outputs.loss

#     def generate(self, text, max_length=128):
#         inputs = self.tokenizer(text, return_tensors="pt", truncation=True).to(self.device)
#         gen = self.model.generate(**inputs, max_length=max_length)
#         return self.tokenizer.decode(gen[0], skip_special_tokens=True)


# models/text2text.py
"""
Text-to-Text model for medical report generation (Findings -> Impression)
Supports both seq2seq (BART, T5) and causal (GPT, BioGPT) architectures
"""
import torch
import torch.nn as nn
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    AutoModelForCausalLM,
    AutoConfig
)
import logging

logger = logging.getLogger(__name__)


class Text2TextModel(nn.Module):
    """
    Unified Text-to-Text model wrapper supporting:
    - Seq2seq: BART, T5, BioBART, SciFive, Clinical-T5
    - Causal: GPT-2, BioGPT
    
    Args:
        model_name: HuggingFace model ID
        model_type: "seq2seq" or "causal"
        device: "cuda" or "cpu"
        trust_remote_code: Allow custom model code
    """
    
    def __init__(
        self,
        model_name: str,
        model_type: str = "seq2seq",
        device: str = "cuda",
        trust_remote_code: bool = True
    ):
        super().__init__()
        self.device = device
        self.model_name = model_name
        self.model_type = model_type
        
        logger.info(f"Initializing Text2Text model:")
        logger.info(f"  Model: {model_name}")
        logger.info(f"  Type: {model_type}")
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=trust_remote_code
        )
        
        # Ensure pad token exists
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            logger.info(f"Set pad_token to eos_token: {self.tokenizer.eos_token}")
        
        # Load model
        try:
            if model_type == "seq2seq":
                self.model = AutoModelForSeq2SeqLM.from_pretrained(
                    model_name,
                    trust_remote_code=trust_remote_code
                )
                self.is_seq2seq = True
                logger.info("✓ Loaded Seq2Seq model")
                
            elif model_type == "causal":
                self.model = AutoModelForCausalLM.from_pretrained(
                    model_name,
                    trust_remote_code=trust_remote_code
                )
                self.is_seq2seq = False
                logger.info("✓ Loaded Causal model")
                
            else:
                raise ValueError(f"model_type must be 'seq2seq' or 'causal', got {model_type}")
                
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise
        
        self.model.to(self.device)
        
        # Log model info
        num_params = sum(p.numel() for p in self.model.parameters()) / 1e6
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad) / 1e6
        logger.info(f"Model loaded: {num_params:.2f}M parameters ({trainable_params:.2f}M trainable)")
    
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor,
        **kwargs
    ):
        """
        Forward pass for training
        
        Args:
            input_ids: Input token IDs (B, seq_len)
            attention_mask: Attention mask (B, seq_len)
            labels: Target labels with -100 for ignored positions (B, target_len)
            
        Returns:
            Model outputs with loss
        """
        input_ids = input_ids.to(self.device)
        attention_mask = attention_mask.to(self.device)
        labels = labels.to(self.device)
        
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            return_dict=True
        )
        
        return outputs
    
    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor = None,
        max_length: int = 128,
        num_beams: int = 4,
        early_stopping: bool = True,
        no_repeat_ngram_size: int = 3,
        length_penalty: float = 1.0,
        **generate_kwargs
    ):
        """
        Generate text from input
        
        Args:
            input_ids: Input token IDs
            attention_mask: Attention mask (optional)
            max_length: Maximum generation length
            num_beams: Number of beams for beam search
            early_stopping: Stop when all beams finish
            no_repeat_ngram_size: Prevent n-gram repetition
            length_penalty: Length penalty for beam search
            
        Returns:
            Generated token IDs (not decoded text)
        """
        input_ids = input_ids.to(self.device)
        if attention_mask is not None:
            attention_mask = attention_mask.to(self.device)
        
        generated_ids = self.model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_length=max_length,
            num_beams=num_beams,
            early_stopping=early_stopping,
            no_repeat_ngram_size=no_repeat_ngram_size,
            length_penalty=length_penalty,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
            **generate_kwargs
        )
        
        return generated_ids
    
    def generate_text(self, text: str, max_length: int = 128, **kwargs):
        """
        Convenience method to generate text from string input
        
        Args:
            text: Input text (findings)
            max_length: Maximum generation length
            
        Returns:
            Generated text (impression)
        """
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=512
        ).to(self.device)
        
        generated_ids = self.generate(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            max_length=max_length,
            **kwargs
        )
        
        generated_text = self.tokenizer.decode(
            generated_ids[0],
            skip_special_tokens=True
        )
        
        return generated_text.strip()
    
    def save_checkpoint(self, path: str, epoch: int = None, metrics: dict = None):
        """Save model checkpoint"""
        checkpoint = {
            'model_state_dict': self.state_dict(),
            'model_name': self.model_name,
            'model_type': self.model_type,
        }
        
        if epoch is not None:
            checkpoint['epoch'] = epoch
        if metrics is not None:
            checkpoint['metrics'] = metrics
            
        torch.save(checkpoint, path)
        logger.info(f"Checkpoint saved to {path}")
    
    def load_checkpoint(self, path: str):
        """Load model checkpoint"""
        checkpoint = torch.load(path, map_location=self.device)
        self.load_state_dict(checkpoint['model_state_dict'])
        logger.info(f"Checkpoint loaded from {path}")
        
        return checkpoint
    
    def freeze_encoder(self):
        """Freeze encoder parameters (for seq2seq models)"""
        if not self.is_seq2seq:
            logger.warning("freeze_encoder() only works for seq2seq models")
            return
        
        if hasattr(self.model, 'get_encoder'):
            encoder = self.model.get_encoder()
            for param in encoder.parameters():
                param.requires_grad = False
            logger.info("Encoder frozen")
        else:
            logger.warning("Could not find encoder to freeze")
    
    def unfreeze_all(self):
        """Unfreeze all parameters"""
        for param in self.model.parameters():
            param.requires_grad = True
        logger.info("All parameters unfrozen")