# # data/prepare_text2text.py
# import json, random, torch
# from torch.utils.data import Dataset
# from transformers import AutoTokenizer

# class FindingsImpressionDataset(Dataset):
#     def __init__(self, jsonl_path, tokenizer_name="t5-base", max_input=512, max_target=128, causal=False):
#         self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
#         self.max_input = max_input
#         self.max_target = max_target
#         self.causal = causal
#         self.examples = []
#         with open(jsonl_path) as f:
#             for line in f:
#                 ex = json.loads(line)
#                 if ex.get("findings") and ex.get("impression"):
#                     self.examples.append(ex)
#         random.shuffle(self.examples)

#     def __len__(self): 
#         return len(self.examples)

#     def __getitem__(self, idx):
#         ex = self.examples[idx]
#         findings = ex["findings"]
#         impression = ex["impression"]

#         if self.causal:
#             # Causal LM (BioGPT) → nối findings + impression
#             full_text = findings + " " + impression
#             tokenized = self.tokenizer(
#                 full_text,
#                 truncation=True,
#                 padding="max_length",
#                 max_length=self.max_input + self.max_target,
#                 return_tensors="pt"
#             )
#             input_ids = tokenized["input_ids"].squeeze()
#             attn = tokenized["attention_mask"].squeeze()

#             # Mask phần findings trong labels
#             labels = input_ids.clone()
#             findings_ids = self.tokenizer(
#                 findings,
#                 truncation=True,
#                 max_length=self.max_input,
#                 return_tensors="pt"
#             )["input_ids"].squeeze()
#             len_findings = len(findings_ids)
#             labels[:len_findings] = -100

#             return {
#                 "input_ids": input_ids,
#                 "attention_mask": attn,
#                 "labels": labels
#             }
#         else:
#             # Seq2Seq LM (T5, BART, PubMedT5)
#             enc = self.tokenizer(
#                 findings,
#                 truncation=True,
#                 padding="max_length",
#                 max_length=self.max_input,
#                 return_tensors="pt"
#             )
#             tgt = self.tokenizer(
#                 impression,
#                 truncation=True,
#                 padding="max_length",
#                 max_length=self.max_target,
#                 return_tensors="pt"
#             )
#             labels = tgt["input_ids"].squeeze()
#             labels[labels == self.tokenizer.pad_token_id] = -100
#             return {
#                 "input_ids": enc["input_ids"].squeeze(),
#                 "attention_mask": enc["attention_mask"].squeeze(),
#                 "labels": labels
#             }


# data/prepare_text2text.py
"""
Optimized dataset for findings -> impression generation
Supports both seq2seq and causal language models
"""
import json
import random
import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer
import logging

logger = logging.getLogger(__name__)


class FindingsImpressionDataset(Dataset):
    """
    Dataset for medical report generation: Findings -> Impression
    
    Supports:
    - Seq2seq models (BART, T5): encoder-decoder architecture
    - Causal models (GPT, BioGPT): decoder-only architecture
    
    Args:
        jsonl_path: Path to JSONL file with 'findings' and 'impression' fields
        tokenizer_name: HuggingFace tokenizer name
        max_input: Maximum input sequence length
        max_target: Maximum target sequence length
        causal: If True, use causal LM format; if False, use seq2seq format
    """
    
    def __init__(
        self, 
        jsonl_path: str,
        tokenizer_name: str = "GanjinZero/biobart-v2-base",
        max_input: int = 512, 
        max_target: int = 128, 
        causal: bool = False
    ):
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        
        # Ensure pad token exists
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            
        self.max_input = max_input
        self.max_target = max_target
        self.causal = causal
        self.examples = []
        
        # Load data
        logger.info(f"Loading dataset from {jsonl_path}...")
        with open(jsonl_path) as f:
            for line in f:
                ex = json.loads(line)
                if ex.get("findings") and ex.get("impression"):
                    self.examples.append(ex)
        
        logger.info(f"✓ Loaded {len(self.examples)} examples")
        logger.info(f"  Mode: {'Causal LM' if causal else 'Seq2seq'}")
        logger.info(f"  Max input: {max_input}, Max target: {max_target}")
        
    def __len__(self):
        return len(self.examples)
    
    def __getitem__(self, idx):
        ex = self.examples[idx]
        findings = ex["findings"].strip()
        impression = ex["impression"].strip()
        
        if self.causal:
            return self._prepare_causal(findings, impression)
        else:
            return self._prepare_seq2seq(findings, impression)
    
    def _prepare_causal(self, findings: str, impression: str):
        """
        Prepare data for causal language models (GPT-style)
        Format: "Findings: {findings} <sep> Impression: {impression}"
        """
        # Use separator token if available, otherwise space
        sep = self.tokenizer.sep_token if self.tokenizer.sep_token else " "
        
        # Create full sequence with clear markers
        full_text = f"Findings: {findings}{sep}Impression: {impression}"
        
        # Tokenize full sequence
        tokenized = self.tokenizer(
            full_text,
            truncation=True,
            padding="max_length",
            max_length=self.max_input + self.max_target,
            return_tensors="pt"
        )
        
        input_ids = tokenized["input_ids"].squeeze(0)
        attention_mask = tokenized["attention_mask"].squeeze(0)
        
        # Create labels (same as input_ids for causal LM)
        labels = input_ids.clone()
        
        # Find where "Impression:" starts to mask everything before it
        # We only want to learn to predict the impression part
        findings_prompt = f"Findings: {findings}{sep}Impression:"
        findings_tokens = self.tokenizer(
            findings_prompt,
            truncation=True,
            max_length=self.max_input,
            add_special_tokens=False  # Don't add BOS/EOS for length calculation
        )["input_ids"]
        
        findings_len = len(findings_tokens)
        
        # Mask findings part in labels (set to -100 to ignore in loss)
        labels[:findings_len] = -100
        
        # Also mask padding tokens
        labels[attention_mask == 0] = -100
        
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels
        }
    
    def _prepare_seq2seq(self, findings: str, impression: str):
        """
        Prepare data for seq2seq models (BART, T5)
        Encoder input: findings
        Decoder target: impression
        """
        # Encode findings (encoder input)
        encoder_inputs = self.tokenizer(
            findings,
            truncation=True,
            padding="max_length",
            max_length=self.max_input,
            return_tensors="pt"
        )
        
        # Encode impression (decoder target)
        decoder_targets = self.tokenizer(
            impression,
            truncation=True,
            padding="max_length",
            max_length=self.max_target,
            return_tensors="pt"
        )
        
        input_ids = encoder_inputs["input_ids"].squeeze(0)
        attention_mask = encoder_inputs["attention_mask"].squeeze(0)
        labels = decoder_targets["input_ids"].squeeze(0)
        
        # Replace pad tokens with -100 in labels (ignored in loss)
        labels[labels == self.tokenizer.pad_token_id] = -100
        
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels
        }
    
    def decode_batch(self, batch):
        """Helper to decode a batch for inspection"""
        input_texts = self.tokenizer.batch_decode(
            batch["input_ids"],
            skip_special_tokens=True
        )
        
        # Decode labels (replace -100 with pad token)
        labels_clean = batch["labels"].clone()
        labels_clean[labels_clean == -100] = self.tokenizer.pad_token_id
        label_texts = self.tokenizer.batch_decode(
            labels_clean,
            skip_special_tokens=True
        )
        
        return input_texts, label_texts


def test_dataset():
    """Test function to verify dataset works correctly"""
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python prepare_text2text.py <jsonl_path>")
        return
    
    jsonl_path = sys.argv[1]
    
    print("Testing Seq2Seq mode...")
    ds_seq2seq = FindingsImpressionDataset(
        jsonl_path,
        tokenizer_name="GanjinZero/biobart-v2-base",
        causal=False
    )
    sample = ds_seq2seq[0]
    print(f"Sample keys: {sample.keys()}")
    print(f"Input shape: {sample['input_ids'].shape}")
    print(f"Labels shape: {sample['labels'].shape}")
    print()
    
    print("Testing Causal mode...")
    ds_causal = FindingsImpressionDataset(
        jsonl_path,
        tokenizer_name="microsoft/BioGPT",
        causal=True
    )
    sample = ds_causal[0]
    print(f"Sample keys: {sample.keys()}")
    print(f"Input shape: {sample['input_ids'].shape}")
    print(f"Labels shape: {sample['labels'].shape}")
    print()
    
    print("✓ Dataset tests passed!")


if __name__ == "__main__":
    # Enable logging
    logging.basicConfig(level=logging.INFO)
    test_dataset()