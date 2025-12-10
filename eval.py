"""
Evaluation script for text2text, image2text, and fusion models.
Supports loading from checkpoints and computing BLEU/ROUGE metrics.

Usage:
    python eval.py --model_type fusion --config config/image_text_fusion.yaml --split val
"""

import argparse
import os
import json
import torch
import numpy as np
from torch.utils.data import DataLoader, Subset
import yaml
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, AutoModelForCausalLM
import evaluate
from tqdm.auto import tqdm
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

from data.prepare_text2text import FindingsImpressionDataset
from data.prepare_image2text import ImageReportDataset
from data.prepare_fusion import FusionDataset


def load_config(config_path):
    """Load and process config file"""
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)
    
    # Get selected option
    opt_id = cfg.get("selected_option", 1)
    opt_cfg = cfg["options"][opt_id]
    
    # Add selected option to out_dir
    cfg["out_dir"] = os.path.join(cfg["out_dir"], f"opt{opt_id}")
    
    # Convert string numbers to int
    for key in ["max_input", "max_target", "batch_size", "eval_batch_size", 
                "max_eval_samples", "epochs", "gradient_accumulation_steps", "max_length"]:
        if key in cfg and isinstance(cfg[key], str):
            try:
                cfg[key] = int(cfg[key])
            except:
                pass
    
    return cfg, opt_cfg


def load_text2text_model(cfg, opt_cfg, device):
    """Load text2text model"""
    logger.info(f"Loading text2text model from {cfg['out_dir']}")
    
    # Try to load from saved model
    model_path = cfg['out_dir']
    if os.path.exists(os.path.join(model_path, "pytorch_model.bin")) or \
       os.path.exists(os.path.join(model_path, "model.safetensors")):
        try:
            model_type = opt_cfg.get('type', 'seq2seq')
            if model_type == 'causal':
                model = AutoModelForCausalLM.from_pretrained(model_path, trust_remote_code=True)
            else:
                model = AutoModelForSeq2SeqLM.from_pretrained(model_path, trust_remote_code=True)
            tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
            logger.info("✓ Loaded model from saved checkpoint")
        except Exception as e:
            logger.warning(f"Failed to load from checkpoint: {e}")
            logger.info("Loading base model instead...")
            tokenizer = AutoTokenizer.from_pretrained(opt_cfg['tokenizer'], trust_remote_code=True)
            model_type = opt_cfg.get('type', 'seq2seq')
            if model_type == 'causal':
                model = AutoModelForCausalLM.from_pretrained(opt_cfg['model_name'], trust_remote_code=True)
            else:
                model = AutoModelForSeq2SeqLM.from_pretrained(opt_cfg['model_name'], trust_remote_code=True)
    else:
        logger.info("No saved model found, loading base model...")
        tokenizer = AutoTokenizer.from_pretrained(opt_cfg['tokenizer'], trust_remote_code=True)
        model_type = opt_cfg.get('type', 'seq2seq')
        if model_type == 'causal':
            model = AutoModelForCausalLM.from_pretrained(opt_cfg['model_name'], trust_remote_code=True)
        else:
            model = AutoModelForSeq2SeqLM.from_pretrained(opt_cfg['model_name'], trust_remote_code=True)
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    model.to(device)
    model.eval()
    return model, tokenizer


def load_image2text_model(cfg, opt_cfg, device):
    """Load image2text model"""
    logger.info(f"Loading image2text model from {cfg['out_dir']}")
    
    from models.image2text import Image2TextModel
    
    # Initialize model
    model = Image2TextModel(
        vision_name=opt_cfg['vision'],
        decoder_name=opt_cfg['decoder'],
        decoder_type=opt_cfg.get('type', 'seq2seq'),
        trust_remote_code=True
    )
    
    tokenizer = model.tokenizer
    
    # Try to load checkpoint
    checkpoint_paths = [
        os.path.join(cfg['out_dir'], "pytorch_model.bin"),
        os.path.join(cfg['out_dir'], "model.safetensors"),
        os.path.join(cfg['out_dir'], "best_model.pt"),
    ]
    
    loaded = False
    for ckpt_path in checkpoint_paths:
        if os.path.exists(ckpt_path):
            try:
                state_dict = torch.load(ckpt_path, map_location=device)
                if isinstance(state_dict, dict) and 'model_state_dict' in state_dict:
                    state_dict = state_dict['model_state_dict']
                model.load_state_dict(state_dict, strict=False)
                logger.info(f"✓ Loaded checkpoint from {ckpt_path}")
                loaded = True
                break
            except Exception as e:
                logger.warning(f"Failed to load {ckpt_path}: {e}")
    
    if not loaded:
        logger.warning("No checkpoint loaded, using initialized weights")
    
    model.to(device)
    model.eval()
    return model, tokenizer


def load_fusion_model(cfg, opt_cfg, device):
    """Load fusion model"""
    logger.info(f"Loading fusion model from {cfg['out_dir']}")
    
    from models.image_text_fusion import ImageTextFusionModel
    
    # Initialize model
    model = ImageTextFusionModel(
        vision_model_name=opt_cfg['vision_model_name'],
        text_encoder_name=opt_cfg['text_encoder_name'],
        decoder_name=opt_cfg['decoder_name'],
        fusion_type=cfg.get("fusion_type", "concat"),
        d_model=cfg.get("d_model", 768),
        device=device
    )
    
    tokenizer = AutoTokenizer.from_pretrained(opt_cfg['decoder_name'], trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Try to load checkpoint
    checkpoint_paths = [
        os.path.join(cfg['out_dir'], "best_model.pt"),
        os.path.join(cfg['out_dir'], "final_model.pt"),
    ]
    
    # Also check for epoch checkpoints
    if os.path.exists(cfg['out_dir']):
        for f in os.listdir(cfg['out_dir']):
            if f.startswith("checkpoint_epoch_") and f.endswith(".pt"):
                checkpoint_paths.append(os.path.join(cfg['out_dir'], f))
    
    loaded = False
    for ckpt_path in checkpoint_paths:
        if os.path.exists(ckpt_path):
            try:
                checkpoint = torch.load(ckpt_path, map_location=device)
                if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                    state_dict = checkpoint['model_state_dict']
                    epoch = checkpoint.get('epoch', 'unknown')
                    bleu = checkpoint.get('bleu', 'unknown')
                    logger.info(f"Checkpoint info - Epoch: {epoch}, BLEU: {bleu}")
                else:
                    state_dict = checkpoint
                
                model.load_state_dict(state_dict, strict=False)
                logger.info(f"✓ Loaded checkpoint from {ckpt_path}")
                loaded = True
                break
            except Exception as e:
                logger.warning(f"Failed to load {ckpt_path}: {e}")
    
    if not loaded:
        logger.warning("No checkpoint loaded, using initialized weights")
    
    model.to(device)
    model.eval()
    return model, tokenizer


def load_model_and_tokenizer(cfg, opt_cfg, model_type, device):
    """Main function to load model and tokenizer"""
    if model_type == "text2text":
        return load_text2text_model(cfg, opt_cfg, device)
    elif model_type == "image2text":
        return load_image2text_model(cfg, opt_cfg, device)
    elif model_type == "fusion":
        return load_fusion_model(cfg, opt_cfg, device)
    else:
        raise ValueError(f"Unknown model_type: {model_type}")


def load_dataset_for_eval(cfg, opt_cfg, model_type, split="val"):
    """Load evaluation dataset"""
    # Determine dataset path
    if split == "val":
        ds_path = cfg.get('val_json') or cfg.get('test_json')
    elif split == "test":
        ds_path = cfg.get('test_json')
    elif split == "train":
        ds_path = cfg.get('train_json')
    else:
        raise ValueError(f"Unknown split: {split}")
    
    if ds_path is None:
        raise ValueError(f"Config missing path for split '{split}'")
    
    logger.info(f"Loading {split} dataset from {ds_path}")
    
    # Load dataset based on model type
    if model_type == "text2text":
        is_causal = opt_cfg.get("type", "seq2seq") == "causal"
        ds = FindingsImpressionDataset(
            ds_path,
            tokenizer_name=opt_cfg['tokenizer'],
            max_input=cfg.get('max_input', 512),
            max_target=cfg.get('max_target', 128),
            causal=is_causal
        )
    elif model_type == "image2text":
        ds = ImageReportDataset(
            ds_path,
            tokenizer_name=opt_cfg['decoder_tokenizer'] if 'decoder_tokenizer' in opt_cfg else opt_cfg['decoder']
        )
    elif model_type == "fusion":
        ds = FusionDataset(ds_path)
    else:
        raise ValueError(f"Unknown model_type: {model_type}")
    
    # Subsample if specified
    max_eval = cfg.get('max_eval_samples', None)
    if max_eval is not None and max_eval > 0 and max_eval < len(ds):
        logger.info(f"Subsampling {max_eval} samples from {len(ds)}")
        ds = Subset(ds, list(range(max_eval)))
    
    logger.info(f"Dataset loaded: {len(ds)} samples")
    return ds


def evaluate_model(model, tokenizer, loader, cfg, model_type, device):
    """Run evaluation and collect predictions"""
    all_preds = []
    all_labels = []
    all_inputs = []
    
    # Generation parameters
    gen_kwargs = {
        'max_length': cfg.get('max_length', 256),
        'num_beams': cfg.get('num_beams', 4),
        'early_stopping': cfg.get('early_stopping', True),
        'no_repeat_ngram_size': cfg.get('no_repeat_ngram_size', 3),
        'length_penalty': cfg.get('length_penalty', 1.0),
    }
    
    logger.info(f"Generation params: {gen_kwargs}")
    
    model.eval()
    with torch.no_grad():
        for batch in tqdm(loader, desc=f"Evaluating {model_type}"):
            try:
                # Generate based on model type
                if model_type == "text2text":
                    input_ids = batch["input_ids"].to(device)
                    attention_mask = batch["attention_mask"].to(device)
                    labels = batch["labels"]
                    
                    generated = model.generate(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        **gen_kwargs
                    )
                    
                    # Decode inputs
                    decoded_inputs = tokenizer.batch_decode(input_ids, skip_special_tokens=True)
                
                elif model_type == "image2text":
                    pixel = batch["pixel_values"].to(device)
                    labels = batch["labels"]
                    
                    generated = model.generate(
                        pixel_values=pixel,
                        **gen_kwargs
                    )
                    
                    decoded_inputs = ["[Image]"] * len(labels)
                
                elif model_type == "fusion":
                    pixel = batch["pixel_values"].to(device)
                    input_ids = batch["input_ids"].to(device)
                    attention_mask = batch["attention_mask"].to(device)
                    labels = batch["labels"]
                    
                    generated = model.generate(
                        pixel_values=pixel,
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        **gen_kwargs
                    )
                    
                    # Decode inputs
                    decoded_inputs = tokenizer.batch_decode(input_ids, skip_special_tokens=True)
                
                else:
                    raise ValueError(f"Unknown model_type: {model_type}")
                
                # Decode predictions
                decoded_preds = tokenizer.batch_decode(generated, skip_special_tokens=True)
                
                # Decode labels
                if isinstance(labels, torch.Tensor):
                    labels_np = labels.cpu().numpy()
                else:
                    labels_np = np.array(labels)
                
                pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
                labels_np = np.where(labels_np != -100, labels_np, pad_id)
                decoded_labels = tokenizer.batch_decode(labels_np, skip_special_tokens=True)
                
                # Clean and collect
                decoded_preds = [p.strip() for p in decoded_preds]
                decoded_labels = [l.strip() for l in decoded_labels]
                decoded_inputs = [i.strip() for i in decoded_inputs]
                
                all_preds.extend(decoded_preds)
                all_labels.extend(decoded_labels)
                all_inputs.extend(decoded_inputs)
                
            except Exception as e:
                logger.error(f"Error in batch: {e}")
                # Skip this batch
                continue
    
    return all_inputs, all_preds, all_labels


def compute_metrics(predictions, references):
    """Compute BLEU and ROUGE metrics"""
    logger.info("Computing metrics...")
    
    bleu_metric = evaluate.load("bleu")
    rouge_metric = evaluate.load("rouge")
    
    # BLEU expects references as list of lists
    bleu_result = bleu_metric.compute(
        predictions=predictions,
        references=[[ref] for ref in references]
    )
    
    # ROUGE expects references as list
    rouge_result = rouge_metric.compute(
        predictions=predictions,
        references=references
    )
    
    metrics = {
        "bleu": bleu_result["bleu"],
        "bleu1": bleu_result["precisions"][0] if len(bleu_result["precisions"]) > 0 else 0,
        "bleu2": bleu_result["precisions"][1] if len(bleu_result["precisions"]) > 1 else 0,
        "bleu3": bleu_result["precisions"][2] if len(bleu_result["precisions"]) > 2 else 0,
        "bleu4": bleu_result["precisions"][3] if len(bleu_result["precisions"]) > 3 else 0,
        "rouge1": rouge_result["rouge1"],
        "rouge2": rouge_result["rouge2"],
        "rougeL": rouge_result["rougeL"],
    }
    
    return metrics


def save_results(cfg, model_type, split, metrics, inputs, predictions, labels):
    """Save evaluation results to JSON"""
    # Prepare results
    results = []
    for inp, pred, lab in zip(inputs, predictions, labels):
        results.append({
            "input": inp,
            "label": lab,
            "prediction": pred
        })
    
    output = {
        "config": {
            "model_type": model_type,
            "split": split,
            "fusion_type": cfg.get("fusion_type"),
            "selected_option": cfg.get("selected_option"),
        },
        "metrics": metrics,
        "num_samples": len(results),
        "results": results
    }
    
    # Save to file
    out_dir = cfg['out_dir']
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"eval_{split}_results.json")
    
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    
    logger.info(f"✓ Results saved to {out_path}")
    
    # Also save metrics summary
    metrics_path = os.path.join(out_dir, f"eval_{split}_metrics.txt")
    with open(metrics_path, "w") as f:
        f.write(f"Evaluation Results - {model_type} on {split}\n")
        f.write("=" * 50 + "\n")
        for k, v in metrics.items():
            f.write(f"{k:>10s}: {v:.4f}\n")
    
    logger.info(f"✓ Metrics saved to {metrics_path}")
    
    return out_path


def main():
    parser = argparse.ArgumentParser(description="Evaluate trained models")
    parser.add_argument("--model_type", choices=["text2text", "image2text", "fusion"], required=True,
                        help="Type of model to evaluate")
    parser.add_argument("--config", required=True, help="Path to config YAML file")
    parser.add_argument("--split", choices=["train", "val", "test"], default="val",
                        help="Dataset split to evaluate on")
    parser.add_argument("--batch_size", type=int, default=None,
                        help="Override batch size from config")
    args = parser.parse_args()
    
    # Load config
    cfg, opt_cfg = load_config(args.config)
    
    # Override batch size if specified
    if args.batch_size is not None:
        cfg['eval_batch_size'] = args.batch_size
    
    # Device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Using device: {device}")
    
    # Load model
    logger.info("=" * 50)
    logger.info(f"Evaluating {args.model_type} model")
    logger.info(f"Config: {args.config}")
    logger.info(f"Split: {args.split}")
    logger.info(f"Selected option: {cfg.get('selected_option')}")
    logger.info("=" * 50)
    
    model, tokenizer = load_model_and_tokenizer(cfg, opt_cfg, args.model_type, device)
    
    # Load dataset
    ds = load_dataset_for_eval(cfg, opt_cfg, args.model_type, split=args.split)
    
    # Create dataloader
    eval_bs = cfg.get('eval_batch_size', 4)
    loader = DataLoader(
        ds,
        batch_size=eval_bs,
        shuffle=False,
        num_workers=2,
        pin_memory=True if device == "cuda" else False
    )
    
    # Evaluate
    inputs, predictions, labels = evaluate_model(
        model, tokenizer, loader, cfg, args.model_type, device
    )
    
    # Compute metrics
    metrics = compute_metrics(predictions, labels)
    
    # Print results
    logger.info("=" * 50)
    logger.info("Evaluation Results:")
    for k, v in metrics.items():
        logger.info(f"  {k:>10s}: {v:.4f}")
    logger.info("=" * 50)
    
    # Save results
    save_results(cfg, args.model_type, args.split, metrics, inputs, predictions, labels)
    
    logger.info("Evaluation completed successfully!")


if __name__ == "__main__":
    main()