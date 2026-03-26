# train.py
import argparse
import os
import torch
import numpy as np
import yaml
from datasets import load_dataset, Dataset
from transformers import (
    Trainer, 
    TrainingArguments, 
    AutoTokenizer,
    EarlyStoppingCallback,
    get_scheduler
)
from torch.utils.data import DataLoader
from models.text2text import Text2TextModel
from models.image2text import Image2TextModel
from models.image_text_fusion import ImageTextFusionModel
from data.prepare_text2text import FindingsImpressionDataset
from data.prepare_image2text import ImageReportDataset
from data.prepare_fusion import FusionDataset
import evaluate
from tqdm.auto import tqdm


class CustomTrainer(Trainer):
    """Custom Trainer với compute_metrics cho fusion model"""
    
    def __init__(self, *args, tokenizer=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.tokenizer = tokenizer
        self.bleu_metric = evaluate.load("bleu")
        
    def compute_metrics(self, eval_pred):
        predictions, labels = eval_pred
        
        # Decode predictions và labels
        if isinstance(predictions, tuple):
            predictions = predictions[0]
            
        decoded_preds = self.tokenizer.batch_decode(predictions, skip_special_tokens=True)
        
        # Replace -100 trong labels (ignored index)
        labels = np.where(labels != -100, labels, self.tokenizer.pad_token_id)
        decoded_labels = self.tokenizer.batch_decode(labels, skip_special_tokens=True)
        
        # Clean text
        decoded_preds = [pred.strip() for pred in decoded_preds]
        decoded_labels = [[label.strip()] for label in decoded_labels]  # BLEU expects list of references
        
        # Compute BLEU
        bleu_result = self.bleu_metric.compute(predictions=decoded_preds, references=decoded_labels)
        
        return {
            "bleu": bleu_result["bleu"],
            "bleu1": bleu_result["precisions"][0],
            "bleu2": bleu_result["precisions"][1], 
            "bleu3": bleu_result["precisions"][2],
            "bleu4": bleu_result["precisions"][3],
        }


def preprocess_logits_for_metrics(logits, labels):
    """
    Hàm xử lý logits để giảm memory usage:
    - nếu logits là tuple, lấy phần logits
    - chuyển logits -> token ids bằng argmax
    """
    if isinstance(logits, tuple):
        logits = logits[0]
    # logits có dạng [batch, seq_len, vocab_size]
    preds_ids = torch.argmax(logits, dim=-1)
    return preds_ids, labels


def compute_metrics_text2text(tokenizer):
    bleu_metric = evaluate.load("bleu")
    rouge_metric = evaluate.load("rouge")

    def compute_metrics(eval_pred):
        preds, labels = eval_pred

        # 1. Unwrap if preds is tuple: lấy phần đầu
        if isinstance(preds, tuple):
            preds = preds[0]

        # 2. Nếu là logits: ndim == 3
        # Shape: (batch_size, seq_len, vocab_size)
        if isinstance(preds, np.ndarray) and preds.ndim == 3:
            preds = np.argmax(preds, axis=-1)

        # 3. Đảm bảo labels là numpy array
        if isinstance(labels, torch.Tensor):
            labels = labels.cpu().numpy()
        elif not isinstance(labels, np.ndarray):
            labels = np.array(labels)

        # 4. Thay -100 trong labels thành pad_token_id để decode
        pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
        labels = np.where(labels != -100, labels, pad_token_id)

        # 5. Tương tự sanitize preds: các giá trị âm hoặc vượt vocab_size -> pad_token_id
        preds = np.array(preds, dtype=int)
        # âm
        preds = np.where(preds < 0, pad_token_id, preds)
        # vượt vocab
        max_id = tokenizer.vocab_size - 1
        preds = np.where(preds > max_id, pad_token_id, preds)

        # 6. Convert mỗi sample về chuỗi
        decoded_preds = tokenizer.batch_decode(preds, skip_special_tokens=True)
        decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)

        decoded_preds = [pred.strip() for pred in decoded_preds]
        decoded_labels = [lab.strip() for lab in decoded_labels]

        # 7. Tính metric
        bleu_res = bleu_metric.compute(
            predictions=decoded_preds,
            references=[[lab] for lab in decoded_labels]
        )
        rouge_res = rouge_metric.compute(
            predictions=decoded_preds,
            references=decoded_labels
        )

        return {
            "bleu": bleu_res["bleu"],
            "rouge1": rouge_res["rouge1"],
            "rouge2": rouge_res["rouge2"],
            "rougeL": rouge_res["rougeL"],
        }

    return compute_metrics

def compute_metrics_image2text(tokenizer):
    """Compute metrics function cho image2text"""
    bleu_metric = evaluate.load("bleu")
    
    def compute_metrics(eval_pred):
        predictions, labels = eval_pred
        
        # Decode
        decoded_preds = tokenizer.batch_decode(predictions, skip_special_tokens=True)
        labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
        decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)
        
        # Clean
        decoded_preds = [pred.strip() for pred in decoded_preds]
        decoded_labels = [[label.strip()] for label in decoded_labels]
        
        # BLEU
        bleu_result = bleu_metric.compute(predictions=decoded_preds, references=decoded_labels)
        
        return {
            "bleu": bleu_result["bleu"],
            "bleu4": bleu_result["precisions"][3] if len(bleu_result["precisions"]) > 3 else 0,
        }
    
    return compute_metrics


# def train_text2text(cfg):
#     # ✅ lấy option được chọn
#     opt = cfg["options"][cfg["selected_option"]]

#     # Load datasets
#     is_causal = opt.get("type", "seq2seq") == "causal"

#     train_ds = FindingsImpressionDataset(
#         cfg['train_json'],
#         tokenizer_name=opt['tokenizer'],
#         max_input=cfg['max_input'],
#         max_target=cfg['max_target'],
#         causal=is_causal   # ✅ thêm tham số
#     )
    
#     val_ds = FindingsImpressionDataset(
#         cfg['test_json'],
#         tokenizer_name=opt['tokenizer'],
#         max_input=cfg['max_input'],
#         max_target=cfg['max_target'],
#         causal=is_causal
#     ) if 'test_json' in cfg else None
    

#     # ✅ load model & tokenizer từ option
#     model_wrapper = Text2TextModel(
#         model_name=opt['model_name'],
#         model_type=opt.get('type', 'seq2seq')  # mặc định seq2seq nếu không có
#     )
#     model = model_wrapper.model
#     tokenizer = model_wrapper.tokenizer


#     eval_bs = cfg.get('eval_batch_size', 1)

#     training_args = TrainingArguments(
#         output_dir=cfg['out_dir'],
#         overwrite_output_dir=True,
#         num_train_epochs=cfg['epochs'],
#         per_device_train_batch_size=cfg['batch_size'],
#         per_device_eval_batch_size=eval_bs,
#         learning_rate=cfg['lr'],
#         warmup_steps=cfg.get('warmup_steps', 100),
#         logging_dir=f"{cfg['out_dir']}/logs",
#         logging_steps=cfg.get('logging_steps', 50),
#         eval_strategy="steps" if val_ds else "no",
#         eval_steps=cfg.get('eval_steps', 200),
#         save_strategy="steps",
#         eval_accumulation_steps=1,  # thử 1, nếu vẫn OOM thử tăng lên
#         load_best_model_at_end=True if val_ds else False,
#         greater_is_better=True,
#         save_total_limit=2,
#         dataloader_pin_memory=False,
#         remove_unused_columns=True,
#         report_to=["tensorboard"],
#         fp16=torch.cuda.is_available(),
#         dataloader_num_workers=2,
#         gradient_accumulation_steps=cfg.get('gradient_accumulation_steps', 1),
#         # Thêm batch_eval_metrics nếu phiên bản Transformers hỗ trợ
#         # batch_eval_metrics=cfg.get('batch_eval_metrics', False)
#     )

#     trainer = Trainer(
#         model=model,
#         args=training_args,
#         train_dataset=train_ds,
#         eval_dataset=val_ds,
#         compute_metrics=compute_metrics_text2text(tokenizer) if val_ds else None,
#         tokenizer=tokenizer,
#         preprocess_logits_for_metrics=preprocess_logits_for_metrics,
#         # callbacks=[EarlyStoppingCallback(early_stopping_patience=cfg.get('early_stopping_patience', 2))] if val_ds else None,
#     )

#     print(f"Starting training with {len(train_ds)} training samples")
#     if val_ds:
#         print(f"Validation set: {len(val_ds)} samples")

#     trainer.train()

#     # clear cache sau training và sau eval
#     if torch.cuda.is_available():
#         torch.cuda.empty_cache()

#     trainer.save_model()
#     tokenizer.save_pretrained(cfg['out_dir'])
#     print(f"Model and tokenizer saved to {cfg['out_dir']}")

#     if val_ds:
#         eval_results = trainer.evaluate()
#         print("Final evaluation results:")
#         for key, value in eval_results.items():
#             print(f"  {key}: {value:.4f}")
#         with open(f"{cfg['out_dir']}/eval_results.json", 'w') as f:
#             import json
#             json.dump(eval_results, f, indent=2)

def train_text2text(cfg):
    """Train text2text model - matches image2text format"""
    import logging
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)
    
    # Get selected option
    opt = cfg["options"][cfg["selected_option"]]
    
    # Load datasets
    logger.info("Loading datasets...")
    is_causal = opt.get('type', 'seq2seq') == 'causal'
    
    train_ds = FindingsImpressionDataset(
        cfg['train_json'],
        tokenizer_name=opt['tokenizer'],
        max_input=cfg['max_input'],
        max_target=cfg['max_target'],
        causal=is_causal
    )
    
    val_ds = FindingsImpressionDataset(
        cfg['val_json'],
        tokenizer_name=opt['tokenizer'],
        max_input=cfg['max_input'],
        max_target=cfg['max_target'],
        causal=is_causal
    ) if 'val_json' in cfg else None
    
    logger.info(f"Train samples: {len(train_ds)}")
    if val_ds:
        logger.info(f"Val samples: {len(val_ds)}")
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Using device: {device}")
    
    # Initialize model
    logger.info("Initializing text2text model...")
    model = Text2TextModel(
        model_name=opt['model_name'],
        model_type=opt.get('type', 'seq2seq'),
        device=device,
        trust_remote_code=True
    ).to(device)
    
    tokenizer = model.tokenizer
    is_seq2seq = model.is_seq2seq
    
    # Optimizer with weight decay
    no_decay = ["bias", "LayerNorm.weight", "layer_norm.weight"]
    optimizer_grouped_parameters = [
        {
            "params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
            "weight_decay": cfg.get('weight_decay', 0.01),
        },
        {
            "params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
            "weight_decay": 0.0,
        },
    ]
    optimizer = torch.optim.AdamW(optimizer_grouped_parameters, lr=cfg['lr'])
    
    # Learning rate scheduler
    num_training_steps = len(train_ds) // cfg['batch_size'] * cfg['epochs']
    num_warmup_steps = cfg.get('warmup_steps', 500)
    
    scheduler = get_scheduler(
        "linear",
        optimizer=optimizer,
        num_warmup_steps=num_warmup_steps,
        num_training_steps=num_training_steps
    )
    
    # Create output directory
    os.makedirs(cfg['out_dir'], exist_ok=True)
    os.makedirs(f"{cfg['out_dir']}/logs", exist_ok=True)
    
    # Save config
    import json
    with open(f"{cfg['out_dir']}/config.json", 'w') as f:
        json.dump(cfg, f, indent=2)
    
    # Setup logging
    from torch.utils.tensorboard import SummaryWriter
    writer = SummaryWriter(f"{cfg['out_dir']}/logs")
    
    # Data loaders
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg['batch_size'],
        shuffle=True,
        num_workers=cfg.get('dataloader_num_workers', 4),
        pin_memory=cfg.get('pin_memory', True)
    )
    
    if val_ds:
        val_loader = DataLoader(
            val_ds,
            batch_size=cfg.get('eval_batch_size', cfg['batch_size']),
            shuffle=False,
            num_workers=cfg.get('dataloader_num_workers', 4),
            pin_memory=cfg.get('pin_memory', True)
        )
    
    # Training state
    global_step = 0
    best_bleu = 0
    best_loss = float('inf')
    patience_counter = 0
    
    # Gradient accumulation
    grad_accum_steps = cfg.get('gradient_accumulation_steps', 1)
    
    logger.info("=" * 50)
    logger.info("Starting training...")
    logger.info(f"Total epochs: {cfg['epochs']}")
    logger.info(f"Batch size: {cfg['batch_size']} x {grad_accum_steps} (effective: {cfg['batch_size'] * grad_accum_steps})")
    logger.info(f"Learning rate: {cfg['lr']}")
    logger.info(f"Model: {opt['model_name']}")
    logger.info(f"Model type: {opt.get('type', 'seq2seq')}")
    logger.info("=" * 50)
    
    # Training loop
    for epoch in range(cfg['epochs']):
        model.train()
        epoch_loss = 0
        optimizer.zero_grad()
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{cfg['epochs']}")
        
        for batch_idx, batch in enumerate(pbar):
            try:
                # Move to device
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                labels = batch['labels'].to(device)
                
                # Forward pass
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels
                )
                
                loss = outputs.loss / grad_accum_steps
                
                # Backward
                loss.backward()
                
                # Update weights after accumulation
                if (batch_idx + 1) % grad_accum_steps == 0:
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(),
                        max_norm=cfg.get('max_grad_norm', 1.0)
                    )
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()
                    global_step += 1
                    
                    # Logging
                    if global_step % cfg.get('logging_steps', 50) == 0:
                        writer.add_scalar('train/loss', loss.item() * grad_accum_steps, global_step)
                        writer.add_scalar('train/lr', scheduler.get_last_lr()[0], global_step)
                
                epoch_loss += loss.item() * grad_accum_steps
                pbar.set_postfix({
                    'loss': f"{loss.item() * grad_accum_steps:.4f}",
                    'lr': f"{scheduler.get_last_lr()[0]:.2e}"
                })
                
            except RuntimeError as e:
                logger.error(f"Error in batch {batch_idx}: {e}")
                if "out of memory" in str(e):
                    logger.error("OOM error - try reducing batch_size or increasing gradient_accumulation_steps")
                    torch.cuda.empty_cache()
                    continue
                else:
                    raise e
        
        avg_train_loss = epoch_loss / len(train_loader)
        logger.info(f"Epoch {epoch+1} - Train Loss: {avg_train_loss:.4f}")
        
        # Validation
        if val_ds and (epoch + 1) % cfg.get('eval_epochs', 1) == 0:
            logger.info("Running validation...")
            model.eval()
            val_loss = 0
            predictions = []
            references = []
            
            with torch.no_grad():
                for batch in tqdm(val_loader, desc="Validation"):
                    try:
                        input_ids = batch['input_ids'].to(device)
                        attention_mask = batch['attention_mask'].to(device)
                        labels = batch['labels'].to(device)
                        
                        # Loss calculation
                        outputs = model(
                            input_ids=input_ids,
                            attention_mask=attention_mask,
                            labels=labels
                        )
                        
                        val_loss += outputs.loss.item()
                        
                        # Generate predictions
                        generated_ids = model.generate(
                            input_ids=input_ids,
                            attention_mask=attention_mask,
                            max_length=cfg.get('max_length', 128),
                            num_beams=cfg.get('num_beams', 4),
                            early_stopping=cfg.get('early_stopping', True),
                            no_repeat_ngram_size=cfg.get('no_repeat_ngram_size', 3),
                            length_penalty=cfg.get('length_penalty', 1.0)
                        )
                        
                        # Decode predictions
                        pred_texts = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
                        
                        # Decode labels
                        labels_decoded = labels.clone()
                        labels_decoded[labels_decoded == -100] = tokenizer.pad_token_id
                        label_texts = tokenizer.batch_decode(labels_decoded, skip_special_tokens=True)
                        
                        predictions.extend([pred.strip() for pred in pred_texts])
                        references.extend([[ref.strip()] for ref in label_texts])
                        
                    except RuntimeError as e:
                        logger.error(f"Error in validation batch: {e}")
                        if "out of memory" in str(e):
                            torch.cuda.empty_cache()
                            continue
                        else:
                            raise e
            
            # Compute metrics
            avg_val_loss = val_loss / len(val_loader)
            
            bleu_metric = evaluate.load("bleu")
            rouge_metric = evaluate.load("rouge")
            
            bleu_score = bleu_metric.compute(predictions=predictions, references=references)
            rouge_score = rouge_metric.compute(predictions=predictions, references=[ref[0] for ref in references])
            
            # Log metrics
            writer.add_scalar('val/loss', avg_val_loss, global_step)
            writer.add_scalar('val/bleu', bleu_score['bleu'], global_step)
            writer.add_scalar('val/bleu4', bleu_score['precisions'][3] if len(bleu_score['precisions']) > 3 else 0, global_step)
            writer.add_scalar('val/rouge1', rouge_score['rouge1'], global_step)
            writer.add_scalar('val/rouge2', rouge_score['rouge2'], global_step)
            writer.add_scalar('val/rougeL', rouge_score['rougeL'], global_step)
            
            logger.info(f"Validation Results:")
            logger.info(f"  Loss: {avg_val_loss:.4f}")
            logger.info(f"  BLEU: {bleu_score['bleu']:.4f}")
            logger.info(f"  BLEU-4: {bleu_score['precisions'][3] if len(bleu_score['precisions']) > 3 else 0:.4f}")
            logger.info(f"  ROUGE-1: {rouge_score['rouge1']:.4f}")
            logger.info(f"  ROUGE-2: {rouge_score['rouge2']:.4f}")
            logger.info(f"  ROUGE-L: {rouge_score['rougeL']:.4f}")
            
            # Save best model based on BLEU
            if bleu_score['bleu'] > best_bleu:
                best_bleu = bleu_score['bleu']
                best_loss = avg_val_loss
                
                checkpoint_path = f"{cfg['out_dir']}/best_model.pt"
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                    'bleu': best_bleu,
                    'loss': best_loss,
                    'config': cfg,
                }, checkpoint_path)
                
                # Also save tokenizer
                tokenizer.save_pretrained(f"{cfg['out_dir']}/best_tokenizer")
                
                logger.info(f"✓ New best model saved! BLEU: {best_bleu:.4f}")
                patience_counter = 0
            else:
                patience_counter += 1
                logger.info(f"No improvement. Patience: {patience_counter}/{cfg.get('early_stopping_patience', 3)}")
                
                # Early stopping
                if patience_counter >= cfg.get('early_stopping_patience', 3):
                    logger.info("Early stopping triggered!")
                    break
        
        # Save periodic checkpoint
        if (epoch + 1) % cfg.get('save_epochs', 2) == 0:
            checkpoint_path = f"{cfg['out_dir']}/checkpoint_epoch_{epoch+1}.pt"
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'loss': avg_train_loss,
                'config': cfg,
            }, checkpoint_path)
            logger.info(f"Checkpoint saved: {checkpoint_path}")
        
        # Clear cache
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    
    # Save final model
    final_path = f"{cfg['out_dir']}/final_model.pt"
    torch.save({
        'model_state_dict': model.state_dict(),
        'config': cfg,
        'best_bleu': best_bleu,
        'best_loss': best_loss,
    }, final_path)
    
    # Save final tokenizer
    tokenizer.save_pretrained(f"{cfg['out_dir']}/final_tokenizer")
    
    logger.info("=" * 50)
    logger.info("Training completed!")
    logger.info(f"Best BLEU: {best_bleu:.4f}")
    logger.info(f"Best Loss: {best_loss:.4f}")
    logger.info(f"Models saved to: {cfg['out_dir']}")
    logger.info("=" * 50)
    
    writer.close()

def train_image2text(cfg):
    """Train image2text model with proper config and checkpointing"""
    import logging
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)
    
    # Get selected option
    opt = cfg["options"][cfg["selected_option"]]
    
    # Check if open_clip is needed
    if "biomedclip" in opt['vision'].lower():
        try:
            import open_clip
            logger.info("✓ open_clip is available for BiomedCLIP")
        except ImportError:
            logger.error("BiomedCLIP requires open_clip. Please install it:")
            logger.error("pip install open-clip-torch")
            raise ImportError("open_clip is required for BiomedCLIP")
    
    # Load datasets
    logger.info("Loading datasets...")
    train_ds = ImageReportDataset(cfg['train_json'], tokenizer_name=opt['decoder_tokenizer'])
    val_ds = ImageReportDataset(cfg['val_json'], tokenizer_name=opt['decoder_tokenizer']) if 'val_json' in cfg else None
    
    logger.info(f"Train samples: {len(train_ds)}")
    if val_ds:
        logger.info(f"Val samples: {len(val_ds)}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Using device: {device}")
    
    # Initialize model
    logger.info("Initializing image2text model...")
    model = Image2TextModel(
        vision_name=opt['vision'],
        decoder_name=opt['decoder'],
        decoder_type=opt.get('type', 'seq2seq'),
        prefix_length=cfg.get('prefix_length', 16),
        device=device,
        trust_remote_code=True,
    ).to(device)
    
    tokenizer = model.tokenizer
    is_seq2seq = model.is_seq2seq
    
    # Optimizer with weight decay
    no_decay = ["bias", "LayerNorm.weight"]
    optimizer_grouped_parameters = [
        {
            "params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
            "weight_decay": cfg.get('weight_decay', 0.01),
        },
        {
            "params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
            "weight_decay": 0.0,
        },
    ]
    optimizer = torch.optim.AdamW(optimizer_grouped_parameters, lr=cfg['lr'])
    
    # Learning rate scheduler
    num_training_steps = len(train_ds) // cfg['batch_size'] * cfg['epochs']
    num_warmup_steps = cfg.get('warmup_steps', 500)
    
    scheduler = get_scheduler(
        "linear",
        optimizer=optimizer,
        num_warmup_steps=num_warmup_steps,
        num_training_steps=num_training_steps
    )
    
    # Create output directory
    os.makedirs(cfg['out_dir'], exist_ok=True)
    os.makedirs(f"{cfg['out_dir']}/logs", exist_ok=True)
    
    # Save config
    import json
    with open(f"{cfg['out_dir']}/config.json", 'w') as f:
        json.dump(cfg, f, indent=2)
    
    # Setup logging
    from torch.utils.tensorboard import SummaryWriter
    writer = SummaryWriter(f"{cfg['out_dir']}/logs")
    
    # Data loaders
    train_loader = DataLoader(
        train_ds, 
        batch_size=cfg['batch_size'], 
        shuffle=True,
        num_workers=cfg.get('dataloader_num_workers', 2),
        pin_memory=cfg.get('pin_memory', True)
    )
    
    if val_ds:
        val_loader = DataLoader(
            val_ds, 
            batch_size=cfg.get('eval_batch_size', cfg['batch_size']), 
            shuffle=False,
            num_workers=cfg.get('dataloader_num_workers', 2),
            pin_memory=cfg.get('pin_memory', True)
        )
    
    # Training state
    global_step = 0
    best_bleu = 0
    best_loss = float('inf')
    patience_counter = 0
    
    # Gradient accumulation
    grad_accum_steps = cfg.get('gradient_accumulation_steps', 1)
    
    logger.info("=" * 50)
    logger.info("Starting training...")
    logger.info(f"Total epochs: {cfg['epochs']}")
    logger.info(f"Batch size: {cfg['batch_size']} x {grad_accum_steps} (effective: {cfg['batch_size'] * grad_accum_steps})")
    logger.info(f"Learning rate: {cfg['lr']}")
    logger.info(f"Vision encoder: {opt['vision']}")
    logger.info(f"Decoder: {opt['decoder']}")
    logger.info(f"Decoder type: {opt.get('type', 'seq2seq')}")
    logger.info("=" * 50)
    
    # Training loop
    for epoch in range(cfg['epochs']):
        model.train()
        epoch_loss = 0
        optimizer.zero_grad()
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{cfg['epochs']}")
        
        for batch_idx, batch in enumerate(pbar):
            # Move to device
            pixel_values = batch['pixel_values'].to(device)
            labels = batch['labels'].to(device)
            
            # Forward pass - FIXED: Only pass what the model needs
            try:
                if is_seq2seq:
                    # Seq2seq models: pixel_values + labels
                    # The model will handle decoder_input_ids internally
                    outputs = model(
                        pixel_values=pixel_values,
                        labels=labels
                    )
                else:
                    # Causal models: pixel_values + labels
                    # For causal, we might need input_ids, but during training
                    # we can let the model handle it with labels only
                    outputs = model(
                        pixel_values=pixel_values,
                        labels=labels
                    )
                
                loss = outputs.loss / grad_accum_steps  # normalize loss
                
                # Backward
                loss.backward()
                
                # Update weights after accumulation
                if (batch_idx + 1) % grad_accum_steps == 0:
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(), 
                        max_norm=cfg.get('max_grad_norm', 1.0)
                    )
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()
                    global_step += 1
                    
                    # Logging
                    if global_step % cfg.get('logging_steps', 50) == 0:
                        writer.add_scalar('train/loss', loss.item() * grad_accum_steps, global_step)
                        writer.add_scalar('train/lr', scheduler.get_last_lr()[0], global_step)
                
                epoch_loss += loss.item() * grad_accum_steps
                pbar.set_postfix({
                    'loss': f"{loss.item() * grad_accum_steps:.4f}",
                    'lr': f"{scheduler.get_last_lr()[0]:.2e}"
                })
                
            except RuntimeError as e:
                logger.error(f"Error in batch {batch_idx}: {e}")
                if "out of memory" in str(e):
                    logger.error("OOM error - try reducing batch_size or increasing gradient_accumulation_steps")
                    torch.cuda.empty_cache()
                    continue
                else:
                    raise e
        
        avg_train_loss = epoch_loss / len(train_loader)
        logger.info(f"Epoch {epoch+1} - Train Loss: {avg_train_loss:.4f}")
        
        # Validation
        if val_ds and (epoch + 1) % cfg.get('eval_epochs', 1) == 0:
            logger.info("Running validation...")
            model.eval()
            val_loss = 0
            predictions = []
            references = []
            
            with torch.no_grad():
                for batch in tqdm(val_loader, desc="Validation"):
                    try:
                        pixel_values = batch['pixel_values'].to(device)
                        labels = batch['labels'].to(device)
                        
                        # Loss calculation
                        if is_seq2seq:
                            outputs = model(
                                pixel_values=pixel_values,
                                labels=labels
                            )
                        else:
                            outputs = model(
                                pixel_values=pixel_values,
                                labels=labels
                            )
                        
                        val_loss += outputs.loss.item()
                        
                        # Generate predictions (returns token IDs)
                        generated_ids = model.generate(
                            pixel_values=pixel_values,
                            max_length=cfg.get('max_length', 256),
                            num_beams=cfg.get('num_beams', 4),
                            early_stopping=cfg.get('early_stopping', True),
                            no_repeat_ngram_size=cfg.get('no_repeat_ngram_size', 3),
                            length_penalty=cfg.get('length_penalty', 1.0)
                        )
                        
                        # Decode token IDs to text
                        pred_texts = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
                        
                        # Prepare labels for decoding
                        labels_decoded = labels.clone()
                        labels_decoded[labels_decoded == -100] = tokenizer.pad_token_id
                        label_texts = tokenizer.batch_decode(labels_decoded, skip_special_tokens=True)
                        
                        predictions.extend([pred.strip() for pred in pred_texts])
                        references.extend([[ref.strip()] for ref in label_texts])
                        
                    except RuntimeError as e:
                        logger.error(f"Error in validation batch: {e}")
                        if "out of memory" in str(e):
                            torch.cuda.empty_cache()
                            continue
                        else:
                            raise e
            
            # Compute metrics
            avg_val_loss = val_loss / len(val_loader)
            
            bleu_metric = evaluate.load("bleu")
            rouge_metric = evaluate.load("rouge")
            
            bleu_score = bleu_metric.compute(predictions=predictions, references=references)
            rouge_score = rouge_metric.compute(predictions=predictions, references=[ref[0] for ref in references])
            
            # Log metrics
            writer.add_scalar('val/loss', avg_val_loss, global_step)
            writer.add_scalar('val/bleu', bleu_score['bleu'], global_step)
            writer.add_scalar('val/bleu4', bleu_score['precisions'][3] if len(bleu_score['precisions']) > 3 else 0, global_step)
            writer.add_scalar('val/rouge1', rouge_score['rouge1'], global_step)
            writer.add_scalar('val/rouge2', rouge_score['rouge2'], global_step)
            writer.add_scalar('val/rougeL', rouge_score['rougeL'], global_step)
            
            logger.info(f"Validation Results:")
            logger.info(f"  Loss: {avg_val_loss:.4f}")
            logger.info(f"  BLEU: {bleu_score['bleu']:.4f}")
            logger.info(f"  BLEU-4: {bleu_score['precisions'][3] if len(bleu_score['precisions']) > 3 else 0:.4f}")
            logger.info(f"  ROUGE-1: {rouge_score['rouge1']:.4f}")
            logger.info(f"  ROUGE-2: {rouge_score['rouge2']:.4f}")
            logger.info(f"  ROUGE-L: {rouge_score['rougeL']:.4f}")
            
            # Save best model based on BLEU
            if bleu_score['bleu'] > best_bleu:
                best_bleu = bleu_score['bleu']
                best_loss = avg_val_loss
                
                checkpoint_path = f"{cfg['out_dir']}/best_model.pt"
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                    'bleu': best_bleu,
                    'loss': best_loss,
                    'config': cfg,
                }, checkpoint_path)
                
                # Also save tokenizer
                tokenizer.save_pretrained(f"{cfg['out_dir']}/best_tokenizer")
                
                logger.info(f"✓ New best model saved! BLEU: {best_bleu:.4f}")
                patience_counter = 0
            else:
                patience_counter += 1
                logger.info(f"No improvement. Patience: {patience_counter}/{cfg.get('early_stopping_patience', 3)}")
                
                # Early stopping
                if patience_counter >= cfg.get('early_stopping_patience', 3):
                    logger.info("Early stopping triggered!")
                    break
        
        # Save periodic checkpoint
        if (epoch + 1) % cfg.get('save_epochs', 2) == 0:
            checkpoint_path = f"{cfg['out_dir']}/checkpoint_epoch_{epoch+1}.pt"
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'loss': avg_train_loss,
                'config': cfg,
            }, checkpoint_path)
            logger.info(f"Checkpoint saved: {checkpoint_path}")
        
        # Clear cache
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    
    # Save final model
    final_path = f"{cfg['out_dir']}/final_model.pt"
    torch.save({
        'model_state_dict': model.state_dict(),
        'config': cfg,
        'best_bleu': best_bleu,
        'best_loss': best_loss,
    }, final_path)
    
    # Save final tokenizer
    tokenizer.save_pretrained(f"{cfg['out_dir']}/final_tokenizer")
    
    logger.info("=" * 50)
    logger.info("Training completed!")
    logger.info(f"Best BLEU: {best_bleu:.4f}")
    logger.info(f"Best Loss: {best_loss:.4f}")
    logger.info(f"Models saved to: {cfg['out_dir']}")
    logger.info("=" * 50)
    
    writer.close()


def train_fusion(cfg):
    """Train fusion model with proper config and checkpointing"""
    import logging
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)
    
    # Get selected option
    opt = cfg["options"][cfg["selected_option"]]
    
    # Load datasets
    logger.info("Loading datasets...")
    train_ds = FusionDataset(cfg['train_json'])
    val_ds = FusionDataset(cfg['val_json']) if 'val_json' in cfg else None
    
    logger.info(f"Train samples: {len(train_ds)}")
    if val_ds:
        logger.info(f"Val samples: {len(val_ds)}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Using device: {device}")
    
    # Initialize model with config parameters
    logger.info("Initializing fusion model...")
    model = ImageTextFusionModel(
        vision_model_name=opt['vision_model_name'],
        text_encoder_name=opt['text_encoder_name'],
        decoder_name=opt['decoder_name'],
        fusion_type=cfg.get("fusion_type", "concat"),
        d_model=cfg.get("d_model", 768),
        device=device
    ).to(device)

    # Load tokenizer from decoder
    tokenizer = AutoTokenizer.from_pretrained(opt['decoder_name'], trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Optimizer with weight decay
    no_decay = ["bias", "LayerNorm.weight"]
    optimizer_grouped_parameters = [
        {
            "params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
            "weight_decay": 0.01,
        },
        {
            "params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
            "weight_decay": 0.0,
        },
    ]
    optimizer = torch.optim.AdamW(optimizer_grouped_parameters, lr=cfg['lr'])
    
    # Learning rate scheduler
    num_training_steps = len(train_ds) // cfg['batch_size'] * cfg['epochs']
    num_warmup_steps = cfg.get('warmup_steps', 500)
    
    scheduler = get_scheduler(
        "linear",
        optimizer=optimizer,
        num_warmup_steps=num_warmup_steps,
        num_training_steps=num_training_steps
    )
    
    # Create output directory
    os.makedirs(cfg['out_dir'], exist_ok=True)
    os.makedirs(f"{cfg['out_dir']}/logs", exist_ok=True)
    
    # Save config
    import json
    with open(f"{cfg['out_dir']}/config.json", 'w') as f:
        json.dump(cfg, f, indent=2)
    
    # Setup logging
    from torch.utils.tensorboard import SummaryWriter
    writer = SummaryWriter(f"{cfg['out_dir']}/logs")
    
    # Data loaders
    train_loader = DataLoader(
        train_ds, 
        batch_size=cfg['batch_size'], 
        shuffle=True,
        num_workers=2,
        pin_memory=True
    )
    
    if val_ds:
        val_loader = DataLoader(
            val_ds, 
            batch_size=cfg.get('eval_batch_size', cfg['batch_size']), 
            shuffle=False,
            num_workers=2,
            pin_memory=True
        )
    
    # Training state
    global_step = 0
    best_bleu = 0
    best_loss = float('inf')
    patience_counter = 0
    
    # Gradient accumulation
    grad_accum_steps = cfg.get('gradient_accumulation_steps', 1)
    
    logger.info("=" * 50)
    logger.info("Starting training...")
    logger.info(f"Total epochs: {cfg['epochs']}")
    logger.info(f"Batch size: {cfg['batch_size']} x {grad_accum_steps} (effective: {cfg['batch_size'] * grad_accum_steps})")
    logger.info(f"Learning rate: {cfg['lr']}")
    logger.info(f"Fusion type: {cfg.get('fusion_type', 'concat')}")
    logger.info("=" * 50)
    
    # Training loop
    for epoch in range(cfg['epochs']):
        model.train()
        epoch_loss = 0
        optimizer.zero_grad()
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{cfg['epochs']}")
        
        for batch_idx, batch in enumerate(pbar):
            # Move to device
            pixel = batch['pixel_values'].to(device)
            input_ids = batch['input_ids'].to(device)
            attn = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            
            # Forward pass
            try:
                out = model(
                    pixel_values=pixel, 
                    input_ids=input_ids, 
                    attention_mask=attn, 
                    labels=labels
                )
                loss = out.loss / grad_accum_steps  # normalize loss
                
                # Backward
                loss.backward()
                
                # Update weights after accumulation
                if (batch_idx + 1) % grad_accum_steps == 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()
                    global_step += 1
                    
                    # Logging
                    if global_step % cfg.get('logging_steps', 50) == 0:
                        writer.add_scalar('train/loss', loss.item() * grad_accum_steps, global_step)
                        writer.add_scalar('train/lr', scheduler.get_last_lr()[0], global_step)
                
                epoch_loss += loss.item() * grad_accum_steps
                pbar.set_postfix({
                    'loss': f"{loss.item() * grad_accum_steps:.4f}",
                    'lr': f"{scheduler.get_last_lr()[0]:.2e}"
                })
                
            except RuntimeError as e:
                logger.error(f"Error in batch {batch_idx}: {e}")
                if "out of memory" in str(e):
                    logger.error("OOM error - try reducing batch_size or increasing gradient_accumulation_steps")
                    torch.cuda.empty_cache()
                    continue
                else:
                    raise e
        
        avg_train_loss = epoch_loss / len(train_loader)
        logger.info(f"Epoch {epoch+1} - Train Loss: {avg_train_loss:.4f}")
        
        # Validation
        if val_ds and (epoch + 1) % cfg.get('eval_epochs', 1) == 0:
            logger.info("Running validation...")
            model.eval()
            val_loss = 0
            predictions = []
            references = []
            
            with torch.no_grad():
                for batch in tqdm(val_loader, desc="Validation"):
                    try:
                        pixel = batch['pixel_values'].to(device)
                        input_ids = batch['input_ids'].to(device)
                        attn = batch['attention_mask'].to(device)
                        labels = batch['labels'].to(device)
                        
                        # Loss
                        out = model(
                            pixel_values=pixel, 
                            input_ids=input_ids, 
                            attention_mask=attn, 
                            labels=labels
                        )
                        val_loss += out.loss.item()
                        
                        # Generate predictions
                        generated = model.generate(
                            pixel_values=pixel, 
                            input_ids=input_ids, 
                            attention_mask=attn,
                            max_length=cfg.get('max_length', 256),
                            num_beams=cfg.get('num_beams', 4),
                            early_stopping=cfg.get('early_stopping', True),
                            no_repeat_ngram_size=cfg.get('no_repeat_ngram_size', 3),
                            length_penalty=cfg.get('length_penalty', 1.0)
                        )
                        
                        # Decode
                        pred_texts = tokenizer.batch_decode(generated, skip_special_tokens=True)
                        
                        # Prepare labels for decoding
                        labels_decoded = labels.clone()
                        labels_decoded[labels_decoded == -100] = tokenizer.pad_token_id
                        label_texts = tokenizer.batch_decode(labels_decoded, skip_special_tokens=True)
                        
                        predictions.extend([pred.strip() for pred in pred_texts])
                        references.extend([[ref.strip()] for ref in label_texts])
                        
                    except RuntimeError as e:
                        logger.error(f"Error in validation batch: {e}")
                        if "out of memory" in str(e):
                            torch.cuda.empty_cache()
                            continue
                        else:
                            raise e
            
            # Compute metrics
            avg_val_loss = val_loss / len(val_loader)
            
            bleu_metric = evaluate.load("bleu")
            rouge_metric = evaluate.load("rouge")
            
            bleu_score = bleu_metric.compute(predictions=predictions, references=references)
            rouge_score = rouge_metric.compute(predictions=predictions, references=[ref[0] for ref in references])
            
            # Log metrics
            writer.add_scalar('val/loss', avg_val_loss, global_step)
            writer.add_scalar('val/bleu', bleu_score['bleu'], global_step)
            writer.add_scalar('val/rouge1', rouge_score['rouge1'], global_step)
            writer.add_scalar('val/rouge2', rouge_score['rouge2'], global_step)
            writer.add_scalar('val/rougeL', rouge_score['rougeL'], global_step)
            
            logger.info(f"Validation Results:")
            logger.info(f"  Loss: {avg_val_loss:.4f}")
            logger.info(f"  BLEU: {bleu_score['bleu']:.4f}")
            logger.info(f"  ROUGE-1: {rouge_score['rouge1']:.4f}")
            logger.info(f"  ROUGE-2: {rouge_score['rouge2']:.4f}")
            logger.info(f"  ROUGE-L: {rouge_score['rougeL']:.4f}")
            
            # Save best model based on BLEU
            if bleu_score['bleu'] > best_bleu:
                best_bleu = bleu_score['bleu']
                best_loss = avg_val_loss
                
                checkpoint_path = f"{cfg['out_dir']}/best_model.pt"
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                    'bleu': best_bleu,
                    'loss': best_loss,
                    'config': cfg,
                }, checkpoint_path)
                
                logger.info(f"✓ New best model saved! BLEU: {best_bleu:.4f}")
                patience_counter = 0
            else:
                patience_counter += 1
                logger.info(f"No improvement. Patience: {patience_counter}/{cfg.get('early_stopping_patience', 3)}")
                
                # Early stopping
                if patience_counter >= cfg.get('early_stopping_patience', 3):
                    logger.info("Early stopping triggered!")
                    break
        
        # Save periodic checkpoint
        if (epoch + 1) % cfg.get('save_epochs', 2) == 0:
            checkpoint_path = f"{cfg['out_dir']}/checkpoint_epoch_{epoch+1}.pt"
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'loss': avg_train_loss,
                'config': cfg,
            }, checkpoint_path)
            logger.info(f"Checkpoint saved: {checkpoint_path}")
        
        # Clear cache
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    
    # Save final model
    final_path = f"{cfg['out_dir']}/final_model.pt"
    torch.save({
        'model_state_dict': model.state_dict(),
        'config': cfg,
        'best_bleu': best_bleu,
        'best_loss': best_loss,
    }, final_path)
    
    logger.info("=" * 50)
    logger.info("Training completed!")
    logger.info(f"Best BLEU: {best_bleu:.4f}")
    logger.info(f"Models saved to: {cfg['out_dir']}")
    logger.info("=" * 50)
    
    writer.close()

import os
import yaml

def load_config(path):
    with open(path, "r") as f:
        cfg = yaml.safe_load(f)

    # Lấy option đã chọn
    opt_id = cfg["selected_option"]
    opt_type = cfg.get("fusion_type", "")
    opt_cfg = cfg["options"][opt_id]

    # # Gán model/tokenizer từ option
    # cfg["model_name"] = opt_cfg["model_name"]
    # cfg["tokenizer"] = opt_cfg["tokenizer"]

    # Thêm selected_option vào out_dir
    cfg["out_dir"] = os.path.join(cfg["out_dir"], f"opt{opt_id}_{opt_type}")
    os.makedirs(cfg["out_dir"], exist_ok=True)

    return cfg


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_type", choices=["text2text", "image2text", "fusion"], required=True)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    
    # Load config
    # with open(args.config, 'r') as f:
    #     cfg = yaml.safe_load(f)

    cfg = load_config(args.config)
    
    # Convert lr to float if string
    if isinstance(cfg['lr'], str):
        cfg['lr'] = float(cfg['lr'])
    
    # Train based on model type
    if args.model_type == "text2text":
        train_text2text(cfg)
    elif args.model_type == "image2text":
        train_image2text(cfg)
    else:
        train_fusion(cfg)