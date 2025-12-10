# train.py (Refactored)
import argparse
import os
import torch
import numpy as np
import yaml
import json
import logging
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from transformers import AutoTokenizer, get_scheduler
from datasets import load_dataset, Dataset
import evaluate
from tqdm.auto import tqdm

# Import các lớp model và dataset từ các file khác
from models.text2text import Text2TextModel
from models.image2text import Image2TextModel
from models.image_text_fusion import ImageTextFusionModel
from data.prepare_text2text import FindingsImpressionDataset
from data.prepare_image2text import ImageReportDataset
from data.prepare_fusion import FusionDataset

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# --- 1. HÀM HELPER VÀ FACTORY ---

def setup_components(cfg, model_type, device):
    """Khởi tạo và trả về model, tokenizer, và datasets dựa trên model_type."""
    opt = cfg["options"][cfg["selected_option"]]
    
    if model_type == "text2text":
        is_causal = opt.get("type", "seq2seq") == "causal"
        model_wrapper = Text2TextModel(
            model_name=opt['model_name'], 
            model_type=opt.get('type', 'seq2seq')
        )
        model = model_wrapper.model.to(device)
        tokenizer = model_wrapper.tokenizer
        train_ds = FindingsImpressionDataset(
            cfg['train_json'], tokenizer_name=opt['tokenizer'], 
            max_input=cfg['max_input'], max_target=cfg['max_target'], causal=is_causal
        )
        val_ds = FindingsImpressionDataset(
            cfg['test_json'], tokenizer_name=opt['tokenizer'], 
            max_input=cfg['max_input'], max_target=cfg['max_target'], causal=is_causal
        ) if 'test_json' in cfg else None

    elif model_type == "image2text":
        model = Image2TextModel(
            vision_name=opt['vision'], decoder_name=opt['decoder'],
            decoder_type=opt.get('type', 'seq2seq'), trust_remote_code=True
        ).to(device)
        tokenizer = model.tokenizer
        train_ds = ImageReportDataset(cfg['train_json'], tokenizer_name=opt['decoder_tokenizer'])
        val_ds = ImageReportDataset(cfg['val_json'], tokenizer_name=opt['decoder_tokenizer']) if 'val_json' in cfg else None

    elif model_type == "fusion":
        model = ImageTextFusionModel(
            vision_model_name=opt['vision_model_name'], text_encoder_name=opt['text_encoder_name'],
            decoder_name=opt['decoder_name'], fusion_type=cfg.get("fusion_type", "concat"),
            d_model=cfg.get("d_model", 768), device=device
        ).to(device)
        tokenizer = AutoTokenizer.from_pretrained(opt['decoder_name'], trust_remote_code=True)
        if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token
        train_ds = FusionDataset(cfg['train_json'])
        val_ds = FusionDataset(cfg['val_json']) if 'val_json' in cfg else None
        
    else:
        raise ValueError(f"Model type '{model_type}' không được hỗ trợ.")
        
    return model, tokenizer, train_ds, val_ds

def compute_unified_metrics(predictions, references, tokenizer, metrics_to_compute=('bleu', 'rouge')):
    """Tính toán các metrics (BLEU, ROUGE) một cách linh hoạt."""
    bleu_metric = evaluate.load("bleu")
    rouge_metric = evaluate.load("rouge")
    
    results = {}
    
    pred_texts = [pred.strip() for pred in predictions]
    ref_texts_for_bleu = [[ref.strip()] for ref in references]
    ref_texts_for_rouge = [ref.strip() for ref in references]
    
    if 'bleu' in metrics_to_compute:
        bleu_score = bleu_metric.compute(predictions=pred_texts, references=ref_texts_for_bleu)
        results['bleu'] = bleu_score['bleu']
        results['bleu4'] = bleu_score["precisions"][3] if len(bleu_score["precisions"]) > 3 else 0
        
    if 'rouge' in metrics_to_compute:
        rouge_score = rouge_metric.compute(predictions=pred_texts, references=ref_texts_for_rouge)
        results['rouge1'] = rouge_score['rouge1']
        results['rouge2'] = rouge_score['rouge2']
        results['rougeL'] = rouge_score['rougeL']
        
    return results

# --- 2. CÁC HÀM LÕI CỦA QUÁ TRÌNH ĐÀO TẠO ---

def evaluate(model, val_loader, tokenizer, device, cfg, model_type):
    """Hàm đánh giá model trên tập validation."""
    logger.info("Đang chạy xác thực...")
    model.eval()
    val_loss = 0
    predictions, references = [], []
    
    metrics_to_compute = ('bleu', 'rouge') if model_type != 'image2text' else ('bleu',)

    with torch.no_grad():
        for batch in tqdm(val_loader, desc="Validation"):
            # Chuẩn bị batch và đưa lên device
            for k, v in batch.items():
                batch[k] = v.to(device)
            labels = batch.pop('labels')
            
            # Tính loss
            outputs = model(**batch, labels=labels)
            val_loss += outputs.loss.item()
            
            # Sinh văn bản
            generated_ids = model.generate(**batch,
                max_length=cfg.get('max_length', 256), num_beams=cfg.get('num_beams', 4),
                early_stopping=cfg.get('early_stopping', True),
                no_repeat_ngram_size=cfg.get('no_repeat_ngram_size', 3)
            )
            
            # Giải mã
            pred_texts = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
            labels[labels == -100] = tokenizer.pad_token_id
            label_texts = tokenizer.batch_decode(labels, skip_special_tokens=True)
            
            predictions.extend(pred_texts)
            references.extend(label_texts)

    avg_val_loss = val_loss / len(val_loader)
    metrics = compute_unified_metrics(predictions, references, tokenizer, metrics_to_compute)
    metrics['loss'] = avg_val_loss
    
    return metrics

def run_training(cfg, model_type):
    """Hàm đào tạo chính, dùng chung cho tất cả các loại model."""
    # 1. Thiết lập cơ bản
    opt = cfg["options"][cfg["selected_option"]]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(cfg['out_dir'], exist_ok=True)
    writer = SummaryWriter(log_dir=os.path.join(cfg['out_dir'], 'logs'))
    with open(os.path.join(cfg['out_dir'], 'config.json'), 'w') as f:
        json.dump(cfg, f, indent=2)
        
    logger.info(f"Sử dụng thiết bị: {device}")
    logger.info(f"Model được chọn: {opt['description']}")

    # 2. Lấy model, tokenizer, datasets
    model, tokenizer, train_ds, val_ds = setup_components(cfg, model_type, device)
    
    # 3. DataLoaders
    train_loader = DataLoader(train_ds, batch_size=cfg['batch_size'], shuffle=True, 
                              num_workers=cfg.get('dataloader_num_workers', 2), pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=cfg.get('eval_batch_size', cfg['batch_size']), 
                            num_workers=cfg.get('dataloader_num_workers', 2), pin_memory=True) if val_ds else None

    # 4. Optimizer và Scheduler
    no_decay = ["bias", "LayerNorm.weight"]
    optimizer_params = [
        {'params': [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)], 'weight_decay': cfg.get('weight_decay', 0.01)},
        {'params': [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)], 'weight_decay': 0.0},
    ]
    optimizer = torch.optim.AdamW(optimizer_params, lr=cfg['lr'])
    num_training_steps = len(train_loader) * cfg['epochs']
    scheduler = get_scheduler("linear", optimizer=optimizer, num_warmup_steps=cfg.get('warmup_steps', 500), num_training_steps=num_training_steps)

    # 5. Vòng lặp đào tạo
    global_step = 0
    best_metric_val = 0
    patience_counter = 0
    grad_accum_steps = cfg.get('gradient_accumulation_steps', 1)

    logger.info("=" * 50)
    logger.info("Bắt đầu đào tạo...")
    
    for epoch in range(cfg['epochs']):
        model.train()
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{cfg['epochs']}")
        
        for batch_idx, batch in enumerate(pbar):
            # Forward pass
            for k, v in batch.items():
                batch[k] = v.to(device)
            
            outputs = model(**batch)
            loss = outputs.loss / grad_accum_steps
            
            # Backward pass
            loss.backward()
            
            # Optimizer step
            if (batch_idx + 1) % grad_accum_steps == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=cfg.get('max_grad_norm', 1.0))
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

                if global_step % cfg.get('logging_steps', 50) == 0:
                    writer.add_scalar('train/loss', loss.item() * grad_accum_steps, global_step)
                    writer.add_scalar('train/lr', scheduler.get_last_lr()[0], global_step)

                pbar.set_postfix({'loss': f"{loss.item() * grad_accum_steps:.4f}"})

        # 6. Đánh giá cuối mỗi epoch
        if val_loader:
            metrics = evaluate(model, val_loader, tokenizer, device, cfg, model_type)
            
            logger.info(f"Epoch {epoch+1} - Validation Results: " + ", ".join([f"{k}: {v:.4f}" for k, v in metrics.items()]))
            for k, v in metrics.items():
                writer.add_scalar(f'val/{k}', v, global_step)

            # 7. Checkpointing và Dừng sớm
            metric_for_best = metrics[cfg.get('metric_for_best_model', 'bleu')]
            if metric_for_best > best_metric_val:
                best_metric_val = metric_for_best
                torch.save(model.state_dict(), os.path.join(cfg['out_dir'], 'best_model.pt'))
                logger.info(f"✓ Mô hình tốt nhất mới đã được lưu! {cfg.get('metric_for_best_model', 'bleu').capitalize()}: {best_metric_val:.4f}")
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= cfg.get('early_stopping_patience', 3):
                    logger.info("Kích hoạt dừng sớm!")
                    break # Dừng vòng lặp epoch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # 8. Kết thúc
    torch.save(model.state_dict(), os.path.join(cfg['out_dir'], 'final_model.pt'))
    writer.close()
    logger.info("=" * 50)
    logger.info("Đào tạo hoàn tất!")
    logger.info(f"Metric tốt nhất ({cfg.get('metric_for_best_model', 'bleu')}): {best_metric_val:.4f}")
    logger.info(f"Các mô hình đã được lưu vào: {cfg['out_dir']}")


def load_config(path):
    with open(path, "r") as f:
        cfg = yaml.safe_load(f)
    opt_id = cfg["selected_option"]
    cfg["out_dir"] = os.path.join(cfg["out_dir"], f"opt{opt_id}")
    if isinstance(cfg.get('lr'), str):
        cfg['lr'] = float(cfg['lr'])
    return cfg

# --- 3. ĐIỂM BẮT ĐẦU CHẠY SCRIPT ---

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_type", choices=["text2text", "image2text", "fusion"], required=True)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    
    config = load_config(args.config)
    
    run_training(config, args.model_type)