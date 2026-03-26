# train_finetune_mllm.py
import argparse, yaml, os, torch
from torch.utils.data import DataLoader
from transformers import get_scheduler
from peft import get_peft_model, LoraConfig, TaskType

from data.prepare_fusion import FusionDataset

from models.med_flamingo import load_medflamingo_from_repo, MedFlamingoPEFTWrapper
from models.llava_med import load_llava_med, LLaVAMedPEFT
from models.mumc_adapter import MUMCFusionModel

def train_medflamingo(cfg):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base = load_medflamingo_from_repo(cfg['base_model'], device=str(device))
    wrapper = MedFlamingoPEFTWrapper(base, lora_r=cfg.get('lora_r',8), lora_alpha=cfg.get('lora_alpha',16), target_modules=cfg.get('target_modules'))
    model = wrapper.model
    # dataset
    ds = FusionDataset(cfg['train_json'], text_tokenizer_name=cfg.get('text_encoder_name'), decoder_tokenizer_name=cfg.get('decoder_name'))
    loader = DataLoader(ds, batch_size=cfg['batch_size'], shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg.get('lr',1e-4)))
    num_steps = cfg['epochs'] * len(loader)
    scheduler = get_scheduler("linear", optimizer=optimizer, num_warmup_steps=cfg.get('warmup',0), num_training_steps=num_steps)
    model.train()
    for epoch in range(cfg['epochs']):
        for batch in loader:
            # adjust feed according to medflamingo's forward signature
            pixel = batch['pixel_values'].to(device)
            input_ids = batch['input_ids'].to(device)
            attn = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            outputs = model(pixel_values=pixel, input_ids=input_ids, attention_mask=attn, labels=labels)
            loss = outputs.loss
            loss.backward()
            optimizer.step(); scheduler.step(); optimizer.zero_grad()
    os.makedirs(cfg['out_dir'], exist_ok=True)
    wrapper.save_pretrained(cfg['out_dir'])
    print("Saved med-flamingo PEFT weights to", cfg['out_dir'])

def train_llava_med(cfg):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base = load_llava_med(cfg['base_model'], device=str(device))
    wrapper = LLaVAMedPEFT(base, lora_r=cfg.get('lora_r',8), target_modules=cfg.get('target_modules'))
    model = wrapper.model
    ds = FusionDataset(cfg['train_json'], text_tokenizer_name=cfg.get('text_encoder_name'), decoder_tokenizer_name=cfg.get('decoder_name'))
    loader = DataLoader(ds, batch_size=cfg['batch_size'], shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg.get('lr',1e-4)))
    # training loop (similar)
    model.train()
    for epoch in range(cfg['epochs']):
        for batch in loader:
            pixel = batch['pixel_values'].to(device)
            input_ids = batch['input_ids'].to(device)
            attn = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            out = model(pixel_values=pixel, input_ids=input_ids, attention_mask=attn, labels=labels)
            loss = out.loss
            loss.backward(); optimizer.step(); optimizer.zero_grad()
    wrapper.model.save_pretrained(cfg['out_dir'])
    print("Saved LLaVA-Med PEFT weights to", cfg['out_dir'])

def train_mumc_adapter(cfg):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MUMCFusionModel(image_encoder_name=cfg.get('timm_name','resnet50'), text_encoder_name=cfg.get('text_encoder_name','bert-base-uncased'), decoder_name=cfg.get('decoder_name','facebook/bart-base'), d_model=cfg.get('d_model',768), device=str(device))
    ds = FusionDataset(cfg['train_json'], text_tokenizer_name=cfg.get('text_encoder_name'), decoder_tokenizer_name=cfg.get('decoder_name'))
    loader = DataLoader(ds, batch_size=cfg['batch_size'], shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg.get('lr',1e-4)))
    model.train()
    for epoch in range(cfg['epochs']):
        for batch in loader:
            pixel = batch['pixel_values'].to(device)
            input_ids = batch['input_ids'].to(device)
            attn = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            out = model(pixel, input_ids, attn, labels=labels)
            loss = out.loss
            loss.backward(); optimizer.step(); optimizer.zero_grad()
    torch.save(model.state_dict(), os.path.join(cfg['out_dir'], "mumc_adapter.pt"))
    print("Saved MUMC adapter model to", cfg['out_dir'])

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    cfg = yaml.safe_load(open(args.config))
    model_type = cfg.get("finetune_model")
    if model_type=="medflamingo":
        train_medflamingo(cfg)
    elif model_type=="llava_med":
        train_llava_med(cfg)
    elif model_type=="mumc":
        train_mumc_adapter(cfg)
    else:
        raise ValueError("Unknown finetune model type")
