# train.py
import argparse, os, torch
from torch.utils.data import DataLoader
from datasets import load_dataset
from models.text2text import Text2TextModel
from models.image2text import Image2TextModel
from models.image_text_fusion import ImageTextFusionModel
from data.prepare_text2text import FindingsImpressionDataset
from data.prepare_image2text import ImageReportDataset
from data.prepare_fusion import FusionDataset
from transformers import get_scheduler
from tqdm.auto import tqdm

def train_text2text(cfg):
    ds = FindingsImpressionDataset(cfg['train_json'], tokenizer_name=cfg['tokenizer'], max_input=cfg['max_input'], max_target=cfg['max_target'])
    loader = DataLoader(ds, batch_size=cfg['batch_size'], shuffle=True)
    model = Text2TextModel(model_name=cfg['model_name']).model
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['lr'])
    num_steps = cfg['epochs']*len(loader)
    scheduler = get_scheduler("linear", optimizer=optimizer, num_warmup_steps=0, num_training_steps=num_steps)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.train()
    for epoch in range(cfg['epochs']):
        pbar = tqdm(loader)
        for batch in pbar:
            out = model(input_ids=batch['input_ids'].to(device), attention_mask=batch['attention_mask'].to(device), labels=batch['labels'].to(device))
            loss = out.loss
            loss.backward()
            optimizer.step(); scheduler.step(); optimizer.zero_grad()
            pbar.set_description(f"loss {loss.item():.4f}")
    os.makedirs(cfg['out_dir'], exist_ok=True)
    model.save_pretrained(cfg['out_dir'])
    print("Saved to", cfg['out_dir'])

def train_image2text(cfg):
    ds = ImageReportDataset(cfg['train_json'], tokenizer_name=cfg['decoder_tokenizer'])
    loader = DataLoader(ds, batch_size=cfg['batch_size'], shuffle=True)
    model_wrapper = Image2TextModel(vision_model=cfg['vision'], text_model=cfg['decoder'])
    model = model_wrapper.model  # VisionEncoderDecoderModel
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['lr'])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device); model.train()
    for epoch in range(cfg['epochs']):
        pbar = tqdm(loader)
        for batch in pbar:
            pixel = batch['pixel_values'].to(device)
            labels = batch['labels'].to(device)
            out = model(pixel_values=pixel, labels=labels)
            loss = out.loss
            loss.backward(); optimizer.step(); optimizer.zero_grad()
            pbar.set_description(f"loss {loss.item():.4f}")
    model.save_pretrained(cfg['out_dir']); print("Saved to", cfg['out_dir'])

def train_fusion(cfg):
    ds = FusionDataset(cfg['train_json'])
    loader = DataLoader(ds, batch_size=cfg['batch_size'], shuffle=True)
    model = ImageTextFusionModel(
        timm_name=cfg.get("timm_name","vit_base_patch16_224"),
        text_encoder_name=cfg.get("text_encoder_name","bert-base-uncased"),
        decoder_name=cfg.get("decoder_name","facebook/bart-base"),
        fusion_type=cfg.get("fusion_type","concat"),
        d_model=cfg.get("d_model",768),
        device=("cuda" if torch.cuda.is_available() else "cpu")
    ).to(("cuda" if torch.cuda.is_available() else "cpu"))
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['lr'])
    device = model.device
    model.train()
    for epoch in range(cfg['epochs']):
        pbar = tqdm(loader)
        for batch in pbar:
            pixel = batch['pixel_values'].to(device)
            input_ids = batch['input_ids'].to(device)
            attn = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            out = model(pixel_values=pixel, input_ids=input_ids, attention_mask=attn, labels=labels)
            loss = out.loss
            loss.backward(); optimizer.step(); optimizer.zero_grad()
            pbar.set_description(f"loss {loss.item():.4f}")
    # save (we save state_dict)
    torch.save(model.state_dict(), cfg['out_dir'] + "/fusion.pt")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_type", choices=["text2text","image2text","fusion"], required=True)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    import yaml
    cfg = yaml.safe_load(open(args.config))
    lr = cfg['lr']
    if isinstance(lr, str):
        cfg['lr'] = float(lr)
    if args.model_type=="text2text":
        train_text2text(cfg)
    elif args.model_type=="image2text":
        train_image2text(cfg)
    else:
        train_fusion(cfg)
