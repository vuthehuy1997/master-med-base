# data/prepare_fusion.py
import json, io, base64
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image
from transformers import AutoTokenizer

class FusionDataset(Dataset):
    def __init__(self, jsonl_path, text_tokenizer_name="bert-base-uncased", decoder_tokenizer_name="facebook/bart-base", img_size=224, max_text=256, max_tgt=128):
        self.examples=[]
        self.img_transform = transforms.Compose([transforms.Resize((img_size,img_size)), transforms.ToTensor(), transforms.Normalize(mean=(0.5,)*3, std=(0.5,)*3)])
        self.text_tokenizer = AutoTokenizer.from_pretrained(text_tokenizer_name)
        self.dec_tokenizer = AutoTokenizer.from_pretrained(decoder_tokenizer_name)
        with open(jsonl_path) as f:
            for line in f:
                ex = json.loads(line)
                # we require both image + findings + impression
                if ex.get("image_b64") and ex.get("findings") and ex.get("impression"):
                    self.examples.append(ex)
    def __len__(self): return len(self.examples)
    def __getitem__(self, idx):
        ex = self.examples[idx]
        img = Image.open(io.BytesIO(base64.b64decode(ex["image_b64"]))).convert("RGB")
        pv = self.img_transform(img)
        txt = self.text_tokenizer(ex["findings"], truncation=True, padding="max_length", max_length=256, return_tensors="pt")
        tgt = self.dec_tokenizer(ex["impression"], truncation=True, padding="max_length", max_length=128, return_tensors="pt")["input_ids"].squeeze()
        tgt[tgt==self.dec_tokenizer.pad_token_id] = -100
        return {"pixel_values": pv, "input_ids": txt["input_ids"].squeeze(), "attention_mask": txt["attention_mask"].squeeze(), "labels": tgt}
