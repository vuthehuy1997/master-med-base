# data/prepare_image2text.py
import json
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image
import io, base64
from transformers import ViTFeatureExtractor, AutoTokenizer

class ImageReportDataset(Dataset):
    def __init__(self, jsonl_path, tokenizer_name="facebook/bart-base", img_size=224, max_target=128):
        self.examples = []
        self.transform = transforms.Compose([
            transforms.Resize((img_size,img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.5,)*3,std=(0.5,)*3)
        ])
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        with open(jsonl_path) as f:
            for line in f:
                ex = json.loads(line)
                if ex.get("image_b64") and ex.get("impression"):
                    self.examples.append(ex)
    def __len__(self): return len(self.examples)
    def __getitem__(self, idx):
        ex = self.examples[idx]
        img_b64 = ex["image_b64"]
        img = Image.open(io.BytesIO(base64.b64decode(img_b64))).convert("RGB")
        pixel_values = self.transform(img)
        labels = self.tokenizer(
            ex["impression"],
            truncation=True,
            padding="max_length",
            max_length=128,
            return_tensors="pt"
        )["input_ids"][0]   # giữ shape (max_len,) thay vì squeeze toàn bộ dim
        
        labels[labels == self.tokenizer.pad_token_id] = -100
        return {"pixel_values": pixel_values, "labels": labels}
        # return {"images": pixel_values, "labels": labels}

