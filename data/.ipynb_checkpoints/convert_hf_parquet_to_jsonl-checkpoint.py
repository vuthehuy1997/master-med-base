# data/convert_hf_parquet_to_jsonl.py
import os, json
from datasets import load_dataset
from base64 import b64encode
from pathlib import Path

PARQUET_GLOB = "/data/yuu/ai-data/yuu/datasets/mimic-cxr/hf_download/data/*.parquet"
OUT_DIR = "datasets/converted"
os.makedirs(OUT_DIR, exist_ok=True)

ds = load_dataset("parquet", data_files=PARQUET_GLOB, split="train")
print("rows", ds.num_rows)

def save_jsonl(split_name, examples):
    outp = Path(OUT_DIR)/f"{split_name}.jsonl"
    with open(outp, "w") as f:
        for ex in examples:
            # image in dataset is binary bytes — we turn to base64 or save as file
            img_bytes = ex.get("image")
            # If you prefer save images to disk:
            # with open(f"{OUT_DIR}/images/{ex['study_id']}.jpg","wb") as imf: imf.write(img_bytes)
            # here we base64 encode to keep single jsonl
            img_b64 = b64encode(img_bytes).decode("ascii") if img_bytes else None
            rec = {
                "id": ex.get("dicom_id") or ex.get("study_id") or ex.get("id"),
                "findings": ex.get("findings"),
                "impression": ex.get("impression"),
                "image_b64": img_b64
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

# naive split
n = ds.num_rows
train_n = int(n*0.9)
dev_n = int(n*0.95)
examples = [x for x in ds]
save_jsonl("train", examples[:train_n])
save_jsonl("dev", examples[train_n:dev_n])
save_jsonl("test", examples[dev_n:])
print("saved jsonl in", OUT_DIR)
