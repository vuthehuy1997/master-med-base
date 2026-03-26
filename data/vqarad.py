import json
from pathlib import Path

DATA_ROOT = Path("vqarad")
IMG_ROOT = DATA_ROOT/"images"
QA_JSON = DATA_ROOT/"vqarad.jsonl"  # giả sử dataset QA file

OUT_DIR = Path("datasets/vqarad")
IMG_OUT = OUT_DIR/"images"

OUT_DIR.mkdir(parents=True, exist_ok=True)
IMG_OUT.mkdir(parents=True, exist_ok=True)

records = []
with open(QA_JSON, "r") as f:
    for line in f:
        qa = json.loads(line)
        img_id = qa["image_id"]
        src = IMG_ROOT/f"{img_id}.jpg"
        if not src.exists():
            continue
        dst = IMG_OUT/f"{img_id}.jpg"
        if not dst.exists():
            with open(src, "rb") as rf, open(dst, "wb") as wf:
                wf.write(rf.read())
        records.append({
            "id": f"{img_id}_{qa['question'][:32]}",
            "image": {"type": "path", "value": str(dst)},
            "question": qa["question"],
            "answer": qa["answer"]
        })

# split train & test (assume existing split in file?)
train = [r for r in records if "train" in r["id"]]
test  = [r for r in records if "test" in r["id"]]
# fallback: random split
if not train:
    import random
    random.shuffle(records)
    split = int(len(records)*0.8)
    train, test = records[:split], records[split:]

for name, data in [("train", train), ("test", test)]:
    with open(OUT_DIR/f"{name}.jsonl", "w") as f:
        for rec in data:
            f.write(json.dumps(rec, ensure_ascii=False)+"\n")

print("Converted VQA-RAD", len(records))
