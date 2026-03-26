import os, json
from pathlib import Path

# path dataset local
IMG_ROOT = Path("iu_xray/images")
REPORT_JSON = Path("iu_xray/reports.json")

OUT_DIR = Path("datasets/iu_xray")
IMG_OUT = OUT_DIR/"images"

OUT_DIR.mkdir(parents=True, exist_ok=True)
IMG_OUT.mkdir(parents=True, exist_ok=True)

# load reports
with open(REPORT_JSON, "r") as f:
    reports = json.load(f)

# assume reports list of {"image_id":..., "findings":..., "impression":...}
records = []
for rec in reports:
    img_id = rec["image_id"]
    img_path = IMG_ROOT/f"{img_id}.jpg"
    if not img_path.exists():
        img_path = IMG_ROOT/f"{img_id}.png"
    # copy image to out
    if img_path.exists():
        dest = IMG_OUT/f"{img_id}{img_path.suffix}"
        if not dest.exists():
            with open(img_path, "rb") as rf, open(dest, "wb") as wf:
                wf.write(rf.read())
        rec_out = {
            "id": img_id,
            "image": {"type": "path", "value": str(dest)},
            "findings": rec.get("findings"),
            "impression": rec.get("impression")
        }
        records.append(rec_out)

# train/dev/test splits
n = len(records)
train_n = int(n*0.8)
dev_n = int(n*0.9)

for name, subset in [("train", records[:train_n]),
                     ("dev", records[train_n:dev_n]),
                     ("test", records[dev_n:])]:
    with open(OUT_DIR/f"{name}.jsonl", "w") as f:
        for rec in subset:
            f.write(json.dumps(rec, ensure_ascii=False)+"\n")

print("Converted IU X-Ray", len(records))
