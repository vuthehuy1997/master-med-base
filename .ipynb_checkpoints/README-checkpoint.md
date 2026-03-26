mimic-impr-gen/
├─ README.md
├─ requirements.txt
├─ config/
│  ├─ text2text.yaml
│  ├─ image2text.yaml
│  └─ image_text_fusion.yaml
├─ data/
│  ├─ convert_hf_parquet_to_jsonl.py
│  ├─ prepare_text2text.py
│  ├─ prepare_image2text.py
│  └─ prepare_fusion.py
├─ models/
│  ├─ __init__.py
│  ├─ text2text.py            # T5 wrapper
│  ├─ image2text.py           # VisionEncoderDecoderModel wrapper
│  └─ image_text_fusion.py    # Fusion model (ViT + BERT -> BART)
├─ train.py
├─ eval.py
├─ inference.py
├─ app.py
└─ scripts/
   └─ run_example.sh


# MIMIC-CXR Impression Generation

Repo để thực nghiệm các baseline và fusion models cho task **Image + Findings → Impression** sử dụng dữ liệu MIMIC-CXR.  

---

## Nội dung

- `data/`: scripts để convert & chuẩn bị dữ liệu cho các chế độ text2text, image2text, fusion.  
- `models/`: các kiến trúc cho 3 loại mô hình.  
- `train.py`: script huấn luyện cho từng loại model.  
- `eval.py`: đánh giá trên tập test (BLEU, ROUGE, METEOR + metric y khoa nếu có).  
- `inference.py`: chạy thử 1 mẫu input (image / findings / hoặc cả hai) để sinh output.  
- `app.py`: FastAPI server để thử model từ REST API.

---

# 🚀 Setup môi trường & dataset

## 1. Cài dependencies

   ```bash
   git clone <repo-url>
   cd mimic-impr-gen
   python3 -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```

## 2. Chuẩn bị dataset

Download dataset từ huggingface nếu chưa có:
```
    hf download itsanmolgupta/mimic-cxr-dataset \
  --repo-type dataset \
  --local-dir ~/ai-data/yuu/datasets/mimic-cxr/hf_download
```

Đọc thử
```
    from datasets import load_dataset
    
    ds = load_dataset(
      "parquet",
      data_files="/data/yuu/ai-data/yuu/datasets/mimic-cxr/hf_download/data/*.parquet",
      split="train"
    )
```

Sau đó chạy script chuyển đổi dữ liệu:
```
    python data/convert_hf_parquet_to_jsonl.py
```
Script sẽ tạo thư mục datasets/converted/ chứa các file train.jsonl, dev.jsonl, test.jsonl (bạn có thể chỉnh tỉ lệ split trong script nếu cần).

Nếu dataset lớn, bạn nên save ảnh ra file (ví dụ datasets/converted/images/) thay vì base64 để tăng tốc IO.

Sau khi có JSONL, chạy các script chuẩn bị data cho từng loại model:

data/prepare_text2text.py → dữ liệu dùng cho text2text

data/prepare_image2text.py → dữ liệu dùng cho image2text

data/prepare_fusion.py → dữ liệu dùng cho fusion model

# Cấu hình các model

Có các file config trong config/:
```
    text2text.yaml

    image2text.yaml

    image_text_fusion.yaml
```

Ví dụ nội dung của một config (image_text_fusion.yaml):
```
vision: "vit_base_patch16_224"
decoder: "facebook/bart-base"
train_json: "datasets/converted/train.jsonl"
test_json: "datasets/converted/test.jsonl"
batch_size: 4
lr: 5e-5
epochs: 3
fusion_type: "concat"  # options: concat, dot, cross_attn
out_dir: "checkpoints/fusion"
```
Bạn chỉnh các thông số cho phù hợp: batch size theo GPU, số epoch, learning rate, etc.
🎯 Train các model

Chạy train.py với --model_type và config tương ứng:

# Text→Text
```
CUDA_VISIBLE_DEVICES=1 python train.py --model_type text2text --config config/text2text.yaml
```

# Image→Text
```
CUDA_VISIBLE_DEVICES=1 python train.py --model_type image2text --config config/image2text.yaml
```

# Fusion (Image + Text → Text)
```
CUDA_VISIBLE_DEVICES=1 python train.py --model_type fusion --config config/image_text_fusion.yaml
```

Sau khi train, model được lưu vào out_dir như trong config.
⚙️ Evaluate

Sử dụng eval.py để đánh giá trên tập test.jsonl với các metric:

    BLEU

    ROUGE

    METEOR

Ví dụ:
```
CUDA_VISIBLE_DEVICES=1 python eval.py --model_type text2text --config config/text2text.yaml
CUDA_VISIBLE_DEVICES=1 python eval.py --model_type image2text --config config/image2text.yaml
CUDA_VISIBLE_DEVICES=1 python eval.py --model_type fusion --config config/image_text_fusion.yaml
CUDA_VISIBLE_DEVICES=1 python eval.py --model_type fusion --config config/image_text_fusion.yaml --split val
```

Bạn có thể mở rộng thêm metric thực thụ cho y khoa: ví dụ label extraction (CheXpert), RadGraph, hoặc đánh giá từ bác sĩ.
🔍 Inference

Dùng inference.py để sinh output với mẫu input:

# Chỉ text input (findings)
```
python inference.py --mode text --model_dir checkpoints/text2text --findings "Findings: ..."
```

# Chỉ ảnh input
```
python inference.py --mode image --model_dir checkpoints/image2text --image path/to/image.jpg
```

# Fusion input (ảnh + findings) — nếu script hỗ trợ
```
python inference.py --mode fusion --model_dir checkpoints/fusion --image path/to/image.jpg --findings "Findings: ..."
```

📡 API thử nghiệm

Có app.py dùng FastAPI để chạy server nhỏ phục vụ inference:
```
uvicorn app:app --host 0.0.0.0 --port 8000
```
Endpoints:
```
    POST /predict/text — input: findings text; trả về impression

    POST /predict/image — upload ảnh; trả về impression

    (Optional) POST /predict/fusion — nếu có hỗ trợ ảnh + text
```
💡 Gợi ý mở rộng & chú ý

    Thử các loại fusion khác nhau (concat, dot, cross_attn) trong config để xem ảnh + findings fusion kiểu nào hiệu quả nhất.

    Kiểm tra chất lượng thực tế (factual) chứ không chỉ BLEU/ROUGE: dùng CheXpert labeler, RadGraph để so sánh impression do model sinh ra vs gold.

    Phân tích lỗi: khi input findings thiếu, khi ảnh mờ, vv.

    Nếu resource hạn chế, giảm model size hoặc dùng fine-tune adapter / LoRA.

📜 Citation & Dataset License

    Dùng MIMIC-CXR dataset: nhớ tuân thủ các điều khoản từ PhysioNet, đăng ký bản quyền truy cập, bảo mật dữ liệu bệnh nhân.
    PhysioNet

    Nếu dùng MIMIC-CXR-JPG hoặc dataset biến thể: kiểm tra license chính xác.
    PhysioNet






# fusion


fusion 1 attentsion
Loss: 1.4663
INFO:__main__:  BLEU: 0.0973
INFO:__main__:  ROUGE-1: 0.3939
INFO:__main__:  ROUGE-2: 0.2460
INFO:__main__:  ROUGE-L: 0.3605
INFO:__main__:No improvement. Pati

fusion 1 dot
Loss: 1.5074
INFO:__main__:  BLEU: 0.1069
INFO:__main__:  ROUGE-1: 0.3969
INFO:__main__:  ROUGE-2: 0.2441
INFO:__main__:  ROUGE-L: 0.3623

fusion 1 concat
Loss: 1.3915
INFO:__main__:  BLEU: 0.1392
INFO:__main__:  ROUGE-1: 0.4392
INFO:__main__:  ROUGE-2: 0.2905
INFO:__main__:  ROUGE-L: 0.4039


INFO:__main__:  Loss: 13.1398
INFO:__main__:  BLEU: 0.0000
INFO:__main__:  ROUGE-1: 0.0048
INFO:__main__:  ROUGE-2: 0.0000
INFO:__main__:  ROUGE-L: 0.0046
INFO:__main__:No improvement. Patience: 3/3
INFO:__main__:Early stopping triggered!
INFO:__main__:==================================================
INFO:__main__:Training completed!
INFO:__main__:Best BLEU: 0.0000
INFO:__main__:Models saved to: save/fusion/opt4_attention

Validation Results:
INFO:__main__:  Loss: 1.4519
INFO:__main__:  BLEU: 0.0956
INFO:__main__:  ROUGE-1: 0.4000
INFO:__main__:  ROUGE-2: 0.2584
INFO:__main__:  ROUGE-L: 0.3732
INFO:__main__:No improvement. Patience: 3/3
INFO:__main__:Early stopping triggered!
INFO:__main__:==================================================
INFO:__main__:Training completed!
INFO:__main__:Best BLEU: 0.1005
INFO:__main__:Models saved to: save/fusion/opt4_concat

Validation Results:
INFO:__main__:  Loss: 1.4297
INFO:__main__:  BLEU: 0.1280
INFO:__main__:  ROUGE-1: 0.4148
INFO:__main__:  ROUGE-2: 0.2780
INFO:__main__:  ROUGE-L: 0.3866
INFO:__main__:No improvement. Patience: 1/3
INFO:__main__:Checkpoint saved: save/fusion/opt4_dot/checkpoint_epoch_10.pt
INFO:__main__:==================================================
INFO:__main__:Training completed!
INFO:__main__:Best BLEU: 0.1356
INFO:__main__:Models saved to: save/fusion/opt4_dot

INFO:__main__:Validation Results:
INFO:__main__:  Loss: 1.3870
INFO:__main__:  BLEU: 0.1310
INFO:__main__:  ROUGE-1: 0.4333
INFO:__main__:  ROUGE-2: 0.2849
INFO:__main__:  ROUGE-L: 0.4029
INFO:__main__:✓ New best model saved! BLEU: 0.1310
INFO:__main__:Checkpoint saved: save/fusion/opt4_attention/checkpoint_epoch_10.pt
INFO:__main__:==================================================
INFO:__main__:Training completed!
INFO:__main__:Best BLEU: 0.1310
INFO:__main__:Models saved to: save/fusion/opt4_attention

# image2text

__:  Loss: 1.6659
INFO:__main__:  BLEU: 0.0252
INFO:__main__:  BLEU-4: 0.0404
INFO:__main__:  ROUGE-1: 0.1926
INFO:__main__:  ROUGE-2: 0.1055
INFO:__main__:  ROUGE-L: 0.1847
INFO:__main__:✓ New best model saved! BLEU: 0.0252
INFO:__main__:Checkpoint saved: save/image2text/opt1_/checkpoint_epoch_10.pt

INFO:__main__:  Loss: 1.5184
INFO:__main__:  BLEU: 0.0154
INFO:__main__:  BLEU-4: 0.0498
INFO:__main__:  ROUGE-1: 0.1770
INFO:__main__:  ROUGE-2: 0.1012
INFO:__main__:  ROUGE-L: 0.1709
INFO:__main__:No improvement. Patience: 1/3
INFO:__main__:Checkpoint saved: save/image2text/opt2_/checkpoint_epoch_10.pt

INFO:__main__:  Loss: 1.7721
INFO:__main__:  BLEU: 0.0162
INFO:__main__:  BLEU-4: 0.0388
INFO:__main__:  ROUGE-1: 0.1670
INFO:__main__:  ROUGE-2: 0.0927
INFO:__main__:  ROUGE-L: 0.1617
INFO:__main__:✓ New best model saved! BLEU: 0.0162
INFO:__main__:Checkpoint saved: save/image2text/opt4_/checkpoint_epoch_10.pt

# text2text
INFO:__main__:  Loss: 1.1026
INFO:__main__:  BLEU: 0.2110
INFO:__main__:  BLEU-4: 0.1709
INFO:__main__:  ROUGE-1: 0.4619
INFO:__main__:  ROUGE-2: 0.3236
INFO:__main__:  ROUGE-L: 0.4278
INFO:__main__:✓ New best model saved! BLEU: 0.2110
INFO:__main__:Checkpoint saved: save/text2text/opt3_/