# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

MIMIC-CXR Impression Generation - A medical report generation project that trains and evaluates deep learning models to generate radiology impressions from:
- Text findings only (Findings → Impression)
- Chest X-ray images only (Image → Impression)
- Both image and findings (Fusion model: Image + Findings → Impression)

Uses the MIMIC-CXR dataset from HuggingFace (`itsanmolgupta/mimic-cxr-dataset`).

## Commands

### Environment Setup
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### Data Preparation
```bash
# Download dataset from HuggingFace
hf download itsanmolgupta/mimic-cxr-dataset \
  --repo-type dataset \
  --local-dir <path>

# Convert from Parquet to JSONL
python data/convert_hf_parquet_to_jsonl.py

# Prepare data for specific model types
python data/prepare_text2text.py  # Text findings → Impression
python data/prepare_image2text.py  # Image → Impression
python data/prepare_fusion.py  # Image + Findings → Impression
```

### Training Models
```bash
# Text2Text (Findings → Impression)
CUDA_VISIBLE_DEVICES=0 python train.py --model_type text2text --config config/text2text.yaml

# Image2Text (Image → Impression)
CUDA_VISIBLE_DEVICES=0 python train.py --model_type image2text --config config/image2text.yaml

# Fusion (Image + Findings → Impression)
CUDA_VISIBLE_DEVICES=0 python train.py --model_type fusion --config config/image_text_fusion.yaml
```

### Evaluation
```bash
# Evaluate on validation/test set
python eval.py --model_type <text2text|image2text|fusion> --config config/<model>.yaml --split val
```

### Inference
```bash
# Text-only inference
python inference.py --mode text --model_dir <checkpoint_dir> --findings "Findings: ..."

# Image-only inference
python inference.py --mode image --model_dir <checkpoint_dir> --image <image_path>

# Fusion inference
python inference.py --mode fusion --model_dir <checkpoint_dir> --image <image_path> --findings "..."
```

### FastAPI Server
```bash
uvicorn app:app --host 0.0.0.0 --port 8000

# Endpoints:
# POST /predict/text - input: findings text (Form)
# POST /predict/image - input: image file (UploadFile)
```

## Code Architecture

### Core Files
- `train.py` - Main training script with CustomTrainer class, handles all model types
- `eval.py` - Evaluation script with BLEU/ROUGE metrics computation
- `inference.py` - CLI inference interface for all model types
- `app.py` - FastAPI server for production inference

### Models (`models/`)
- `text2text.py` - Text2TextModel wrapper for BART/T5/BioGPT (seq2seq or causal)
- `image2text.py` - Image2TextModel with vision encoder (BiomedCLIP/CLIP/ViT) + text decoder
- `image_text_fusion.py` - ImageTextFusionModel with 3 fusion modes:
  - `concat`: Concatenate image + text features
  - `dot`: Dot product fusion with gating mechanism
  - `attention`: Cross-attention fusion (typically best performance)

### Data Preparation (`data/`)
- `prepare_text2text.py` - FindingsImpressionDataset for text→text
- `prepare_image2text.py` - ImageReportDataset for image→text
- `prepare_fusion.py` - FusionDataset for image+text→text

### Configuration (`config/`)
- `text2text.yaml` - 3 model options (BioBART, BioGPT, SciFive)
- `image2text.yaml` - 4 model options (BiomedCLIP, CLIP variants)
- `image_text_fusion.yaml` - 4 model options with different vision/text encoders

## Key Patterns

### Model Loading
Models are loaded from config with option selection:
```python
cfg, opt_cfg = load_config(args.config)
opt_id = cfg.get("selected_option", 1)
opt_cfg = cfg["options"][opt_id]
```

### Generation Parameters (in eval.py)
```python
gen_kwargs = {
    'max_length': cfg.get('max_length', 256),
    'num_beams': cfg.get('num_beams', 4),
    'early_stopping': cfg.get('early_stopping', True),
    'no_repeat_ngram_size': cfg.get('no_repeat_ngram_size', 3),
    'length_penalty': cfg.get('length_penalty', 1.0),
}
```

### Expected Performance (MIMIC-CXR)
| Model Type | BLEU-4 | ROUGE-L |
|------------|--------|---------|
| text2text | ~0.15-0.20 | ~0.40-0.45 |
| image2text | ~0.02-0.05 | ~0.15-0.20 |
| fusion | ~0.10-0.15 | ~0.35-0.40 |

### Troubleshooting
- **OOM errors**: Reduce batch_size, increase gradient_accumulation_steps
- **BiomedCLIP loading error**: Ensure `open-clip-torch` is installed
- **Slow training**: Enable fp16, increase dataloader_num_workers
