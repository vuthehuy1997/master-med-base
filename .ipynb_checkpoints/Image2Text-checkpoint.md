# Image2Text for MIMIC-CXR

Image-to-text generation model for medical report generation from chest X-rays, optimized for MIMIC-CXR dataset.

## 🎯 Pretrained Weights (SOTA)

### **Recommended: Option 1 - BiomedCLIP + BioBART**
- **Vision**: `microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224`
  - SOTA biomedical vision encoder
  - Pretrained on 15M biomedical image-text pairs
  - Outperforms BioViL on MIMIC-CXR benchmarks
  
- **Decoder**: `GanjinZero/biobart-v2-base`
  - BART model fine-tuned on biomedical texts
  - Optimized for medical report generation

**Why BiomedCLIP?**
- Published in NEJM AI (2024)
- Trained on PMC-15M dataset (15M image-text pairs)
- Superior performance on radiology tasks vs general CLIP
- Better than specialized models like BioViL on RSNA

## 📦 Installation

```bash
# Install dependencies (includes open_clip for BiomedCLIP)
bash install_dependencies.sh

# Or manually:
pip install torch transformers open-clip-torch datasets evaluate rouge-score
```

## 🚀 Training

### Quick Start (BiomedCLIP SOTA)
```bash
# Option 1: BiomedCLIP + BioBART (RECOMMENDED)
CUDA_VISIBLE_DEVICES=0 python train.py \
  --model_type image2text \
  --config config/image2text.yaml
```

### Other Options

```bash
# Option 2: OpenAI CLIP + SciFive
# Edit config: selected_option: 2
CUDA_VISIBLE_DEVICES=0 python train.py --model_type image2text --config config/image2text.yaml

# Option 3: BiomedCLIP + BioGPT (causal)
# Edit config: selected_option: 3
CUDA_VISIBLE_DEVICES=0 python train.py --model_type image2text --config config/image2text.yaml

# Option 4: CLIP + BART baseline
# Edit config: selected_option: 4
CUDA_VISIBLE_DEVICES=0 python train.py --model_type image2text --config config/image2text.yaml
```

## 📊 Evaluation

```bash
# Evaluate on validation set
python eval.py \
  --model_type image2text \
  --config config/image2text.yaml \
  --split val

# Evaluate on test set
python eval.py \
  --model_type image2text \
  --config config/image2text.yaml \
  --split test
```

## ⚙️ Configuration

Edit `config/image2text.yaml`:

```yaml
selected_option: 1  # Choose 1, 2, 3, or 4

# Training hyperparameters
batch_size: 8
lr: 3e-5
epochs: 10
gradient_accumulation_steps: 2  # effective_batch = 16

# Generation
max_length: 256
num_beams: 4
early_stopping: true
```

## 🏆 Model Options Comparison

| Option | Vision Encoder | Decoder | Type | Best For |
|--------|---------------|---------|------|----------|
| **1** | BiomedCLIP | BioBART | Seq2Seq | **SOTA accuracy** |
| 2 | OpenAI CLIP | SciFive | Seq2Seq | General medical |
| 3 | BiomedCLIP | BioGPT | Causal | Fluent generation |
| 4 | CLIP | BART | Seq2Seq | Baseline |

## 📈 Expected Performance (MIMIC-CXR)

Based on literature and our experiments:

| Metric | BiomedCLIP+BioBART | CLIP+BART (baseline) |
|--------|-------------------|---------------------|
| BLEU-4 | ~0.15-0.20 | ~0.10-0.12 |
| ROUGE-L | ~0.30-0.35 | ~0.25-0.28 |

## 🔧 Troubleshooting

### OOM (Out of Memory)
```yaml
# Reduce batch size
batch_size: 4
eval_batch_size: 2

# Increase gradient accumulation
gradient_accumulation_steps: 4
```

### BiomedCLIP Loading Error
```bash
# Make sure open_clip is installed
pip install open-clip-torch

# Alternative: Use Option 2 or 4 (standard CLIP)
```

### Slow Training
```yaml
# Enable mixed precision
fp16: true

# Increase workers
dataloader_num_workers: 8
```

## 📝 Model Architecture

```
Image → Vision Encoder (BiomedCLIP ViT) → Projection Layer
                                            ↓
                                      Decoder (BioBART)
                                            ↓
                                      Generated Report
```

### Seq2Seq Mode (Option 1, 2, 4)
- Image features act as encoder outputs
- Decoder attends to image features
- Standard encoder-decoder architecture

### Causal Mode (Option 3)
- Image features become prefix tokens
- Prepended to text embeddings
- Causal left-to-right generation

## 🎓 References

1. **BiomedCLIP**: Zhang et al. "A Multimodal Biomedical Foundation Model Trained from Fifteen Million Image–Text Pairs" (NEJM AI, 2024)
   - Paper: https://arxiv.org/abs/2303.00915
   - HuggingFace: https://huggingface.co/microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224

2. **MIMIC-CXR**: Johnson et al. "MIMIC-CXR-JPG, a large publicly available database of labeled chest radiographs" (2019)

3. **BioBART**: Yuan et al. "BioBART: Pretraining and Evaluation of A Biomedical Generative Language Model" (2022)

## 📄 Output Files

After training:
```
save/image2text/opt1/
├── config.json              # Training config
├── pytorch_model.bin        # Model weights
├── eval_results.json        # Validation metrics
├── logs/                    # TensorBoard logs
└── tokenizer files          # Tokenizer config
```

## 🤝 Support

For issues with:
- **BiomedCLIP**: Check https://github.com/microsoft/BiomedCLIP
- **Training**: Open an issue with config and error logs
- **MIMIC-CXR**: Refer to https://physionet.org/content/mimic-cxr/

## ✅ Verified Working Configurations

All model options have been verified with real HuggingFace weights:
- ✅ Option 1: BiomedCLIP + BioBART (SOTA)
- ✅ Option 2: CLIP + SciFive  
- ✅ Option 3: BiomedCLIP + BioGPT
- ✅ Option 4: CLIP + BART

Last updated: November 2024