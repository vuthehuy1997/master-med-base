# models/mumc_adapter.py
import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model, TaskType
import timm
from transformers import AutoModel, BartForConditionalGeneration, AutoTokenizer

class MUMCFusionModel(nn.Module):
    def __init__(self, image_encoder_name="resnet50", text_encoder_name="bert-base-uncased", decoder_name="facebook/bart-base", d_model=768, device="cuda"):
        super().__init__()
        # image encoder from timm or MUMC pretrain (if you have weights)
        self.img_enc = timm.create_model(image_encoder_name, pretrained=True)
        self.img_enc.reset_classifier(0)
        self.img_proj = nn.Linear(self.img_enc.num_features, d_model)

        self.text_enc = AutoModel.from_pretrained(text_encoder_name)
        self.text_proj = nn.Linear(self.text_enc.config.hidden_size, d_model)

        self.decoder = BartForConditionalGeneration.from_pretrained(decoder_name)
        # optionally apply LoRA to cross-attention modules of decoder
        self.device = device
        self.to(device)

    def forward(self, pixel_values, input_ids, attention_mask, labels=None):
        img_feats = self.img_enc.forward_features(pixel_values)  # adapt to timm API
        if img_feats.dim() == 2:
            img_feats = img_feats.unsqueeze(1)
        img_proj = self.img_proj(img_feats)

        txt = self.text_enc(input_ids=input_ids, attention_mask=attention_mask)
        txt_proj = self.text_proj(txt.last_hidden_state)

        encoder_hidden_states = torch.cat([img_proj, txt_proj], dim=1)
        # build attention mask
        b = input_ids.size(0)
        img_mask = torch.ones((b, img_proj.size(1)), device=encoder_hidden_states.device)
        enc_attn = torch.cat([img_mask, attention_mask], dim=1)

        outputs = self.decoder(labels=labels, encoder_outputs=(encoder_hidden_states,), attention_mask=enc_attn)
        return outputs
