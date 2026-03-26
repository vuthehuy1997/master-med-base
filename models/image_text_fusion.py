# models/image_text_fusion.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import (
    AutoModel, 
    AutoConfig,
    AutoModelForCausalLM,
    BartForConditionalGeneration,
    T5ForConditionalGeneration,
)
from transformers import ViTModel, SwinModel, ResNetModel
import logging

logger = logging.getLogger(__name__)


class VisionEncoder(nn.Module):
    """Vision encoder với hỗ trợ nhiều kiến trúc"""
    def __init__(self, vision_model_name="microsoft/BiomedVLP-BioViL-T", out_dim=768):
        super().__init__()
        self.vision_model_name = vision_model_name
        self.out_dim = out_dim
        
        try:
            # Thử load các kiến trúc khác nhau
            if "swin" in vision_model_name.lower():
                self.vision_model = SwinModel.from_pretrained(vision_model_name, trust_remote_code=True)
                feat_dim = self.vision_model.config.hidden_size
            elif "resnet" in vision_model_name.lower():
                self.vision_model = ResNetModel.from_pretrained(vision_model_name, trust_remote_code=True)
                feat_dim = self.vision_model.config.hidden_sizes[-1]  # last layer
            elif "vit" in vision_model_name.lower() or "biovil" in vision_model_name.lower():
                # ViT hoặc BioViL-T
                self.vision_model = ViTModel.from_pretrained(
                    vision_model_name,
                    trust_remote_code=True
                )
                feat_dim = self.vision_model.config.hidden_size
            else:
                # Fallback: thử load generic vision model
                self.vision_model = AutoModel.from_pretrained(vision_model_name, trust_remote_code=True)
                feat_dim = self.vision_model.config.hidden_size
                
            logger.info(f"Loaded vision model: {vision_model_name} with hidden_size={feat_dim}")
            
        except Exception as e:
            logger.error(f"Failed to load vision model {vision_model_name}: {e}")
            raise
        
        # Projection layer
        self.proj = nn.Linear(feat_dim, out_dim)
        
    def forward(self, pixel_values):
        """
        Args:
            pixel_values: (B, C, H, W)
        Returns:
            projected features: (B, n_patches, out_dim)
        """
        outputs = self.vision_model(pixel_values=pixel_values)
        
        # Lấy hidden states
        if hasattr(outputs, 'last_hidden_state'):
            feats = outputs.last_hidden_state  # (B, n_patches, hidden)
        elif hasattr(outputs, 'pooler_output'):
            # ResNet có thể chỉ có pooler_output
            feats = outputs.pooler_output.unsqueeze(1)  # (B, 1, hidden)
        else:
            raise ValueError(f"Unknown output format from {self.vision_model_name}")
            
        return self.proj(feats)


class DotProductFusion(nn.Module):
    """Dot product fusion với gating mechanism"""
    def __init__(self):
        super().__init__()

    def forward(self, img_proj, txt_proj):
        """
        Args:
            img_proj: (B, n_img, D)
            txt_proj: (B, n_txt, D)
        Returns:
            fused: (B, n_txt, D)
        """
        # Pooled image vector
        img_pool = img_proj.mean(dim=1)  # (B, D)
        
        # Compute attention scores
        gate = torch.einsum("bd,btd->bt", img_pool, txt_proj) / (img_pool.size(-1)**0.5)
        gate = torch.sigmoid(gate)  # (B, n_txt)
        
        # Fuse
        img_expand = img_pool.unsqueeze(1).expand(-1, txt_proj.size(1), -1)  # (B, n_txt, D)
        fused = txt_proj + gate.unsqueeze(-1) * img_expand
        
        return fused


class CrossAttentionFusion(nn.Module):
    """Cross-attention fusion với feed-forward"""
    def __init__(self, d_model, nhead=8, dropout=0.1):
        super().__init__()
        self.mha = nn.MultiheadAttention(
            embed_dim=d_model, 
            num_heads=nhead, 
            dropout=dropout, 
            batch_first=True
        )
        self.layernorm1 = nn.LayerNorm(d_model)
        
        # Feed-forward
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout)
        )
        self.layernorm2 = nn.LayerNorm(d_model)

    def forward(self, img_proj, txt_proj, txt_mask=None, img_mask=None):
        """
        Args:
            img_proj: (B, n_img, D)
            txt_proj: (B, n_txt, D) - queries
            txt_mask: (B, n_txt) - 1 for valid tokens
            img_mask: (B, n_img) - 1 for valid tokens
        Returns:
            fused: (B, n_txt, D)
        """
        # Cross-attention: Q=text, K=V=image
        attn_out, _ = self.mha(
            query=txt_proj, 
            key=img_proj, 
            value=img_proj,
            key_padding_mask=(~img_mask.bool()) if img_mask is not None else None
        )
        
        # Add & Norm
        x = self.layernorm1(txt_proj + attn_out)
        
        # Feed-forward
        ff_out = self.ff(x)
        x = self.layernorm2(x + ff_out)
        
        return x


class ImageTextFusionModel(nn.Module):
    """
    Multi-modal fusion model for image-text-to-text generation.
    Supports: concat, dot product, and cross-attention fusion.
    """
    def __init__(self,
                 vision_model_name="microsoft/BiomedVLP-BioViL-T",
                 text_encoder_name="emilyalsentzer/Bio_ClinicalBERT",
                 decoder_name="GanjinZero/biobart-v2-base",
                 fusion_type="concat",
                 d_model=768,
                 device="cuda"):
        super().__init__()
        self.device = device
        self.fusion_type = fusion_type
        
        logger.info(f"Initializing ImageTextFusionModel with fusion_type={fusion_type}")
        logger.info(f"Vision: {vision_model_name}")
        logger.info(f"Text Encoder: {text_encoder_name}")
        logger.info(f"Decoder: {decoder_name}")
        
        # Vision encoder
        self.img_enc = VisionEncoder(vision_model_name, out_dim=d_model)
        
        # Text encoder
        self.txt_enc = AutoModel.from_pretrained(text_encoder_name, trust_remote_code=True)
        
        # Decoder (hỗ trợ BART, T5, GPT)
        try:
            if "bart" in decoder_name.lower():
                self.decoder = BartForConditionalGeneration.from_pretrained(decoder_name, trust_remote_code=True)
            elif "t5" in decoder_name.lower() or "scifive" in decoder_name.lower():
                self.decoder = T5ForConditionalGeneration.from_pretrained(decoder_name, trust_remote_code=True)
            elif "gpt" in decoder_name.lower():
                self.decoder = AutoModelForCausalLM.from_pretrained(decoder_name, trust_remote_code=True)
            else:
                # Fallback
                self.decoder = BartForConditionalGeneration.from_pretrained(decoder_name, trust_remote_code=True)
        except Exception as e:
            logger.error(f"Failed to load decoder {decoder_name}: {e}")
            raise
        
        # Projection layers
        decoder_dim = self.decoder.config.d_model if hasattr(self.decoder.config, 'd_model') else self.decoder.config.hidden_size
        
        self.text_proj = nn.Linear(self.txt_enc.config.hidden_size, decoder_dim)
        self.img_proj = nn.Linear(d_model, decoder_dim)
        
        # Fusion module
        if fusion_type == "dot":
            self.fusion_module = DotProductFusion()
        elif fusion_type == "attention":
            self.fusion_module = CrossAttentionFusion(d_model=decoder_dim, nhead=8)
        else:  # concat
            self.fusion_module = None
        
        logger.info(f"Model initialized successfully with {sum(p.numel() for p in self.parameters())/1e6:.2f}M parameters")

    def encode_modalities(self, pixel_values=None, input_ids=None, attention_mask=None):
        """
        Encode image and text, then fuse them.
        Returns:
            encoder_hidden_states: (B, seq_len, d_model)
            encoder_attention_mask: (B, seq_len)
        """
        bsz = input_ids.size(0)
        
        # Image encoding
        if pixel_values is not None:
            img_feats = self.img_enc(pixel_values)  # (B, n_img, feat)
            img_proj = self.img_proj(img_feats)  # (B, n_img, d_model)
            img_mask = torch.ones((bsz, img_proj.size(1)), device=img_proj.device, dtype=torch.bool)
        else:
            img_proj = None
            img_mask = None

        ################################
        # Text encoding
        txt_out = self.txt_enc(input_ids=input_ids, attention_mask=attention_mask)
        # # ===== Text encoding (FIX token_type_ids issue) =====
        # if hasattr(self.txt_enc.config, "type_vocab_size") and self.txt_enc.config.type_vocab_size == 1:
        #     # Bio_ClinicalBERT, ClinicalBERT, etc.
        #     txt_out = self.txt_enc(
        #         input_ids=input_ids,
        #         attention_mask=attention_mask,
        #         token_type_ids=None,   # 🔥 FIX QUAN TRỌNG
        #     )
        # else:
        #     # BERT-like models with token_type_embeddings >= 2
        #     txt_out = self.txt_enc(
        #         input_ids=input_ids,
        #         attention_mask=attention_mask,
        #     )
        #################################
        txt_feats = txt_out.last_hidden_state  # (B, n_txt, txt_h)
        txt_proj = self.text_proj(txt_feats)  # (B, n_txt, d_model)
        txt_mask = attention_mask.bool() if attention_mask is not None else torch.ones((bsz, txt_proj.size(1)), device=txt_proj.device, dtype=torch.bool)

        # Fusion
        if self.fusion_type == "concat":
            if img_proj is None:
                encoder_hidden_states = txt_proj
                enc_mask = txt_mask
            else:
                encoder_hidden_states = torch.cat([img_proj, txt_proj], dim=1)
                enc_mask = torch.cat([img_mask, txt_mask], dim=1)
                
        elif self.fusion_type == "dot":
            if img_proj is None:
                encoder_hidden_states = txt_proj
                enc_mask = txt_mask
            else:
                fused = self.fusion_module(img_proj, txt_proj)
                encoder_hidden_states = fused
                enc_mask = txt_mask
                
        elif self.fusion_type == "attention":
            if img_proj is None:
                encoder_hidden_states = txt_proj
                enc_mask = txt_mask
            else:
                fused = self.fusion_module(img_proj, txt_proj, txt_mask=txt_mask, img_mask=img_mask)
                encoder_hidden_states = fused
                enc_mask = txt_mask
        else:
            raise ValueError(f"Unknown fusion_type: {self.fusion_type}")

        return encoder_hidden_states, enc_mask

    def forward(self, pixel_values=None, input_ids=None, attention_mask=None, labels=None):
        """Training forward pass"""
        enc_hid, enc_mask = self.encode_modalities(
            pixel_values=pixel_values, 
            input_ids=input_ids, 
            attention_mask=attention_mask
        )
        
        # Pass to decoder
        encoder_outputs = (enc_hid,)
        outputs = self.decoder(
            labels=labels, 
            encoder_outputs=encoder_outputs, 
            attention_mask=enc_mask
        )
        
        return outputs

    @torch.no_grad()
    def generate(self, pixel_values=None, input_ids=None, attention_mask=None, **gen_kwargs):
        """Generation for inference"""
        from transformers.modeling_outputs import BaseModelOutput
        
        enc_hid, enc_mask = self.encode_modalities(
            pixel_values=pixel_values, 
            input_ids=input_ids, 
            attention_mask=attention_mask
        )
        
        # Wrap in BaseModelOutput for compatibility with generate()
        encoder_outputs = BaseModelOutput(last_hidden_state=enc_hid)
        
        gen_ids = self.decoder.generate(
            encoder_outputs=encoder_outputs, 
            attention_mask=enc_mask, 
            **gen_kwargs
        )
        
        return gen_ids