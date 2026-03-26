# models/image2text.py
"""
Image-to-Text model for medical report generation.
Supports CLIP-style vision encoders + seq2seq/causal decoders.
Optimized for MIMIC-CXR with BiomedCLIP SOTA weights.
"""

import torch
import torch.nn as nn
from transformers import (
    AutoModel,
    AutoTokenizer,
    AutoConfig,
    AutoModelForSeq2SeqLM,
    AutoModelForCausalLM,
    CLIPVisionModel,
)
from transformers.modeling_outputs import BaseModelOutput
from typing import Optional
import logging

logger = logging.getLogger(__name__)


class Image2TextModel(nn.Module):
    """
    Unified Image-to-Text model supporting:
    - Vision encoders: CLIP, BiomedCLIP, ViT, etc.
    - Decoders: BART, T5, GPT-2, BioGPT (seq2seq or causal)
    
    Args:
        vision_name: HuggingFace model ID for vision encoder
        decoder_name: HuggingFace model ID for text decoder
        decoder_type: "seq2seq" or "causal"
        prefix_length: number of prefix tokens for causal decoders
        device: "cuda" or "cpu"
    """
    
    def __init__(
        self,
        vision_name: str,
        decoder_name: str,
        decoder_type: str = "seq2seq",
        prefix_length: int = 16,
        device: str = "cuda",
        trust_remote_code: bool = True,
    ):
        super().__init__()
        self.device = device
        self.vision_name = vision_name
        self.decoder_name = decoder_name
        self.decoder_type = decoder_type
        self.prefix_length = prefix_length
        self.trust_remote_code = trust_remote_code
        
        logger.info(f"Initializing Image2Text model:")
        logger.info(f"  Vision: {vision_name}")
        logger.info(f"  Decoder: {decoder_name}")
        logger.info(f"  Type: {decoder_type}")
        
        # Load vision encoder
        self._load_vision_encoder()
        
        # Load decoder and tokenizer
        self._load_decoder()
        
        # Create projection layers (AFTER getting correct dimensions)
        self._create_projections()
        
        # Layer normalization
        if self.is_seq2seq:
            self.layer_norm = nn.LayerNorm(self.decoder_hidden_size)
        else:
            self.layer_norm = nn.LayerNorm(self.decoder_embed_dim)
        
        logger.info(f"Model initialized with {sum(p.numel() for p in self.parameters())/1e6:.2f}M parameters")
    
    def _load_vision_encoder(self):
        """Load vision encoder (CLIP or ViT-based)"""
        try:
            # Check if BiomedCLIP
            if "biomedclip" in self.vision_name.lower():
                try:
                    import open_clip
                    logger.info("Loading BiomedCLIP using open_clip...")
                    
                    # BiomedCLIP specific loading
                    model_arch = "hf-hub:" + self.vision_name
                    
                    model, _, preprocess = open_clip.create_model_and_transforms(
                        model_arch,
                        pretrained=self.vision_name
                    )
                    self.vision = model.visual  # Extract vision encoder
                    self.is_open_clip = True
                    logger.info("✓ Loaded BiomedCLIP using open_clip")
                    
                except Exception as e:
                    logger.error(f"Failed to load BiomedCLIP with open_clip: {e}")
                    logger.info("Trying alternative BiomedCLIP loading method...")
                    
                    try:
                        import open_clip
                        model, _, preprocess = open_clip.create_model_and_transforms(
                            'ViT-B-16',
                            pretrained=self.vision_name
                        )
                        self.vision = model.visual
                        self.is_open_clip = True
                        logger.info("✓ Loaded BiomedCLIP with alternative method")
                    except Exception as e2:
                        logger.error(f"Alternative method also failed: {e2}")
                        raise ImportError(
                            "Cannot load BiomedCLIP. Please ensure:\n"
                            "1. open_clip is installed: pip install open-clip-torch\n"
                            "2. Model name is correct\n"
                            "3. Model is available on HuggingFace Hub"
                        )
                        
            # Standard CLIP models
            elif "clip" in self.vision_name.lower():
                self.vision = CLIPVisionModel.from_pretrained(
                    self.vision_name,
                    trust_remote_code=self.trust_remote_code
                )
                self.is_open_clip = False
                logger.info("✓ Loaded CLIPVisionModel")
                
            # Generic vision model (ViT, Swin, etc.)
            else:
                self.vision = AutoModel.from_pretrained(
                    self.vision_name,
                    trust_remote_code=self.trust_remote_code
                )
                self.is_open_clip = False
                logger.info("✓ Loaded generic vision model")
                
        except Exception as e:
            logger.error(f"Failed to load vision model: {e}")
            raise
        
        self.vision.to(self.device)
        self.vision.eval()  # Keep vision encoder in eval mode
        
        # Get vision hidden size by running a dummy forward pass
        self._detect_vision_dimensions()
    
    def _detect_vision_dimensions(self):
        """Detect vision encoder output dimensions by running a test forward pass"""
        logger.info("Detecting vision encoder dimensions...")
        
        with torch.no_grad():
            # Create dummy input (batch_size=1, channels=3, height=224, width=224)
            dummy_input = torch.randn(1, 3, 224, 224).to(self.device)
            
            try:
                if self.is_open_clip:
                    # open_clip models
                    vision_outputs = self.vision(dummy_input)
                    
                    if isinstance(vision_outputs, torch.Tensor):
                        if vision_outputs.dim() == 2:  # (B, dim)
                            self.vision_hidden_size = vision_outputs.shape[-1]
                            self.vision_seq_length = 1
                            logger.info(f"  open_clip pooled output: dim={self.vision_hidden_size}")
                        else:  # (B, seq, dim)
                            self.vision_hidden_size = vision_outputs.shape[-1]
                            self.vision_seq_length = vision_outputs.shape[1]
                            logger.info(f"  open_clip sequence output: seq_len={self.vision_seq_length}, dim={self.vision_hidden_size}")
                    else:
                        raise ValueError(f"Unexpected open_clip output type: {type(vision_outputs)}")
                        
                else:
                    # HuggingFace models
                    vision_outputs = self.vision(pixel_values=dummy_input)
                    
                    if hasattr(vision_outputs, "last_hidden_state"):
                        last_hidden = vision_outputs.last_hidden_state
                        self.vision_hidden_size = last_hidden.shape[-1]
                        self.vision_seq_length = last_hidden.shape[1]
                        logger.info(f"  HF model output: seq_len={self.vision_seq_length}, dim={self.vision_hidden_size}")
                    else:
                        raise ValueError("Cannot detect vision encoder dimensions")
                        
            except Exception as e:
                logger.error(f"Failed to detect dimensions: {e}")
                # Fallback to common dimensions
                logger.warning("Using fallback dimensions: 768")
                self.vision_hidden_size = 768
                self.vision_seq_length = 197  # ViT-B default (14x14 + 1 CLS)
        
        logger.info(f"✓ Vision dimensions detected: hidden_size={self.vision_hidden_size}, seq_length={self.vision_seq_length}")
    
    def _load_decoder(self):
        """Load text decoder and tokenizer"""
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.decoder_name,
            trust_remote_code=self.trust_remote_code
        )
        
        # Ensure pad token exists
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        try:
            if self.decoder_type == "seq2seq":
                self.decoder = AutoModelForSeq2SeqLM.from_pretrained(
                    self.decoder_name,
                    trust_remote_code=self.trust_remote_code
                )
                self.is_seq2seq = True
                
                # Get decoder hidden size
                self.decoder_hidden_size = (
                    getattr(self.decoder.config, "d_model", None) or
                    getattr(self.decoder.config, "hidden_size", 768)
                )
                logger.info(f"✓ Loaded seq2seq decoder, hidden_size={self.decoder_hidden_size}")
                
            elif self.decoder_type == "causal":
                self.decoder = AutoModelForCausalLM.from_pretrained(
                    self.decoder_name,
                    trust_remote_code=self.trust_remote_code
                )
                self.is_seq2seq = False
                
                # Get embedding dimension
                self.decoder_embed_dim = (
                    getattr(self.decoder.config, "n_embd", None) or
                    getattr(self.decoder.config, "hidden_size", 768)
                )
                logger.info(f"✓ Loaded causal decoder, embed_dim={self.decoder_embed_dim}")
            else:
                raise ValueError(f"decoder_type must be 'seq2seq' or 'causal', got {self.decoder_type}")
                
        except Exception as e:
            logger.error(f"Failed to load decoder: {e}")
            raise
        
        self.decoder.to(self.device)
    
    def _create_projections(self):
        """Create projection layers from vision to decoder"""
        logger.info("Creating projection layers...")
        
        if self.is_seq2seq:
            # Project vision sequence to decoder hidden size
            self.img_projection = nn.Linear(
                self.vision_hidden_size,
                self.decoder_hidden_size
            ).to(self.device)
            logger.info(f"  Seq2seq projection: {self.vision_hidden_size} -> {self.decoder_hidden_size}")
        else:
            # Project vision pooled to prefix embeddings
            self.img_projection = nn.Linear(
                self.vision_hidden_size,
                self.prefix_length * self.decoder_embed_dim
            ).to(self.device)
            logger.info(f"  Causal projection: {self.vision_hidden_size} -> {self.prefix_length * self.decoder_embed_dim}")
    
    def _get_vision_outputs(self, pixel_values: torch.Tensor):
        """Extract features from vision encoder"""
        with torch.no_grad():  # Don't backprop through vision encoder
            if self.is_open_clip:
                # For open_clip models (BiomedCLIP)
                vision_outputs = self.vision(pixel_values)
                
                # open_clip returns features directly
                if isinstance(vision_outputs, torch.Tensor):
                    # Single tensor output - likely pooled features
                    if vision_outputs.dim() == 2:  # (B, dim)
                        pooled = vision_outputs
                        # Create dummy sequence (repeat pooled)
                        last_hidden = pooled.unsqueeze(1).repeat(1, self.vision_seq_length, 1)
                    else:  # (B, seq, dim)
                        last_hidden = vision_outputs
                        pooled = vision_outputs.mean(dim=1)
                else:
                    raise ValueError(f"Unexpected open_clip output type: {type(vision_outputs)}")
            else:
                # For HuggingFace CLIP models
                vision_outputs = self.vision(pixel_values=pixel_values)
                
                # Get hidden states
                if hasattr(vision_outputs, "last_hidden_state"):
                    last_hidden = vision_outputs.last_hidden_state
                elif isinstance(vision_outputs, (tuple, list)) and len(vision_outputs) > 0:
                    last_hidden = vision_outputs[0]
                else:
                    raise ValueError("Cannot extract hidden states from vision encoder")
                
                # Get pooled output
                if hasattr(vision_outputs, "pooler_output") and vision_outputs.pooler_output is not None:
                    pooled = vision_outputs.pooler_output
                else:
                    pooled = last_hidden.mean(dim=1)  # Average pooling
        
        return {
            "last_hidden_state": last_hidden,
            "pooled": pooled,
        }
    
    def forward(
        self,
        pixel_values: torch.Tensor,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        **kwargs
    ):
        """
        Training forward pass.
        
        For seq2seq: Use image features as encoder_outputs
        For causal: Prepend image prefix to input embeddings
        """
        pixel_values = pixel_values.to(self.device)
        
        # Extract vision features (frozen)
        vis_outputs = self._get_vision_outputs(pixel_values)
        
        if self.is_seq2seq:
            # Seq2seq approach: image sequence as encoder outputs
            last_hidden = vis_outputs["last_hidden_state"]  # (B, seq_len, vision_dim)
            
            # Project to decoder dimension
            encoder_hidden = self.img_projection(last_hidden)  # (B, seq_len, decoder_dim)
            encoder_hidden = self.layer_norm(encoder_hidden)
            
            # Wrap in BaseModelOutput
            encoder_outputs = BaseModelOutput(last_hidden_state=encoder_hidden)
            
            # Prepare decoder inputs
            decoder_inputs = {}
            if input_ids is not None:
                decoder_inputs["input_ids"] = input_ids.to(self.device)
            if attention_mask is not None:
                decoder_inputs["attention_mask"] = attention_mask.to(self.device)
            if labels is not None:
                decoder_inputs["labels"] = labels.to(self.device)
            
            # Forward through decoder
            outputs = self.decoder(
                **decoder_inputs,
                encoder_outputs=encoder_outputs,
                return_dict=True
            )
            
            return outputs
        
        else:
            # Causal approach: prefix embeddings + token embeddings
            pooled = vis_outputs["pooled"]  # (B, vision_dim)
            B = pooled.size(0)
            
            # Project to prefix embeddings
            prefix = self.img_projection(pooled)  # (B, prefix_length * embed_dim)
            prefix = prefix.view(B, self.prefix_length, self.decoder_embed_dim)  # (B, P, E)
            prefix = self.layer_norm(prefix)
            
            # CRITICAL FIX: For causal models, we need actual input_ids to embed
            # Labels contain -100 which cannot be embedded!
            
            if labels is not None:
                # Prepare input_ids from labels (remove -100, shift if needed)
                # For training, input_ids should be the text tokens without -100
                labels = labels.to(self.device)
                
                # Create input_ids by replacing -100 with pad_token_id
                input_ids_clean = labels.clone()
                input_ids_clean[input_ids_clean == -100] = self.tokenizer.pad_token_id
                
                # Get token embeddings (now safe, no -100)
                embed_layer = self.decoder.get_input_embeddings()
                token_embeds = embed_layer(input_ids_clean)  # (B, T, E)
                
                # Concatenate prefix + tokens
                inputs_embeds = torch.cat([prefix, token_embeds], dim=1)  # (B, P+T, E)
                
                # Adjust labels for loss (ignore prefix positions)
                prefix_ignore = torch.full(
                    (B, self.prefix_length),
                    -100,
                    dtype=labels.dtype,
                    device=self.device
                )
                new_labels = torch.cat([prefix_ignore, labels], dim=1)
                
            elif input_ids is not None:
                # Use provided input_ids
                input_ids = input_ids.to(self.device)
                embed_layer = self.decoder.get_input_embeddings()
                token_embeds = embed_layer(input_ids)
                
                inputs_embeds = torch.cat([prefix, token_embeds], dim=1)
                new_labels = None
                
            else:
                # Image-only (e.g., generation without text)
                inputs_embeds = prefix
                new_labels = None
            
            # Forward through causal decoder
            outputs = self.decoder(
                inputs_embeds=inputs_embeds,
                labels=new_labels,
                return_dict=True
            )
            
            return outputs
    
    @torch.no_grad()
    def generate(
        self,
        pixel_values: torch.Tensor,
        max_length: int = 256,
        num_beams: int = 4,
        **generate_kwargs
    ):
        """
        Generate text from images.
        
        Returns:
            Generated token IDs (not decoded text)
        """
        pixel_values = pixel_values.to(self.device)
        
        # Extract vision features
        vis_outputs = self._get_vision_outputs(pixel_values)
        B = pixel_values.size(0)
        
        if self.is_seq2seq:
            # Seq2seq generation
            last_hidden = vis_outputs["last_hidden_state"]
            encoder_hidden = self.img_projection(last_hidden)
            encoder_hidden = self.layer_norm(encoder_hidden)
            
            encoder_outputs = BaseModelOutput(last_hidden_state=encoder_hidden)
            
            # Generate
            gen_ids = self.decoder.generate(
                encoder_outputs=encoder_outputs,
                max_length=max_length,
                num_beams=num_beams,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
                **generate_kwargs
            )
            
        else:
            # Causal generation with prefix
            pooled = vis_outputs["pooled"]
            prefix = self.img_projection(pooled).view(B, self.prefix_length, self.decoder_embed_dim)
            prefix = self.layer_norm(prefix)
            
            # Start with BOS token if available
            bos_id = self.tokenizer.bos_token_id or self.tokenizer.cls_token_id
            
            if bos_id is not None:
                # Create BOS token embeddings
                bos_ids = torch.full((B, 1), bos_id, dtype=torch.long, device=self.device)
                embed_layer = self.decoder.get_input_embeddings()
                bos_emb = embed_layer(bos_ids)  # (B, 1, E)
                
                # Concatenate prefix + BOS
                inputs_embeds = torch.cat([prefix, bos_emb], dim=1)  # (B, P+1, E)
            else:
                # No BOS token, use prefix only
                inputs_embeds = prefix
            
            # Generate
            gen_ids = self.decoder.generate(
                inputs_embeds=inputs_embeds,
                max_length=max_length + self.prefix_length,
                num_beams=num_beams,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
                **generate_kwargs
            )
        
        return gen_ids