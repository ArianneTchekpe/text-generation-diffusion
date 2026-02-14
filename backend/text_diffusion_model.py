"""
Text Diffusion Model Implementation
Based on simplified diffusion principles adapted for discrete text generation
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import List, Tuple, Optional
import math


class PositionalEncoding(nn.Module):
    """Positional encoding for transformer"""
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, 1, d_model)
        pe[:, 0, 0::2] = torch.sin(position * div_term)
        pe[:, 0, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[:x.size(0)]


class TimeEmbedding(nn.Module):
    """Embedding for diffusion timestep"""
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Linear(dim * 4, dim)
        )

    def forward(self, t):
        # Sinusoidal embedding
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=t.device) * -embeddings)
        embeddings = t[:, None] * embeddings[None, :]
        embeddings = torch.cat([torch.sin(embeddings), torch.cos(embeddings)], dim=-1)
        return self.mlp(embeddings)


class TransformerDiffusionBlock(nn.Module):
    """Transformer block with time and prompt conditioning"""
    def __init__(self, d_model: int, nhead: int, dim_feedforward: int, dropout: float = 0.1):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        
        # Cross-attention for prompt conditioning
        self.cross_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)
        
        # Time conditioning
        self.time_mlp = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU()
        )

    def forward(self, x, time_emb, prompt_emb=None):
        # Add time conditioning
        time_cond = self.time_mlp(time_emb).unsqueeze(1)
        x = x + time_cond
        
        # Self attention
        x2 = self.norm1(x)
        x2, _ = self.self_attn(x2, x2, x2)
        x = x + self.dropout1(x2)
        
        # Cross attention with prompt (if provided)
        if prompt_emb is not None:
            x2 = self.norm2(x)
            x2, _ = self.cross_attn(x2, prompt_emb, prompt_emb)
            x = x + self.dropout2(x2)
        
        # Feedforward
        x2 = self.norm3(x)
        x2 = self.linear2(self.dropout(F.gelu(self.linear1(x2))))
        x = x + self.dropout3(x2)
        
        return x


class TextDiffusionModel(nn.Module):
    """
    Diffusion model for text generation
    Uses continuous diffusion in embedding space
    """
    def __init__(
        self,
        vocab_size: int,
        d_model: int = 256,
        nhead: int = 8,
        num_layers: int = 6,
        dim_feedforward: int = 1024,
        max_seq_length: int = 128,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.max_seq_length = max_seq_length
        
        # Embeddings
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoding = PositionalEncoding(d_model, max_seq_length)
        self.time_embedding = TimeEmbedding(d_model)
        
        # Prompt encoder for conditional generation
        self.prompt_encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward, dropout, batch_first=True),
            num_layers=2
        )
        
        # Transformer blocks
        self.transformer_blocks = nn.ModuleList([
            TransformerDiffusionBlock(d_model, nhead, dim_feedforward, dropout)
            for _ in range(num_layers)
        ])
        
        # Output projection
        self.output_projection = nn.Linear(d_model, vocab_size)
        
        # Diffusion parameters
        self.num_timesteps = 1000
        self.register_buffer('betas', self._cosine_beta_schedule(self.num_timesteps))
        self.register_buffer('alphas', 1.0 - self.betas)
        self.register_buffer('alphas_cumprod', torch.cumprod(self.alphas, dim=0))
        
    def _cosine_beta_schedule(self, timesteps: int, s: float = 0.008):
        """Cosine schedule for beta values"""
        steps = timesteps + 1
        x = torch.linspace(0, timesteps, steps)
        alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        return torch.clip(betas, 0.0001, 0.9999)
    
    def encode_prompt(self, prompt_tokens: torch.Tensor) -> torch.Tensor:
        """Encode prompt into conditioning embeddings"""
        prompt_emb = self.token_embedding(prompt_tokens)
        prompt_emb = self.pos_encoding(prompt_emb.transpose(0, 1)).transpose(0, 1)
        prompt_emb = self.prompt_encoder(prompt_emb)
        return prompt_emb
    
    def forward(self, x: torch.Tensor, t: torch.Tensor, prompt_tokens: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Forward pass with optional prompt conditioning
        x: token indices [batch_size, seq_len]
        t: timestep [batch_size]
        prompt_tokens: optional prompt [batch_size, prompt_len]
        """
        # Get embeddings
        x_emb = self.token_embedding(x)  # [batch, seq_len, d_model]
        x_emb = self.pos_encoding(x_emb.transpose(0, 1)).transpose(0, 1)
        
        # Time embedding
        t_emb = self.time_embedding(t)  # [batch, d_model]
        
        # Encode prompt if provided
        prompt_emb = None
        if prompt_tokens is not None:
            prompt_emb = self.encode_prompt(prompt_tokens)
        
        # Pass through transformer blocks
        for block in self.transformer_blocks:
            x_emb = block(x_emb, t_emb, prompt_emb)
        
        # Project to vocabulary
        logits = self.output_projection(x_emb)  # [batch, seq_len, vocab_size]
        
        return logits
    
    def add_noise(self, x_emb: torch.Tensor, t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Add noise to embeddings according to diffusion schedule"""
        noise = torch.randn_like(x_emb)
        
        sqrt_alpha_prod = torch.sqrt(self.alphas_cumprod[t])[:, None, None]
        sqrt_one_minus_alpha_prod = torch.sqrt(1 - self.alphas_cumprod[t])[:, None, None]
        
        noisy_x = sqrt_alpha_prod * x_emb + sqrt_one_minus_alpha_prod * noise
        
        return noisy_x, noise
    
    @torch.no_grad()
    def generate(
        self,
        batch_size: int = 1,
        seq_length: int = 50,
        temperature: float = 1.0,
        prompt: Optional[str] = None,
        tokenizer = None,
        device: str = 'cpu'
    ) -> torch.Tensor:
        """
        Generate text using the reverse diffusion process
        Now supports optional prompt conditioning
        """
        self.eval()
        
        # Encode prompt if provided
        prompt_tokens = None
        if prompt is not None and tokenizer is not None:
            prompt_encoded = tokenizer.encode(prompt)
            prompt_tokens = torch.tensor([prompt_encoded], device=device).repeat(batch_size, 1)
        
        # Start from random noise in embedding space
        x = torch.randn(batch_size, seq_length, self.d_model).to(device)
        
        # Reverse diffusion process
        for t in reversed(range(self.num_timesteps)):
            t_batch = torch.full((batch_size,), t, device=device, dtype=torch.long)
            
            # Get current token predictions
            with torch.no_grad():
                # Convert embeddings to nearest tokens for model input
                distances = torch.cdist(
                    x.view(-1, self.d_model),
                    self.token_embedding.weight
                )
                current_tokens = distances.argmin(dim=-1).view(batch_size, seq_length)
                
                # Predict noise with optional prompt conditioning
                logits = self.forward(current_tokens, t_batch, prompt_tokens)
                
                # Sample from logits with temperature
                probs = F.softmax(logits / temperature, dim=-1)
                predicted_tokens = torch.multinomial(
                    probs.view(-1, self.vocab_size),
                    1
                ).view(batch_size, seq_length)
                
                # Convert back to embeddings
                predicted_emb = self.token_embedding(predicted_tokens)
            
            # Denoise step
            alpha = self.alphas[t]
            alpha_cumprod = self.alphas_cumprod[t]
            beta = self.betas[t]
            
            if t > 0:
                noise = torch.randn_like(x)
            else:
                noise = torch.zeros_like(x)
            
            # Update x using denoising formula
            x = (1 / torch.sqrt(alpha)) * (
                x - (beta / torch.sqrt(1 - alpha_cumprod)) * (x - predicted_emb)
            ) + torch.sqrt(beta) * noise
        
        # Final conversion to tokens
        distances = torch.cdist(
            x.view(-1, self.d_model),
            self.token_embedding.weight
        )
        final_tokens = distances.argmin(dim=-1).view(batch_size, seq_length)
        
        return final_tokens


class SimpleTokenizer:
    """Simple character-level tokenizer"""
    def __init__(self, corpus: Optional[List[str]] = None):
        self.char2idx = {}
        self.idx2char = {}
        
        if corpus:
            self.build_vocab(corpus)
        else:
            # Default vocabulary
            chars = list("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 .,!?;:'-\n")
            self.char2idx = {c: i for i, c in enumerate(chars)}
            self.idx2char = {i: c for i, c in enumerate(chars)}
    
    def build_vocab(self, corpus: List[str]):
        """Build vocabulary from corpus"""
        chars = sorted(set(''.join(corpus)))
        self.char2idx = {c: i for i, c in enumerate(chars)}
        self.idx2char = {i: c for i, c in enumerate(chars)}
    
    @property
    def vocab_size(self):
        return len(self.char2idx)
    
    def encode(self, text: str) -> List[int]:
        """Encode text to indices"""
        return [self.char2idx.get(c, 0) for c in text]
    
    def decode(self, indices: List[int]) -> str:
        """Decode indices to text"""
        return ''.join([self.idx2char.get(i, '') for i in indices])
