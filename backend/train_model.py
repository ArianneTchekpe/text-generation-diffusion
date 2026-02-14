"""
Training script for text diffusion model
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
from typing import List
import os
import json
from tqdm import tqdm

from text_diffusion_model import TextDiffusionModel, SimpleTokenizer


class TextDataset(Dataset):
    """Dataset for text sequences"""
    def __init__(self, texts: List[str], tokenizer: SimpleTokenizer, seq_length: int = 128):
        self.tokenizer = tokenizer
        self.seq_length = seq_length
        self.sequences = []
        
        # Create sequences
        for text in texts:
            encoded = tokenizer.encode(text)
            for i in range(0, len(encoded) - seq_length, seq_length // 2):
                seq = encoded[i:i + seq_length]
                if len(seq) == seq_length:
                    self.sequences.append(seq)
    
    def __len__(self):
        return len(self.sequences)
    
    def __getitem__(self, idx):
        return torch.tensor(self.sequences[idx], dtype=torch.long)


def train_diffusion_model(
    model: TextDiffusionModel,
    train_loader: DataLoader,
    num_epochs: int = 50,
    learning_rate: float = 1e-4,
    device: str = 'cpu',
    save_dir: str = 'checkpoints'
):
    """Train the diffusion model"""
    
    os.makedirs(save_dir, exist_ok=True)
    
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss()
    
    model.to(device)
    model.train()
    
    best_loss = float('inf')
    
    for epoch in range(num_epochs):
        total_loss = 0
        progress_bar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{num_epochs}')
        
        for batch_idx, x in enumerate(progress_bar):
            x = x.to(device)
            batch_size = x.size(0)
            
            # Sample random timesteps
            t = torch.randint(0, model.num_timesteps, (batch_size,), device=device)
            
            # Get embeddings
            x_emb = model.token_embedding(x)
            
            # Add noise
            noisy_x_emb, noise = model.add_noise(x_emb, t)
            
            # Get nearest tokens for noisy embeddings (for model input)
            with torch.no_grad():
                distances = torch.cdist(
                    noisy_x_emb.view(-1, model.d_model),
                    model.token_embedding.weight
                )
                noisy_tokens = distances.argmin(dim=-1).view(batch_size, -1)
            
            # Predict original tokens
            logits = model(noisy_tokens, t)
            
            # Compute loss
            loss = criterion(logits.view(-1, model.vocab_size), x.view(-1))
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
            total_loss += loss.item()
            progress_bar.set_postfix({'loss': loss.item()})
        
        avg_loss = total_loss / len(train_loader)
        print(f'Epoch {epoch+1}/{num_epochs}, Average Loss: {avg_loss:.4f}')
        
        # Save best model
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': avg_loss,
            }, os.path.join(save_dir, 'best_model.pt'))
        
        # Save checkpoint every 10 epochs
        if (epoch + 1) % 10 == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': avg_loss,
            }, os.path.join(save_dir, f'checkpoint_epoch_{epoch+1}.pt'))
    
    return model


def create_sample_corpus():
    """Create a sample corpus for training"""
    corpus = [
        "The quick brown fox jumps over the lazy dog.",
        "Machine learning is transforming the world of technology.",
        "Diffusion models have revolutionized generative AI.",
        "Natural language processing enables computers to understand human language.",
        "Deep learning networks learn hierarchical representations of data.",
        "Artificial intelligence continues to advance rapidly.",
        "Neural networks are inspired by biological brain structures.",
        "Text generation models can create coherent paragraphs.",
        "Transformers use attention mechanisms to process sequences.",
        "Language models predict the next word in a sequence.",
        "The sun rises in the east and sets in the west.",
        "Science and technology drive innovation forward.",
        "Programming requires logical thinking and creativity.",
        "Data science combines statistics and computer science.",
        "Algorithms solve complex computational problems efficiently.",
    ] * 20  # Repeat for more data
    
    return corpus


def main():
    """Main training function"""
    
    # Set device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'Using device: {device}')
    
    # Create corpus and tokenizer
    print('Creating corpus and tokenizer...')
    corpus = create_sample_corpus()
    tokenizer = SimpleTokenizer(corpus)
    
    print(f'Vocabulary size: {tokenizer.vocab_size}')
    
    # Save tokenizer
    os.makedirs('models', exist_ok=True)
    with open('models/tokenizer.json', 'w') as f:
        json.dump({
            'char2idx': tokenizer.char2idx,
            'idx2char': {str(k): v for k, v in tokenizer.idx2char.items()}
        }, f)
    
    # Create dataset and dataloader
    print('Creating dataset...')
    seq_length = 64
    dataset = TextDataset(corpus, tokenizer, seq_length=seq_length)
    train_loader = DataLoader(dataset, batch_size=16, shuffle=True)
    
    print(f'Dataset size: {len(dataset)} sequences')
    
    # Create model
    print('Creating model...')
    model = TextDiffusionModel(
        vocab_size=tokenizer.vocab_size,
        d_model=128,
        nhead=4,
        num_layers=4,
        dim_feedforward=512,
        max_seq_length=seq_length,
        dropout=0.1
    )
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f'Model parameters: {total_params:,}')
    
    # Train model
    print('Starting training...')
    trained_model = train_diffusion_model(
        model,
        train_loader,
        num_epochs=50,
        learning_rate=1e-4,
        device=device,
        save_dir='models/checkpoints'
    )
    
    # Test generation
    print('\nGenerating sample text...')
    trained_model.eval()
    with torch.no_grad():
        generated_tokens = trained_model.generate(
            batch_size=3,
            seq_length=seq_length,
            temperature=0.8,
            device=device
        )
        
        for i, tokens in enumerate(generated_tokens):
            text = tokenizer.decode(tokens.cpu().tolist())
            print(f'\nSample {i+1}: {text}')
    
    print('\nTraining complete!')


if __name__ == '__main__':
    main()
