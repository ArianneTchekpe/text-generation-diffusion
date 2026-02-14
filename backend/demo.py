"""
Script de démonstration du modèle de diffusion pour texte
Teste les différentes fonctionnalités sans interface web
"""

import sys
import os
sys.path.append(os.path.dirname(__file__))

import torch
import json
from text_diffusion_model import TextDiffusionModel, SimpleTokenizer


def demo_model():
    """Démonstration des capacités du modèle"""
    
    print("=" * 70)
    print("DÉMONSTRATION - Modèle de Diffusion pour Texte")
    print("=" * 70)
    print()
    
    # Configuration
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"🖥️  Device: {device}")
    print()
    
    # Charger le tokenizer
    print("📖 Chargement du tokenizer...")
    if os.path.exists('models/tokenizer.json'):
        with open('models/tokenizer.json', 'r') as f:
            tokenizer_data = json.load(f)
            tokenizer = SimpleTokenizer()
            tokenizer.char2idx = tokenizer_data['char2idx']
            tokenizer.idx2char = {int(k): v for k, v in tokenizer_data['idx2char'].items()}
    else:
        print("⚠️  Tokenizer non trouvé, utilisation du vocabulaire par défaut")
        tokenizer = SimpleTokenizer()
    
    print(f"   Taille du vocabulaire: {tokenizer.vocab_size}")
    print(f"   Caractères: {list(tokenizer.char2idx.keys())[:20]}...")
    print()
    
    # Créer le modèle
    print("🧠 Création du modèle...")
    model = TextDiffusionModel(
        vocab_size=tokenizer.vocab_size,
        d_model=128,
        nhead=4,
        num_layers=4,
        dim_feedforward=512,
        max_seq_length=64,
        dropout=0.1
    )
    
    # Charger les poids si disponible
    checkpoint_path = 'models/checkpoints/best_model.pt'
    if os.path.exists(checkpoint_path):
        print(f"📥 Chargement du modèle entraîné: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"   Epoch: {checkpoint['epoch']}")
        print(f"   Loss: {checkpoint['loss']:.4f}")
    else:
        print("⚠️  Pas de modèle entraîné trouvé, utilisation d'un modèle aléatoire")
    
    model.to(device)
    model.eval()
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"   Paramètres totaux: {total_params:,}")
    print()
    
    # Test de génération
    print("=" * 70)
    print("TEST 1: Génération Simple")
    print("=" * 70)
    print()
    
    with torch.no_grad():
        generated = model.generate(
            batch_size=3,
            seq_length=50,
            temperature=1.0,
            device=device
        )
    
    for i, tokens in enumerate(generated):
        text = tokenizer.decode(tokens.cpu().tolist())
        print(f"Échantillon {i+1}:")
        print(f"  {text}")
        print()
    
    # Test avec différentes températures
    print("=" * 70)
    print("TEST 2: Impact de la Température")
    print("=" * 70)
    print()
    
    temperatures = [0.5, 1.0, 1.5]
    
    for temp in temperatures:
        print(f"Température = {temp}")
        with torch.no_grad():
            generated = model.generate(
                batch_size=1,
                seq_length=40,
                temperature=temp,
                device=device
            )
        
        text = tokenizer.decode(generated[0].cpu().tolist())
        print(f"  {text}")
        print()
    
    # Test avec différentes longueurs
    print("=" * 70)
    print("TEST 3: Différentes Longueurs")
    print("=" * 70)
    print()
    
    lengths = [20, 40, 60]
    
    for length in lengths:
        print(f"Longueur = {length}")
        with torch.no_grad():
            generated = model.generate(
                batch_size=1,
                seq_length=length,
                temperature=1.0,
                device=device
            )
        
        text = tokenizer.decode(generated[0].cpu().tolist())
        print(f"  {text}")
        print()
    
    # Informations sur le processus de diffusion
    print("=" * 70)
    print("INFORMATIONS SUR LE PROCESSUS DE DIFFUSION")
    print("=" * 70)
    print()
    print(f"Nombre de timesteps: {model.num_timesteps}")
    print(f"Schedule de bruit: Cosine")
    print(f"Beta min: {model.betas.min():.6f}")
    print(f"Beta max: {model.betas.max():.6f}")
    print()
    
    # Visualisation du schedule
    print("Schedule des betas (premiers et derniers):")
    print(f"  t=0:    beta={model.betas[0]:.6f}, alpha_cumprod={model.alphas_cumprod[0]:.6f}")
    print(f"  t=100:  beta={model.betas[100]:.6f}, alpha_cumprod={model.alphas_cumprod[100]:.6f}")
    print(f"  t=500:  beta={model.betas[500]:.6f}, alpha_cumprod={model.alphas_cumprod[500]:.6f}")
    print(f"  t=999:  beta={model.betas[999]:.6f}, alpha_cumprod={model.alphas_cumprod[999]:.6f}")
    print()
    
    print("=" * 70)
    print("DÉMONSTRATION TERMINÉE")
    print("=" * 70)
    print()
    print("💡 Conseils:")
    print("  - Pour de meilleurs résultats, entraînez le modèle sur un corpus plus large")
    print("  - Augmentez la taille du modèle (d_model, num_layers) pour plus de capacité")
    print("  - Utilisez un GPU pour l'entraînement et la génération plus rapide")
    print()


if __name__ == '__main__':
    demo_model()
