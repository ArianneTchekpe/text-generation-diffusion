# Text Generation by Diffusion Models

![Project Banner](https://img.shields.io/badge/Master%201-IA-blue)
![Python](https://img.shields.io/badge/Python-3.8%2B-green)
![React](https://img.shields.io/badge/React-18.2-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.1-orange)

Projet Master 1 IA - Génération de texte utilisant des modèles de diffusion

## 📋 Table des Matières

- [Description](#description)
- [Architecture](#architecture)
- [Installation](#installation)
- [Utilisation](#utilisation)
- [Modèle de Diffusion](#modèle-de-diffusion)
- [API Documentation](#api-documentation)
- [Structure du Projet](#structure-du-projet)
- [Technologies](#technologies)
- [Développement](#développement)
- [Auteur](#auteur)

## 🎯 Description

Ce projet implémente un modèle de diffusion pour la génération de texte, inspiré par les succès des modèles de diffusion en génération d'images (Stable Diffusion, DALL-E). Le système utilise un processus de diffusion dans l'espace des embeddings pour générer du texte cohérent.

### Caractéristiques principales

- **Modèle de diffusion adapté au texte** : Utilise un processus de diffusion dans l'espace continu des embeddings
- **Architecture Transformer** : Blocs transformer avec conditionnement temporel
- **Interface interactive** : Frontend React moderne avec visualisation du processus de diffusion
- **API REST** : Backend Flask pour servir le modèle
- **Visualisation du processus** : Affichage des étapes intermédiaires de débruitage

## 🏗️ Architecture

### Backend (Python/PyTorch)

```
┌─────────────────────────────────────┐
│    Text Diffusion Model             │
│  ┌─────────────────────────────┐   │
│  │  Token Embeddings           │   │
│  └──────────┬──────────────────┘   │
│             │                       │
│  ┌──────────▼──────────────────┐   │
│  │  Positional Encoding        │   │
│  └──────────┬──────────────────┘   │
│             │                       │
│  ┌──────────▼──────────────────┐   │
│  │  Transformer Blocks (x6)    │   │
│  │  - Multi-head Attention     │   │
│  │  - Time Conditioning        │   │
│  │  - Feed Forward             │   │
│  └──────────┬──────────────────┘   │
│             │                       │
│  ┌──────────▼──────────────────┐   │
│  │  Output Projection          │   │
│  └──────────┬──────────────────┘   │
│             │                       │
│         Logits/Tokens               │
└─────────────────────────────────────┘
```

### Frontend (React)

- **GenerationControls** : Contrôles pour les paramètres de génération
- **TextDisplay** : Affichage des textes générés
- **DiffusionVisualizer** : Visualisation des étapes de diffusion
- **ModelInfo** : Informations sur le modèle

## 📦 Installation

### Prérequis

- Python 3.8+
- Node.js 14+
- npm ou yarn

### Backend

```bash
cd backend

# Créer un environnement virtuel
python -m venv venv
source venv/bin/activate  # Sur Windows: venv\Scripts\activate

# Installer les dépendances
pip install -r requirements.txt

# Entraîner le modèle
python train_model.py
```

### Frontend

```bash
cd frontend

# Installer les dépendances
npm install

# Lancer le serveur de développement
npm start
```

## 🚀 Utilisation

### 1. Démarrer le Backend

```bash
cd backend
source venv/bin/activate
python app.py
```

Le serveur Flask démarre sur `http://localhost:5000`

### 2. Démarrer le Frontend

```bash
cd frontend
npm start
```

L'application React s'ouvre sur `http://localhost:3000`

### 3. Générer du Texte

1. Ajustez les paramètres :
   - **Number of Samples** : Nombre de textes à générer (1-5)
   - **Sequence Length** : Longueur du texte (20-64 caractères)
   - **Temperature** : Contrôle la diversité (0.1-2.0)
   - **Show Diffusion Steps** : Visualiser le processus de débruitage

2. Cliquez sur "Generate Text"

3. Visualisez les résultats et les étapes intermédiaires

## 🧠 Modèle de Diffusion

### Processus Forward (Ajout de bruit)

À chaque timestep t, on ajoute du bruit gaussien aux embeddings :

```
x_t = √(α̅_t) * x_0 + √(1 - α̅_t) * ε
```

où :
- `x_0` : embedding original
- `x_t` : embedding bruité au timestep t
- `α̅_t` : produit cumulé des alphas (schedule de diffusion)
- `ε` : bruit gaussien

### Processus Reverse (Débruitage)

Le modèle apprend à prédire le texte original à partir d'embeddings bruités :

```
x_{t-1} = (1/√α_t) * (x_t - (β_t/√(1-α̅_t)) * (x_t - predicted_emb)) + √β_t * z
```

### Architecture du Modèle

- **Embedding Layer** : Convertit les tokens en vecteurs continus
- **Positional Encoding** : Encode la position dans la séquence
- **Time Embedding** : Encode le timestep de diffusion
- **Transformer Blocks** : 6 blocs avec attention multi-têtes et conditionnement temporel
- **Output Layer** : Projection vers le vocabulaire

### Hyperparamètres

- `d_model` : 128 (dimension des embeddings)
- `nhead` : 4 (nombre de têtes d'attention)
- `num_layers` : 4 (nombre de blocs transformer)
- `num_timesteps` : 1000 (étapes de diffusion)
- `beta_schedule` : cosine

## 📡 API Documentation

### `POST /api/generate`

Génère du texte avec le modèle de diffusion.

**Request Body:**
```json
{
  "num_samples": 1,
  "length": 50,
  "temperature": 1.0,
  "return_steps": false
}
```

**Response:**
```json
{
  "texts": ["Generated text..."],
  "parameters": {
    "num_samples": 1,
    "length": 50,
    "temperature": 1.0
  },
  "intermediate_steps": [...]  // Si return_steps=true
}
```

### `GET /api/model-info`

Retourne les informations sur le modèle.

**Response:**
```json
{
  "vocab_size": 75,
  "model_params": 892928,
  "d_model": 128,
  "num_layers": 4,
  "max_seq_length": 64,
  "num_timesteps": 1000,
  "device": "cpu"
}
```

### `GET /api/health`

Health check du serveur.

**Response:**
```json
{
  "status": "healthy",
  "device": "cpu",
  "model_loaded": true
}
```

## 📁 Structure du Projet

```
text-diffusion-project/
├── backend/
│   ├── app.py                      # API Flask
│   ├── text_diffusion_model.py     # Modèle de diffusion
│   ├── train_model.py              # Script d'entraînement
│   ├── requirements.txt            # Dépendances Python
│   └── models/
│       ├── checkpoints/            # Checkpoints du modèle
│       └── tokenizer.json          # Tokenizer
├── frontend/
│   ├── public/
│   │   └── index.html
│   ├── src/
│   │   ├── App.jsx                 # Composant principal
│   │   ├── App.css
│   │   ├── index.js
│   │   ├── index.css
│   │   ├── components/
│   │   │   ├── GenerationControls.jsx
│   │   │   ├── GenerationControls.css
│   │   │   ├── TextDisplay.jsx
│   │   │   ├── TextDisplay.css
│   │   │   ├── DiffusionVisualizer.jsx
│   │   │   ├── DiffusionVisualizer.css
│   │   │   ├── ModelInfo.jsx
│   │   │   └── ModelInfo.css
│   │   └── services/
│   │       └── api.js              # Client API
│   └── package.json
└── README.md
```

## 🛠️ Technologies

### Backend
- **PyTorch** : Framework de deep learning
- **Flask** : Framework web Python
- **Flask-CORS** : Gestion CORS
- **NumPy** : Calculs numériques
- **tqdm** : Barres de progression

### Frontend
- **React** : Bibliothèque UI
- **CSS3** : Styling moderne avec animations
- **Fetch API** : Communication avec le backend

## 👨‍💻 Développement

### Entraîner le Modèle

Le modèle s'entraîne sur un corpus de phrases d'exemple. Pour utiliser votre propre corpus :

1. Modifiez la fonction `create_sample_corpus()` dans `train_model.py`
2. Ajoutez vos textes
3. Lancez l'entraînement :

```bash
python train_model.py
```

### Ajuster l'Architecture

Modifiez les hyperparamètres dans `train_model.py` :

```python
model = TextDiffusionModel(
    vocab_size=tokenizer.vocab_size,
    d_model=256,           # Augmenter pour plus de capacité
    nhead=8,               # Plus de têtes d'attention
    num_layers=8,          # Plus de couches
    dim_feedforward=1024,  # Dimension du FFN
    max_seq_length=128,    # Séquences plus longues
    dropout=0.1
)
```

### Mode Debug

Pour activer le mode debug Flask :

```python
app.run(host='0.0.0.0', port=5000, debug=True)
```

## 📊 Résultats Attendus

Après entraînement sur le corpus d'exemple, le modèle devrait générer du texte cohérent sur des thèmes similaires aux phrases d'entraînement :

- Technologie et IA
- Sciences et apprentissage
- Descriptions générales

**Note** : Avec un corpus limité, la qualité sera modeste. Pour de meilleurs résultats :
- Utilisez un corpus plus large (10K+ phrases)
- Augmentez la taille du modèle
- Entraînez plus longtemps (100+ epochs)

## 🎓 Concepts Clés

### Diffusion Models
Les modèles de diffusion apprennent à générer des données en inversant un processus de corruption graduel. Ils ont révolutionné la génération d'images et sont maintenant appliqués au texte.

### Embeddings Continus
Contrairement au texte discret, les embeddings permettent un processus de diffusion continu, essentiel pour l'application des techniques de diffusion.

### Schedule de Bruit
Le schedule cosine contrôle comment le bruit est ajouté/retiré à chaque timestep, crucial pour la qualité de génération.

## 🔮 Améliorations Futures

- [ ] Support de corpus plus larges
- [ ] Conditional generation (génération conditionnée par prompt)
- [ ] Modèle pré-entraîné téléchargeable
- [ ] Support GPU automatique
- [ ] Export/import de modèles
- [ ] Métriques de qualité (perplexité, diversité)
- [ ] Interface pour uploader son propre corpus

## 📝 Références

- **Diffusion-LM** : [Diffusion-LM Improves Controllable Text Generation](https://arxiv.org/abs/2205.14217)
- **DDPM** : [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239)
- **Transformers** : [Attention Is All You Need](https://arxiv.org/abs/1706.03762)

## 👤 Auteur

Projet réalisé dans le cadre du Master 1 Intelligence Artificielle

---

**Note** : Ce projet est à but éducatif pour comprendre les modèles de diffusion appliqués au texte.
