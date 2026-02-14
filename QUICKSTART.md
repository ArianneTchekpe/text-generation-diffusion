# 🚀 Démarrage Rapide - Text Diffusion

## Installation en 3 Minutes

### Méthode Automatique (Recommandée)

#### Windows
```cmd
cd backend
install.bat
```

#### Linux/Mac
```bash
cd backend
chmod +x install.sh
./install.sh
```

### Méthode Manuelle

#### Étape 1 : Backend

```bash
cd backend

# Créer l'environnement virtuel
python -m venv venv

# Activer l'environnement
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate

# Installer PyTorch (CPU)
pip install torch --index-url https://download.pytorch.org/whl/cpu

# Installer les autres dépendances
pip install numpy Flask Flask-CORS tqdm
```

#### Étape 2 : Entraîner le Modèle

```bash
python train_model.py
```

Cela prend environ 5-10 minutes selon votre machine.

#### Étape 3 : Démarrer le Backend

```bash
python app.py
```

Le serveur démarre sur `http://localhost:5000`

#### Étape 4 : Frontend (Nouveau Terminal)

```bash
cd frontend

# Installer les dépendances Node.js
npm install

# Démarrer le serveur de développement
npm start
```

Le frontend s'ouvre sur `http://localhost:3000`

---

## Test Rapide (Sans Interface)

Vous pouvez tester le modèle directement sans le frontend :

```bash
cd backend
source venv/bin/activate  # ou venv\Scripts\activate sur Windows
python demo.py
```

---

## Commandes Essentielles

### Backend

```bash
# Activer l'environnement
source venv/bin/activate  # Linux/Mac
venv\Scripts\activate     # Windows

# Entraîner le modèle
python train_model.py

# Démarrer le serveur API
python app.py

# Tester le modèle
python demo.py
```

### Frontend

```bash
# Installer les dépendances
npm install

# Démarrer en mode développement
npm start

# Build pour production
npm run build
```

---

## Vérification de l'Installation

### Test des imports Python

```python
import torch
import numpy
import flask
import flask_cors
import tqdm

print("✓ Toutes les dépendances sont installées!")
```

### Test du serveur backend

Visitez : `http://localhost:5000/api/health`

Vous devriez voir :
```json
{
  "status": "healthy",
  "device": "cpu",
  "model_loaded": true
}
```

---

## Utilisation

1. **Ouvrez votre navigateur** sur `http://localhost:3000`

2. **Configurez les paramètres** :
   - Number of Samples : 1-5
   - Sequence Length : 20-64
   - Temperature : 0.1-2.0
   - ☑ Show Diffusion Steps (optionnel)

3. **Cliquez sur "Generate Text"**

4. **Visualisez les résultats** !

---

## Dépannage Rapide

### Erreur : "Could not find torch"

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

### Erreur : "Port 5000 already in use"

Modifiez le port dans `backend/app.py` :
```python
app.run(host='0.0.0.0', port=5001, debug=True)
```

### Erreur : "react-scripts not found"

```bash
cd frontend
rm -rf node_modules package-lock.json
npm install
```

### Pour plus de détails

Consultez `TROUBLESHOOTING.md`

---

## Structure du Projet

```
text-diffusion-project/
├── backend/
│   ├── app.py              # Serveur Flask
│   ├── train_model.py      # Entraînement
│   ├── demo.py             # Tests
│   ├── install.sh/.bat     # Installation auto
│   └── models/             # Modèles entraînés
├── frontend/
│   ├── src/
│   │   ├── App.jsx         # Application principale
│   │   └── components/     # Composants React
│   └── package.json
└── README.md
```

---

## Configuration Minimale

- **Python** : 3.8+
- **Node.js** : 14+
- **RAM** : 4 GB minimum
- **Espace** : 2 GB

---

## Prochaines Étapes

✅ Installation terminée  
✅ Modèle entraîné  
✅ Serveurs démarrés  

Maintenant :
1. Expérimentez avec différentes températures
2. Essayez la visualisation des étapes de diffusion
3. Consultez le code pour comprendre l'architecture
4. Modifiez le corpus dans `train_model.py` pour personnaliser

---

Bon coding ! 🎉
