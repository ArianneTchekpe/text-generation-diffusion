# 🆕 MISE À JOUR IMPORTANTE : Support des Prompts !

## ⚡ Nouveau : Génération Guidée par Prompts

Le projet inclut maintenant **DEUX versions** du modèle :

### Version 1 (Original) - Génération Aléatoire
- ✅ Génération à partir de bruit aléatoire pur
- ✅ Aucun contrôle sur le contenu
- ✅ Plus simple, moins de paramètres (~890K)
- ✅ **Actuellement activé par défaut**

### Version 2 (Nouveau) - Avec Prompts
- ✅ Génération guidée par prompt textuel
- ✅ Contrôle du contenu et du thème
- ✅ Architecture avec cross-attention (~1.2M paramètres)
- ✅ Rétro-compatible (fonctionne aussi sans prompt)

---

## 🚀 Démarrage Rapide

### Installation (comme avant)

```bash
cd backend
# Windows: install.bat
# Linux/Mac: ./install.sh

python train_model.py
python app.py
```

```bash
cd frontend
npm install
npm start
```

**L'application fonctionne déjà avec le modèle V1 !**

---

## 🎯 Activer les Prompts (V2)

### Option 1 : Migration Automatique (Recommandé)

```bash
cd backend

# Windows
migrate_to_v2.bat

# Linux/Mac
chmod +x migrate_to_v2.sh
./migrate_to_v2.sh
```

Ce script va :
1. ✅ Sauvegarder V1
2. ✅ Activer V2
3. ✅ Réentraîner le modèle

### Option 2 : Migration Manuelle

```bash
cd backend

# Sauvegarder V1
cp text_diffusion_model.py text_diffusion_model_v1.py

# Activer V2
cp text_diffusion_model_v2.py text_diffusion_model.py

# Réentraîner
python train_model.py
```

---

## 📖 Utilisation des Prompts

### Dans l'Interface Web

1. Lancez l'application (V1 ou V2)
2. Dans le panneau de gauche, vous verrez un champ **"Prompt (Optional)"**
3. Entrez votre texte :

**Exemples de prompts :**
```
"Machine learning and neural networks"
"The future of artificial intelligence"
"Deep learning transforms technology"
"Natural language processing enables"
```

4. Cliquez "Generate Text"

### Via l'API

```python
import requests

# Avec prompt (V2 uniquement)
response = requests.post('http://localhost:5000/api/generate', json={
    "num_samples": 3,
    "length": 50,
    "temperature": 1.0,
    "prompt": "Artificial intelligence"
})

# Sans prompt (V1 et V2)
response = requests.post('http://localhost:5000/api/generate', json={
    "num_samples": 3,
    "length": 50,
    "temperature": 1.0
})
```

---

## 🔄 Changer de Version

### Passer à V2 (avec prompts)
```bash
cp text_diffusion_model_v2.py text_diffusion_model.py
python train_model.py
```

### Revenir à V1 (sans prompts)
```bash
cp text_diffusion_model_v1.py text_diffusion_model.py
python train_model.py
```

---

## 📊 Comparaison des Versions

| Fonctionnalité | V1 | V2 |
|---------------|----|----|
| Génération aléatoire | ✅ | ✅ |
| Génération avec prompt | ❌ | ✅ |
| Paramètres du modèle | 890K | 1.2M |
| Vitesse de génération | Rapide | Moyen |
| Contrôle du contenu | ❌ | ✅ |
| Complexité | Simple | Moyenne |

---

## 💡 Quand utiliser quelle version ?

### Utilisez V1 si :
- Vous voulez de la génération rapide
- Vous explorez les capacités du modèle
- Vous avez des ressources limitées
- Vous débutez avec les modèles de diffusion

### Utilisez V2 si :
- Vous voulez contrôler le contenu
- Vous générez du texte thématique
- Vous avez besoin de cohérence
- Vous voulez expérimenter avec les prompts

---

## 🎓 Architecture Technique

### V1 : Diffusion Pure
```
Random Noise → Denoising (1000 steps) → Text
```

### V2 : Diffusion Conditionnée
```
Prompt → Encoder → Conditioning
                        ↓
Random Noise → Denoising (cross-attention) → Text
```

---

## 📁 Structure des Fichiers

```
backend/
├── text_diffusion_model.py        # Modèle actif (V1 ou V2)
├── text_diffusion_model_v2.py     # Version avec prompts
├── app.py                          # API (compatible V1 et V2)
├── train_model.py                  # Entraînement
├── migrate_to_v2.sh/.bat          # Script de migration
└── models/
    └── checkpoints/                # Modèles entraînés

frontend/
├── src/
│   ├── components/
│   │   └── GenerationControls.jsx  # Avec champ prompt
│   └── ...
```

---

## 🔧 Configuration

### Ajuster la force du prompt (V2 uniquement)

Dans `text_diffusion_model.py` (V2), ligne ~90 :

```python
# Plus fort = plus fidèle au prompt
prompt_scale = 1.5  # Valeur par défaut: 1.0

x = x + prompt_scale * self.dropout2(x2)
```

---

## 📚 Documentation Complète

- **PROMPT_GUIDE.md** - Guide complet sur les prompts
- **README.md** - Documentation générale (original)
- **QUICKSTART.md** - Démarrage rapide
- **TROUBLESHOOTING.md** - Solutions aux problèmes

---

## ❓ FAQ

### Q: Dois-je migrer vers V2 ?
**R:** Non, c'est optionnel. V1 fonctionne parfaitement pour la génération aléatoire.

### Q: Puis-je utiliser les deux ?
**R:** Oui ! Gardez les deux fichiers et changez quand vous voulez.

### Q: V2 nécessite-t-il plus de ressources ?
**R:** Oui, ~40% plus de mémoire et 20% plus lent pour la génération.

### Q: Les prompts fonctionnent-ils avec le modèle V1 ?
**R:** Non, vous devez migrer vers V2 et réentraîner.

### Q: Puis-je utiliser mes propres prompts ?
**R:** Oui ! Tout texte fonctionne. Courte (3-10 mots) est optimal.

---

## 🚀 Prochaines Étapes

1. ✅ **Testez V1** pour comprendre la base
2. ✅ **Migrez vers V2** pour les prompts
3. ✅ **Expérimentez** avec différents prompts
4. ✅ **Comparez** les résultats V1 vs V2

---

## 🎉 Résumé

**Maintenant disponible :**
- ✅ Interface avec champ de prompt
- ✅ Modèle V2 avec cross-attention
- ✅ API étendue pour prompts
- ✅ Scripts de migration automatique
- ✅ Documentation complète

**Le système est rétro-compatible et vous pouvez choisir votre version !**

---

Pour plus de détails, consultez **PROMPT_GUIDE.md**
