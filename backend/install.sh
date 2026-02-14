#!/bin/bash

echo "============================================================"
echo "  Installation Simplifiée - Text Diffusion"
echo "============================================================"
echo ""

# Couleurs
GREEN='\033[0;32m'
BLUE='\033[0;34m'
RED='\033[0;31m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Vérifier Python
echo -e "${BLUE}[1/5] Vérification de Python...${NC}"
if ! command -v python3 &> /dev/null; then
    echo -e "${RED}[ERREUR] Python3 n'est pas installé${NC}"
    echo "Installez Python depuis: https://www.python.org/downloads/"
    exit 1
fi
python3 --version

# Créer environnement virtuel
echo ""
echo -e "${BLUE}[2/5] Création de l'environnement virtuel...${NC}"
if [ -d "venv" ]; then
    echo -e "${YELLOW}Environnement virtuel existe déjà${NC}"
else
    python3 -m venv venv
    echo -e "${GREEN}Environnement virtuel créé${NC}"
fi

# Activer environnement
echo ""
echo -e "${BLUE}[3/5] Activation de l'environnement virtuel...${NC}"
source venv/bin/activate

# Mettre à jour pip
echo ""
echo -e "${BLUE}[4/5] Mise à jour de pip...${NC}"
python -m pip install --upgrade pip

# Installer dépendances
echo ""
echo -e "${BLUE}[5/5] Installation des dépendances...${NC}"
echo "Installation de PyTorch (version CPU)..."
pip install torch --index-url https://download.pytorch.org/whl/cpu

echo "Installation des autres packages..."
pip install numpy Flask Flask-CORS tqdm

# Vérification
echo ""
echo "============================================================"
echo "  Vérification de l'installation"
echo "============================================================"
echo ""

if python -c "import torch" 2>/dev/null; then
    VERSION=$(python -c "import torch; print(torch.__version__)")
    echo -e "${GREEN}[OK] PyTorch $VERSION installé${NC}"
else
    echo -e "${RED}[ATTENTION] PyTorch n'a pas été installé correctement${NC}"
fi

if python -c "import flask" 2>/dev/null; then
    VERSION=$(python -c "import flask; print(flask.__version__)")
    echo -e "${GREEN}[OK] Flask $VERSION installé${NC}"
else
    echo -e "${RED}[ATTENTION] Flask n'a pas été installé correctement${NC}"
fi

if python -c "import flask_cors" 2>/dev/null; then
    echo -e "${GREEN}[OK] Flask-CORS installé${NC}"
else
    echo -e "${RED}[ATTENTION] Flask-CORS n'a pas été installé correctement${NC}"
fi

if python -c "import numpy" 2>/dev/null; then
    VERSION=$(python -c "import numpy; print(numpy.__version__)")
    echo -e "${GREEN}[OK] NumPy $VERSION installé${NC}"
else
    echo -e "${RED}[ATTENTION] NumPy n'a pas été installé correctement${NC}"
fi

echo ""
echo "============================================================"
echo "  Installation terminée !"
echo "============================================================"
echo ""
echo "Prochaines étapes:"
echo "1. Entraîner le modèle: python train_model.py"
echo "2. Lancer le serveur: python app.py"
echo ""
