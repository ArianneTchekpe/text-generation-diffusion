#!/bin/bash

echo "╔════════════════════════════════════════════════════════════╗"
echo "║  Text Diffusion - Démarrage du Système                    ║"
echo "╚════════════════════════════════════════════════════════════╝"
echo ""

# Couleurs
GREEN='\033[0;32m'
BLUE='\033[0;34m'
RED='\033[0;31m'
NC='\033[0m' # No Color

# Vérifier si Python est installé
if ! command -v python3 &> /dev/null; then
    echo -e "${RED}❌ Python3 n'est pas installé${NC}"
    exit 1
fi

# Vérifier si Node.js est installé
if ! command -v node &> /dev/null; then
    echo -e "${RED}❌ Node.js n'est pas installé${NC}"
    exit 1
fi

echo -e "${BLUE}📦 Vérification des dépendances...${NC}"

# Backend
cd backend

if [ ! -d "venv" ]; then
    echo -e "${BLUE}Création de l'environnement virtuel Python...${NC}"
    python3 -m venv venv
fi

echo -e "${BLUE}Activation de l'environnement virtuel...${NC}"
source venv/bin/activate

if [ ! -f "venv/installed" ]; then
    echo -e "${BLUE}Installation des dépendances Python...${NC}"
    pip install -r requirements.txt
    touch venv/installed
fi

# Vérifier si le modèle est entraîné
if [ ! -f "models/checkpoints/best_model.pt" ]; then
    echo -e "${RED}⚠️  Modèle non entraîné${NC}"
    echo -e "${BLUE}Lancement de l'entraînement...${NC}"
    python train_model.py
fi

echo -e "${GREEN}✓ Backend prêt${NC}"

# Frontend
cd ../frontend

if [ ! -d "node_modules" ]; then
    echo -e "${BLUE}Installation des dépendances Node.js...${NC}"
    npm install
fi

echo -e "${GREEN}✓ Frontend prêt${NC}"

# Démarrage
echo ""
echo -e "${GREEN}╔════════════════════════════════════════════════════════════╗${NC}"
echo -e "${GREEN}║  Démarrage des serveurs...                                ║${NC}"
echo -e "${GREEN}╚════════════════════════════════════════════════════════════╝${NC}"
echo ""

cd ../backend
source venv/bin/activate

echo -e "${BLUE}🚀 Backend Flask : http://localhost:5000${NC}"
python app.py &
BACKEND_PID=$!

cd ../frontend
echo -e "${BLUE}🚀 Frontend React : http://localhost:3000${NC}"
npm start &
FRONTEND_PID=$!

echo ""
echo -e "${GREEN}✓ Système démarré avec succès !${NC}"
echo ""
echo "Appuyez sur Ctrl+C pour arrêter les serveurs"

# Attendre et nettoyer à l'arrêt
trap "kill $BACKEND_PID $FRONTEND_PID; exit" INT TERM
wait
