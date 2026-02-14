#!/bin/bash

GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
NC='\033[0m'

echo "============================================================"
echo "  Migration vers Modèle V2 avec Prompts"
echo "============================================================"
echo ""

echo "Ce script va:"
echo "1. Sauvegarder le modèle actuel (V1)"
echo "2. Activer le nouveau modèle avec support de prompts (V2)"
echo "3. Réentraîner le modèle"
echo ""
echo -e "${YELLOW}ATTENTION: L'entraînement peut prendre 5-10 minutes${NC}"
echo ""
read -p "Continuer? (y/n) " -n 1 -r
echo ""

if [[ ! $REPLY =~ ^[Yy]$ ]]; then
    echo "Migration annulée"
    exit 1
fi

echo ""
echo -e "${BLUE}[1/4] Sauvegarde du modèle V1...${NC}"
if [ -f "text_diffusion_model.py" ]; then
    cp text_diffusion_model.py text_diffusion_model_v1_backup.py
    echo -e "${GREEN}Sauvegarde créée: text_diffusion_model_v1_backup.py${NC}"
else
    echo "Aucun modèle V1 trouvé"
fi

echo ""
echo -e "${BLUE}[2/4] Activation du modèle V2...${NC}"
if [ -f "text_diffusion_model_v2.py" ]; then
    cp text_diffusion_model_v2.py text_diffusion_model.py
    echo -e "${GREEN}Modèle V2 activé${NC}"
else
    echo -e "${YELLOW}ERREUR: text_diffusion_model_v2.py non trouvé!${NC}"
    exit 1
fi

echo ""
echo -e "${BLUE}[3/4] Nettoyage des anciens modèles entraînés...${NC}"
if [ -d "models/checkpoints" ]; then
    rm -rf models/checkpoints
    echo -e "${GREEN}Anciens checkpoints supprimés${NC}"
fi

echo ""
echo -e "${BLUE}[4/4] Entraînement du nouveau modèle...${NC}"
source venv/bin/activate
python train_model.py

echo ""
echo "============================================================"
echo "  Migration terminée!"
echo "============================================================"
echo ""
echo "Le modèle V2 avec support de prompts est maintenant actif."
echo ""
echo "Pour utiliser:"
echo "1. Lancez le serveur: python app.py"
echo "2. Ouvrez l'interface web"
echo "3. Entrez un prompt dans le nouveau champ"
echo ""
echo "Pour revenir à V1:"
echo "  cp text_diffusion_model_v1_backup.py text_diffusion_model.py"
echo ""
