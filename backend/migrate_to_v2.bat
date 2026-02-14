@echo off
echo ============================================================
echo   Migration vers Modele V2 avec Prompts
echo ============================================================
echo.

echo Ce script va:
echo 1. Sauvegarder le modele actuel (V1)
echo 2. Activer le nouveau modele avec support de prompts (V2)
echo 3. Reentrainer le modele
echo.
echo ATTENTION: L'entrainement peut prendre 5-10 minutes
echo.
pause

echo.
echo [1/4] Sauvegarde du modele V1...
if exist text_diffusion_model.py (
    copy text_diffusion_model.py text_diffusion_model_v1_backup.py
    echo Sauvegarde creee: text_diffusion_model_v1_backup.py
) else (
    echo Aucun modele V1 trouve
)

echo.
echo [2/4] Activation du modele V2...
if exist text_diffusion_model_v2.py (
    copy text_diffusion_model_v2.py text_diffusion_model.py
    echo Modele V2 active
) else (
    echo ERREUR: text_diffusion_model_v2.py non trouve!
    pause
    exit /b 1
)

echo.
echo [3/4] Nettoyage des anciens modeles entraines...
if exist models\checkpoints (
    rmdir /s /q models\checkpoints
    echo Anciens checkpoints supprimes
)

echo.
echo [4/4] Entrainement du nouveau modele...
call venv\Scripts\activate.bat
python train_model.py

echo.
echo ============================================================
echo   Migration terminee!
echo ============================================================
echo.
echo Le modele V2 avec support de prompts est maintenant actif.
echo.
echo Pour utiliser:
echo 1. Lancez le serveur: python app.py
echo 2. Ouvrez l'interface web
echo 3. Entrez un prompt dans le nouveau champ
echo.
echo Pour revenir a V1:
echo   copy text_diffusion_model_v1_backup.py text_diffusion_model.py
echo.
pause
