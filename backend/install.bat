@echo off
echo ============================================================
echo   Installation Simplifiee - Text Diffusion
echo ============================================================
echo.

echo [1/5] Verification de Python...
python --version >nul 2>&1
if errorlevel 1 (
    echo [ERREUR] Python n'est pas installe
    echo Telechargez Python depuis: https://www.python.org/downloads/
    pause
    exit /b 1
)
python --version

echo.
echo [2/5] Creation de l'environnement virtuel...
if exist venv (
    echo Environnement virtuel existe deja
) else (
    python -m venv venv
    echo Environnement virtuel cree
)

echo.
echo [3/5] Activation de l'environnement virtuel...
call venv\Scripts\activate.bat

echo.
echo [4/5] Mise a jour de pip...
python -m pip install --upgrade pip

echo.
echo [5/5] Installation des dependances...
echo Installation de PyTorch (version CPU)...
pip install torch --index-url https://download.pytorch.org/whl/cpu

echo Installation des autres packages...
pip install numpy Flask Flask-CORS tqdm

echo.
echo ============================================================
echo   Verification de l'installation
echo ============================================================
echo.

python -c "import torch; print(f'PyTorch: {torch.__version__}')" 2>nul
if errorlevel 1 (
    echo [ATTENTION] PyTorch n'a pas ete installe correctement
) else (
    echo [OK] PyTorch installe
)

python -c "import flask; print(f'Flask: {flask.__version__}')" 2>nul
if errorlevel 1 (
    echo [ATTENTION] Flask n'a pas ete installe correctement
) else (
    echo [OK] Flask installe
)

python -c "import flask_cors" 2>nul
if errorlevel 1 (
    echo [ATTENTION] Flask-CORS n'a pas ete installe correctement
) else (
    echo [OK] Flask-CORS installe
)

python -c "import numpy; print(f'NumPy: {numpy.__version__}')" 2>nul
if errorlevel 1 (
    echo [ATTENTION] NumPy n'a pas ete installe correctement
) else (
    echo [OK] NumPy installe
)

echo.
echo ============================================================
echo   Installation terminee !
echo ============================================================
echo.
echo Prochaines etapes:
echo 1. Entrainer le modele: python train_model.py
echo 2. Lancer le serveur: python app.py
echo.
pause
