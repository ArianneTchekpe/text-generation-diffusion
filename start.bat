@echo off
echo ============================================================
echo   Text Diffusion - Demarrage du Systeme
echo ============================================================
echo.

REM Verifier Python
python --version >nul 2>&1
if errorlevel 1 (
    echo [ERREUR] Python n'est pas installe
    pause
    exit /b 1
)

REM Verifier Node.js
node --version >nul 2>&1
if errorlevel 1 (
    echo [ERREUR] Node.js n'est pas installe
    pause
    exit /b 1
)

echo [INFO] Verification des dependances...

REM Backend
cd backend

if not exist "venv" (
    echo [INFO] Creation de l'environnement virtuel Python...
    python -m venv venv
)

echo [INFO] Activation de l'environnement virtuel...
call venv\Scripts\activate.bat

if not exist "venv\installed" (
    echo [INFO] Installation des dependances Python...
    pip install -r requirements.txt
    echo. > venv\installed
)

REM Verifier si le modele est entraine
if not exist "models\checkpoints\best_model.pt" (
    echo [ATTENTION] Modele non entraine
    echo [INFO] Lancement de l'entrainement...
    python train_model.py
)

echo [OK] Backend pret

REM Frontend
cd ..\frontend

if not exist "node_modules" (
    echo [INFO] Installation des dependances Node.js...
    call npm install
)

echo [OK] Frontend pret

REM Demarrage
echo.
echo ============================================================
echo   Demarrage des serveurs...
echo ============================================================
echo.

cd ..\backend
call venv\Scripts\activate.bat

echo [INFO] Backend Flask : http://localhost:5000
start "Backend Flask" cmd /k python app.py

cd ..\frontend
echo [INFO] Frontend React : http://localhost:3000
start "Frontend React" cmd /k npm start

echo.
echo [OK] Systeme demarre avec succes !
echo.
echo Fermez les fenetres pour arreter les serveurs
pause
