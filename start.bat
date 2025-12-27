@echo off
chcp 65001 >nul
color 0A
title Deep Learning Homework 2 - Launcher

:MENU
cls
echo ================================================================
echo        Deep Learning Homework 2 - Quick Launcher              
echo        Student: NE6141050 Zhengmo_G                           
echo ================================================================
echo.
echo [Environment Check]
python --version 2>nul
if errorlevel 1 (
    echo X Python not installed or not in PATH
    echo.
    pause
    exit
) else (
    echo OK Python installed
)

nvidia-smi >nul 2>&1
if errorlevel 1 (
    echo ! NVIDIA GPU driver not detected
) else (
    echo OK CUDA GPU available
)

REM Check if virtual environment exists and torch is installed
if exist ".venv\Scripts\activate.bat" (
    call .venv\Scripts\activate.bat
    python -c "import torch" 2>nul
    if errorlevel 1 (
        echo ! Virtual environment activated, but PyTorch not installed
        echo * Please select option [5] or [6] to install dependencies
    ) else (
        echo OK Virtual environment activated + PyTorch installed
    )
) else (
    echo ! Virtual environment does not exist
    echo * Please select option [5] or [6] to install dependencies
)
echo.
echo ================================================================
echo.
echo  Select task to execute:
echo.
echo  [1] Task 1 - Train Faster R-CNN (VOC 2007)
echo  [2] Task 1 - Launch Faster R-CNN GUI
echo.
echo  [3] Task 2 - Train ResNet18 (CIFAR-10)
echo  [4] Task 2 - Launch ResNet18 CIFAR-10 GUI
echo.
echo  [5] Install dependencies (using pip)
echo  [6] Install dependencies (using uv)
echo.
echo  [0] Exit
echo.
echo ================================================================
echo.
set /p choice="Enter option (0-6): "

if "%choice%"=="1" goto TASK1_TRAIN
if "%choice%"=="2" goto TASK1_GUI
if "%choice%"=="3" goto TASK2_TRAIN
if "%choice%"=="4" goto TASK2_GUI
if "%choice%"=="5" goto INSTALL_PIP
if "%choice%"=="6" goto INSTALL_UV
if "%choice%"=="0" goto EXIT
goto MENU

:TASK1_TRAIN
cls
echo ================================================================
echo  Start Training Faster R-CNN (Task 1)
echo ================================================================
echo.
REM Check dependencies before training
python -c "import torch" 2>nul
if errorlevel 1 (
    echo X ERROR: PyTorch is not installed!
    echo.
    echo Please install dependencies first:
    echo   1. Return to main menu, select [5] or [6]
    echo   2. Manual install: pip install torch torchvision
    echo.
    pause
    goto MENU
)
echo OK Dependencies check passed
echo.
echo * Switching to Hw2_1 directory...
cd Hw2_1
echo * Starting training (estimated 2-3 hours)...
echo.
python train.py
if errorlevel 1 (
    echo.
    echo X Training error occurred
) else (
    echo.
    echo OK Training complete!
    echo OK Model saved to: model\fasterrcnn_voc.pth
    echo OK Loss plot saved to: loss.jpg
)
cd ..
echo.
pause
goto MENU

:TASK1_GUI
cls
echo ================================================================
echo  Launch Faster R-CNN GUI (Task 1)
echo ================================================================
echo.
REM Check dependencies before running GUI
python -c "import torch; import PyQt5" 2>nul
if errorlevel 1 (
    echo X ERROR: Dependencies not installed!
    echo.
    echo Please select option [5] or [6] to install dependencies
    echo.
    pause
    goto MENU
)
if not exist "Hw2_1\model\fasterrcnn_voc.pth" (
    echo ! WARNING: Model file does not exist!
    echo * Please run option [1] to train model first
    echo.
    pause
    goto MENU
)
echo * Switching to Hw2_1 directory...
cd Hw2_1
echo * Launching GUI application...
echo.
python main.py
cd ..
goto MENU

:TASK2_TRAIN
cls
echo ================================================================
echo  Start Training ResNet18 CIFAR-10 (Task 2)
echo ================================================================
echo.
REM Check dependencies before training
python -c "import torch" 2>nul
if errorlevel 1 (
    echo X ERROR: PyTorch is not installed!
    echo.
    echo Please select option [5] or [6] to install dependencies
    echo.
    pause
    goto MENU
)
echo OK Dependencies check passed
echo.
echo * Switching to Hw2_2 directory...
cd Hw2_2
echo * Starting training (estimated 30-45 minutes)...
echo.
python train.py
if errorlevel 1 (
    echo.
    echo X Training error occurred
) else (
    echo.
    echo OK Training complete!
    echo OK Model saved to: model\weight.pth
    echo OK Metrics plot saved to: Loss^&Acc.jpg
)
cd ..
echo.
pause
goto MENU

:TASK2_GUI
cls
echo ================================================================
echo  Launch ResNet18 CIFAR-10 GUI (Task 2)
echo ================================================================
echo.
REM Check dependencies before running GUI
python -c "import torch; import PyQt5" 2>nul
if errorlevel 1 (
    echo X ERROR: Dependencies not installed!
    echo.
    echo Please select option [5] or [6] to install dependencies
    echo.
    pause
    goto MENU
)
if not exist "Hw2_2\model\weight.pth" (
    echo ! WARNING: Model file does not exist!
    echo * Please run option [3] to train model first
    echo.
    pause
    goto MENU
)
echo * Switching to Hw2_2 directory...
cd Hw2_2
echo * Launching GUI application...
echo.
python main.py
cd ..
goto MENU

:INSTALL_PIP
cls
echo ================================================================
echo  Install Dependencies (using pip)
echo ================================================================
echo.
echo ! RTX 5080 requires CUDA 12.8 support
echo * Installing PyTorch Nightly (CUDA 12.8)...
echo * This may take a few minutes, please wait...
echo.
pip install --pre torch torchvision --index-url https://download.pytorch.org/whl/nightly/cu128
echo.
echo * Installing other dependencies...
echo * Note: numpy limited to ^< 2.0 for PyTorch compatibility
pip install pyqt5 matplotlib opencv-contrib-python "numpy<2.0" pillow torchsummary lxml tqdm
echo.
echo OK Installation complete!
echo.
pause
goto MENU

:INSTALL_UV
cls
echo ================================================================
echo  Install Dependencies (using uv)
echo ================================================================
echo.
where uv >nul 2>&1
if errorlevel 1 (
    echo X UV not installed
    echo.
    echo Please install UV first:
    echo powershell -c "irm https://astral.sh/uv/install.ps1 | iex"
    echo.
    pause
    goto MENU
)
echo ! RTX 5080 requires CUDA 12.8 support
echo * Installing PyTorch Nightly (CUDA 12.8)...
echo * If network timeout occurs, please retry or use option [5]
echo.
set UV_HTTP_TIMEOUT=300
uv pip install --pre torch torchvision --index-url https://download.pytorch.org/whl/nightly/cu128
echo.
echo * Installing other dependencies...
echo * Note: numpy limited to ^< 2.0 for PyTorch compatibility
uv pip install pyqt5 matplotlib opencv-contrib-python "numpy<2.0" pillow torchsummary lxml tqdm
echo.
echo OK Installation complete!
echo.
pause
goto MENU

:EXIT
cls
echo.
echo Thank you! Goodbye
echo.
timeout /t 2 >nul
exit
