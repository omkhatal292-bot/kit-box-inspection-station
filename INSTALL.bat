@echo off
cd /d "%~dp0"
echo Installing PyTorch with CUDA (GPU) support...
python -m pip install --upgrade pip
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
echo Installing station packages...
python -m pip install -r requirements.txt
python -c "import torch;print('GPU:', torch.cuda.is_available())"
pause