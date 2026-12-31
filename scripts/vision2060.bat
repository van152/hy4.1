@echo off
rem Remote vision tower for Hy4.1-flash on the RTX 2060 (docs/agent/L103-vision-rtx2060.md)
setlocal
set "MODEL=E:\hy4-vision\model\Hy4.1-flash-vit-BF16.safetensors"
set "CODEDIR=E:\hy4-vision\code"
set "PY=E:\hy4-vision\venv\Scripts\python.exe"
if not exist "%PY%" (echo missing %PY% ^& exit /b 1)
cd /d "%CODEDIR%"
set "PYTHONPATH=%CODEDIR%"
"%PY%" -m engine.vision.remote_server --model "%MODEL%" --host 0.0.0.0 --port 8765 --precision fp32 %*
