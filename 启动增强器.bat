@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo 正在启动图像增强器...
python enhancer.py
pause
