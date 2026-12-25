@echo off
cd /d "%~dp0"
python train.py --cached --tp-sweep none,1,1.5,2,2.5,3
pause
