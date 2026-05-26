@echo off
cd /d "%~dp0"
call venv\Scripts\activate.bat
python wd14_tagger_gui.py
pause
